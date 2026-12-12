"""Concurrency smoke tests: the documented flows are safe under threads.

These hammer store / query / pattern_query / record_hit / retire from several
threads at once and then assert the core invariants: no exceptions escaped,
the statement index is consistent, and the metrics counters saw every event.
"""

from threading import Event as threading_Event, Thread as threading_Thread, get_ident as threading_get_ident

from engram import pipeline, sessions
from engram.constants_artifacts import Tier
from engram.core import Engram, OwnedRLock
from engram.nlp import extract_fact

THREADS = 4
ITERATIONS = 25


def test_concurrent_flows_hold_invariants() -> None:
    engram = Engram()
    engram.store("Tell me more.", pattern="*", tier=Tier.STATIC)
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for i in range(ITERATIONS):
                stmt_id = engram.store(f"worker {n} statement {i} about subject {i % 5}")
                result = engram.query(f"subject {i % 5} statement")
                matches = result.get("matches", [])
                if matches:
                    top = matches[0][0]
                    engram.record_hit(result.get("keywords", []), statement_id=top.get("id", ""))
                engram.store(f"Patterned answer {n} {i}", pattern=f"WORKER {n} ITEM {i}")
                engram.pattern_query(f"worker {n} item {i}")
                engram.retire_statement(stmt_id)
        except Exception as err:
            errors.append(err)

    threads = [threading_Thread(target=worker, args=(n,)) for n in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []

    # Statement index invariant: every id maps to the statement at its index.
    assert len(engram.statement_index) == len(engram.statements)
    for stmt_id, idx in engram.statement_index.items():
        assert engram.statements[idx].get("id", "") == stmt_id

    # The counters saw every query event exactly once (query + pattern_query
    # per iteration per worker).
    assert engram.query_count == THREADS * ITERATIONS * 2


def test_concurrent_session_updates() -> None:

    engram = Engram()
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for i in range(ITERATIONS):
                session_id = sessions.start_session(engram, session_id=f"sess_{n}_{i}")
                sessions.update_session_context(engram, session_id, f"response {n} {i}")
                with engram.session_lock:
                    sessions.get_session(engram, session_id, create_if_missing=False)
                sessions.delete_session(engram, session_id)
        except Exception as err:
            errors.append(err)

    threads = [threading_Thread(target=worker, args=(n,)) for n in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(engram.sessions) == 0


def test_concurrent_user_chat_contexts_are_isolated() -> None:
    engram = Engram()
    engram.store("Hello.", pattern="HELLO *", tier=Tier.STATIC)
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            human_id = f"user-{n}"
            for i in range(ITERATIONS):
                result = pipeline.chat(
                    engram,
                    f"hello {human_id} item {i}",
                    human_id=human_id,
                )
                assert result.get("human_id", "") == human_id
        except Exception as err:
            errors.append(err)

    threads = [threading_Thread(target=worker, args=(n,)) for n in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert set(engram.sessions) == {f"user-{n}" for n in range(THREADS)}
    for n in range(THREADS):
        history = engram.sessions.get(f"user-{n}", {}).get("input_history", [])
        assert history
        assert all(entry.startswith(f"hello user-{n} item ") for entry in history)


class ObservedLock(OwnedRLock):
    """OwnedRLock that signals when another thread arrives to acquire it while held."""

    def __init__(self, holder_id: int, statement_lock: OwnedRLock) -> None:
        super().__init__()
        self.holder_id = holder_id
        self.statement_lock = statement_lock
        self.contender_arrived = threading_Event()
        self.held_statement_at_arrival = False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if threading_get_ident() != self.holder_id and not self.contender_arrived.is_set():
            self.held_statement_at_arrival = self.statement_lock.held_by_current_thread()
            self.contender_arrived.set()
        result = super().acquire(blocking, timeout)
        return result


def assert_statement_lock_free_while_mutation_lock_is_held(engram: Engram, target) -> None:
    """Run ``target`` while this thread holds mutation_lock, as a store in progress would.

    A worker that follows the lock order waits for mutation_lock without
    holding statement_lock, so this thread can still take statement_lock.
    A worker that takes statement_lock first would deadlock with a real store.
    """
    original_mutation_lock = engram.mutation_lock
    observed_mutation_lock = ObservedLock(threading_get_ident(), engram.statement_lock)
    engram.mutation_lock = observed_mutation_lock
    errors: list[BaseException] = []

    def run_target() -> None:
        try:
            target()
        except Exception as err:
            errors.append(err)
            observed_mutation_lock.contender_arrived.set()

    worker = threading_Thread(target=run_target)
    try:
        with engram.mutation_lock:
            worker.start()
            arrived = observed_mutation_lock.contender_arrived.wait(timeout=5)
            worker_blocked = worker.is_alive()
            acquired = engram.statement_lock.acquire(blocking=False)
            if acquired:
                engram.statement_lock.release()
        worker.join(timeout=10)
    finally:
        engram.mutation_lock = original_mutation_lock

    assert errors == []
    assert arrived
    assert worker_blocked
    assert not observed_mutation_lock.held_statement_at_arrival
    assert acquired
    assert not worker.is_alive()


def test_learning_a_fact_takes_the_mutation_lock_before_the_statement_lock() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    fact = extract_fact("Sushi is good.")
    assert fact

    assert_statement_lock_free_while_mutation_lock_is_held(engram, lambda: engram.learn_fact(fact))
    assert engram.pattern_query("What is good?")[2] == "Sushi is good."


def test_learn_template_takes_the_mutation_lock_before_the_statement_lock() -> None:
    engram = Engram()
    engram.store(
        "",
        pattern="REMEMBER * MEANS *",
        template={
            "sequence": [
                {"learn": {"pattern": "{upper:{star1}}", "template": {"text": "{star2}"}}},
                {"text": "Noted."},
            ]
        },
    )

    assert_statement_lock_free_while_mutation_lock_is_held(engram, lambda: engram.pattern_query("remember zorp means hello"))
    assert engram.pattern_query("zorp")[2].lower() == "hello"


def test_concurrent_turns_store_one_copy_of_the_same_fact() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            pipeline.chat(engram, "Sushi is good.", human_id="Robin")
        except Exception as err:
            errors.append(err)

    threads = [threading_Thread(target=worker) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert all("tier" in statement for statement in engram.statements)
    learned = [statement for statement in engram.statements if statement.get("tier", Tier.STATIC) == Tier.DYNAMIC]
    assert len(learned) == 1
    assert engram.pattern_query("What's good?", human_id="Robin")[2] == "Sushi is good."
