"""Transport-neutral facade tests shared by CLI, MCP, and future adapters."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event as threading_Event, Thread as threading_Thread, get_ident as threading_get_ident

from pytest import mark as pytest_mark, raises as pytest_raises

from engram import metrics, sessions
from engram.config import engram_config
from engram.constants import ANONYMOUS_CONVERSATION_LEASE_SECONDS, SessionOverflow
from engram.constants_artifacts import MAX_RESPONSE_BYTES, LifecycleState, Tier
from engram.constants_resolution import RESOLUTION_RESULT_FIELDS, ResolutionOutcome
from engram.constants_service import MAX_CACHE_REQUEST_BYTES, MAX_REQUEST_BYTES
from engram.core import Engram
from engram.errors import (
    ConflictError,
    ConversationOwnershipError,
    InvalidRequestError,
    LifecycleError,
    ResolutionCancelledError,
    ResourceNotFoundError,
)
from engram.graph import MemGraphConnection
from engram.identity import extract_standalone_identity, scope_key
from engram.service import EngramCore


class EmptyReadGraph(MemGraphConnection):
    """A connected graph double whose fixed reads find nothing without reaching ``execute``."""

    def __init__(self) -> None:
        super().__init__()
        self.available = True

    def empty_rows(self, *internal_args, **internal_kwargs) -> list:
        del internal_args, internal_kwargs
        result = []
        return result

    structured_proposition_projections = empty_rows
    canonical_entity_matches = empty_rows
    canonical_predicate_matches = empty_rows
    relation_one_hop_proposition_projections = empty_rows
    proposition_projection_by_id = empty_rows
    vector_search_propositions = empty_rows
    vector_search_proposition_projections = empty_rows


def test_core_reports_process_memory_operation() -> None:
    core = EngramCore()

    assert core.status().get("memory_only", False) is True


def test_resolution_reuses_the_plan_built_for_negative_lookup(monkeypatch) -> None:
    core = EngramCore()
    original = core.resolver_registry.plan
    calls = 0

    def plan(frame, configured_names=()):
        nonlocal calls
        calls += 1
        result = original(frame, configured_names)
        return result

    monkeypatch.setattr(core.resolver_registry, "plan", plan)

    result = core.resolve_request("unmatched request", "single-plan", configured_resolvers=("exact",))

    assert "outcome" in result
    assert result.get("outcome", ResolutionOutcome.MISS).value == "MISS"
    assert calls == 1
    core.close()


def test_optional_graph_execution_does_not_hold_the_core_lock() -> None:
    engine = Engram()
    entered = threading_Event()
    release = threading_Event()

    class BlockingGraph(EmptyReadGraph):
        def structured_proposition_projections(self, value, *, projection_id, limit, basis_window):
            del value, projection_id, limit, basis_window
            entered.set()
            assert release.wait(timeout=5)
            return []

    engine.internal_graph_client = BlockingGraph()
    core = EngramCore(engine)

    with ThreadPoolExecutor(max_workers=5) as executor:
        graph_future = executor.submit(
            core.resolve_request,
            "Ada",
            "blocking-graph",
            human_id="graph-user",
            configured_resolvers=("structured_graph",),
        )
        assert entered.wait(timeout=5)

        status_future = executor.submit(core.status)
        local_future = executor.submit(
            core.resolve_request,
            "ordinary local request",
            "local-during-graph",
            human_id="local-user",
            configured_resolvers=("exact",),
        )
        same_user_future = executor.submit(
            core.resolve_request,
            "same user local request",
            "same-user-during-graph",
            human_id="graph-user",
            configured_resolvers=("exact",),
        )
        conflicting_retry_future = executor.submit(
            core.resolve_request,
            "different input for the same request ID",
            "blocking-graph",
            human_id="other-user",
            configured_resolvers=("exact",),
        )
        try:
            status = status_future.result(timeout=1)
            local = local_future.result(timeout=1)
            assert same_user_future.done() is False
            assert conflicting_retry_future.done() is False
        finally:
            release.set()

        graph = graph_future.result(timeout=5)
        same_user = same_user_future.result(timeout=5)
        with pytest_raises(ConflictError, match="different input"):
            conflicting_retry_future.result(timeout=5)

    assert status.get("ready", False) is True
    assert all("outcome" in result for result in (local, graph, same_user))
    assert local.get("outcome", ResolutionOutcome.MISS).value == "MISS"
    assert graph.get("outcome", ResolutionOutcome.MISS).value == "MISS"
    assert same_user.get("outcome", ResolutionOutcome.MISS).value == "MISS"
    assert graph_future.done() is True


def test_graph_operation_keeps_the_core_lock_inside_an_engram_state_lock() -> None:
    core = EngramCore(Engram())
    acquired_elsewhere: list[bool] = []

    def try_core_lock() -> None:
        acquired = core.lock.acquire(timeout=0.2)
        if acquired:
            core.lock.release()
        acquired_elsewhere.append(acquired)

    # A template graph query renders under statement_lock. Releasing the core
    # lock there would let AddFact take it and then wait on statement_lock.
    with core.lock, core.engram.statement_lock, core.graph_operation():
        worker = threading_Thread(target=try_core_lock)
        worker.start()
        worker.join(timeout=5)
    with core.lock, core.graph_operation():
        worker = threading_Thread(target=try_core_lock)
        worker.start()
        worker.join(timeout=5)

    assert acquired_elsewhere == [False, True]
    core.close()


def test_conversation_graph_execution_does_not_hold_the_core_lock() -> None:
    engine = Engram()
    entered = threading_Event()
    release = threading_Event()

    class BlockingGraph(EmptyReadGraph):
        def execute(self, query, parameters=()):
            del query, parameters
            entered.set()
            assert release.wait(timeout=5)
            return []

    engine.internal_graph_client = BlockingGraph()
    assert "graph" in engine.config
    graph_config = engine.config.get("graph", {})
    graph_config["enabled"] = True
    engine.pattern_matcher.clear()
    core = EngramCore(engine)
    core.start_conversation(human_id="graph-user")

    with ThreadPoolExecutor(max_workers=4) as executor:
        graph_future = executor.submit(core.chat, "graph-user", "What do you know about Ada Lovelace?")
        assert entered.wait(timeout=20)

        status_future = executor.submit(core.status)
        local_future = executor.submit(
            core.resolve_request,
            "ordinary local request",
            "local-during-conversation-graph",
            human_id="local-user",
            configured_resolvers=("exact",),
        )
        same_user_future = executor.submit(
            core.resolve_request,
            "same user local request",
            "same-user-during-conversation-graph",
            human_id="graph-user",
            configured_resolvers=("exact",),
        )
        try:
            status = status_future.result(timeout=1)
            local = local_future.result(timeout=1)
            assert same_user_future.done() is False
        finally:
            release.set()

        graph = graph_future.result(timeout=5)
        same_user = same_user_future.result(timeout=5)

    assert status.get("ready", False) is True
    assert "outcome" in local
    assert "outcome" in same_user
    assert local.get("outcome", ResolutionOutcome.MISS).value == "MISS"
    assert graph.get("input", "") == "What do you know about Ada Lovelace?"
    assert same_user.get("outcome", ResolutionOutcome.MISS).value == "MISS"


def test_unified_resolution_cancellation_is_transient_and_not_cached() -> None:
    core = EngramCore()

    def cancel() -> None:
        raise ResolutionCancelledError("caller cancelled resolution")

    with pytest_raises(ResolutionCancelledError, match="caller cancelled"):
        core.resolve_request("What is Engram?", "resolution-cancelled", cancellation_check=cancel)

    assert "resolution-cancelled" not in core.resolution_requests
    retry = core.resolve_request("What is Engram?", "resolution-cancelled", configured_resolvers=("exact",))
    assert "outcome" in retry
    assert retry.get("outcome", ResolutionOutcome.MISS).value == "MISS"


def test_core_isolates_user_context_and_taught_facts() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    core = EngramCore(engram)
    core.start_conversation("Alice")
    core.start_conversation("Carol")

    core.chat("Alice", "Sushi is good.")
    alice_context = core.inspect_conversation("Alice").get("session", {})
    carol_turn = core.chat("Carol", "What's good?")
    carol_inspection = core.inspect_conversation("Carol")

    assert alice_context
    assert carol_turn.get("response", "") == "Go on."
    assert carol_turn.get("learned_statements", []) == []
    assert core.inspect_conversation("Alice").get("session", {}) == alice_context
    assert [fact.get("text", "") for fact in core.inspect_conversation("Alice").get("learned_dynamic", [])] == ["Sushi is good."]
    assert carol_inspection.get("session", {}).get("previous_response", "") == "Go on."
    assert carol_inspection.get("learned_dynamic", []) == []
    assert core.chat("Alice", "What's good?").get("response", "") == "Sushi is good."
    assert carol_inspection.get("core_status", {}).get("state", "") == "running"


def test_stopping_one_conversation_leaves_other_users_active() -> None:
    core = EngramCore()
    core.start_conversation("Alice")
    core.start_conversation("Carol")

    stopped = core.stop_conversation("Alice")

    assert stopped.get("human_id", "") == "Alice"
    with pytest_raises(ValueError, match="Alice"):
        core.get_conversation("Alice")
    assert core.chat("Carol", "Hello").get("human_id", "") == "Carol"


def test_stopping_the_anonymous_conversation_forgets_its_facts() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    core = EngramCore(engram)
    token = core.start_conversation("").get("conversation_token", "")

    taught = core.chat("0", "The sky is blue.", conversation_token=token)
    assert [fact.get("introduced_by_human_id", "") for fact in taught.get("learned_statements", [])] == ["0"]
    core.stop_conversation("0", conversation_token=token)
    token = core.start_conversation("").get("conversation_token", "")

    assert core.chat("0", "What is the sky?", conversation_token=token).get("response", "") == "Go on."
    assert core.inspect_conversation("0", conversation_token=token).get("learned_dynamic", []) == []


def test_unknown_user_conversations_use_zero_and_fresh_context() -> None:
    core = EngramCore()
    named_id = " named:π "
    core.start_conversation(named_id, initial_bot_text="Named context.")
    first = core.start_conversation("0", initial_bot_text="Explicit zero context.")
    first_token = first.get("conversation_token", "")
    assert first_token
    with pytest_raises(ConflictError):
        core.start_conversation("")
    with pytest_raises(ConversationOwnershipError):
        core.stop_conversation("0")
    with pytest_raises(ConversationOwnershipError):
        core.chat("0", "Taking over someone else's anonymous conversation.", conversation_token="wrong")
    assert (
        core.inspect_conversation("0", conversation_token=first_token).get("session", {}).get("previous_response", "")
        == "Explicit zero context."
    )
    core.stop_conversation("0", conversation_token=first_token)

    started = core.start_conversation("")
    runtime = core.get_conversation("")
    token = started.get("conversation_token", "")

    assert started.get("human_id", "") == "0"
    assert token and token != first_token
    assert runtime.session_id == "0"
    assert core.inspect_conversation("", conversation_token=token).get("session", {}).get("previous_response", "") == ""
    assert core.inspect_conversation("0", conversation_token=token).get("session", {}).get("previous_response", "") == ""
    assert core.finish_conversation("0", conversation_token=token).get("metrics_baseline", {}).get("session_count", 0) == 2

    assert "0" in core.conversation_activity
    core.conversation_activity["0"] = core.conversation_activity.get("0", 0.0) - ANONYMOUS_CONVERSATION_LEASE_SECONDS
    expired_replacement = core.start_conversation("")
    assert expired_replacement.get("conversation_token", "") not in {"", token}
    core.stop_conversation("", conversation_token=expired_replacement.get("conversation_token", ""))
    core.set_predicate("0", "preserved", "value")
    with pytest_raises(InvalidRequestError):
        core.start_conversation("", initial_bot_text="x" * (MAX_RESPONSE_BYTES + 1))
    assert core.get_predicate("0", "preserved", "missing") == "value"
    assert core.inspect_conversation(named_id).get("human_id", "") == named_id
    core.stop_conversation(named_id)
    core.start_conversation(named_id)
    assert core.inspect_conversation(named_id).get("session", {}).get("previous_response", "") == "Named context."


@pytest_mark.parametrize("overflow", [SessionOverflow.LRU, SessionOverflow.EXPIRE_OLDEST])
@pytest_mark.parametrize("invalid_start", [{"random_seed": "seed"}, {"initial_bot_text": "x" * (MAX_RESPONSE_BYTES + 1)}])
def test_rejected_start_keeps_the_conversation_it_would_have_displaced(overflow: SessionOverflow, invalid_start: dict) -> None:
    engram = Engram(config=engram_config(max_sessions=1, session_overflow=overflow))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    core = EngramCore(engram)
    token = core.start_conversation("").get("conversation_token", "")
    core.chat("0", "The sky is blue.", conversation_token=token)

    # At capacity, a valid start would evict the anonymous conversation; a rejected one must not.
    with pytest_raises(InvalidRequestError):
        core.start_conversation("Carol", **invalid_start)
    # An expired anonymous lease is released by a valid restart, not by a rejected one.
    core.conversation_activity["0"] = core.conversation_activity.get("0", 0.0) - ANONYMOUS_CONVERSATION_LEASE_SECONDS
    with pytest_raises(InvalidRequestError):
        core.start_conversation("", **invalid_start)

    assert list(core.conversations) == ["0"]
    learned = core.inspect_conversation("0", conversation_token=token).get("learned_dynamic", [])
    assert [fact.get("text", "") for fact in learned] == ["The sky is blue."]


@pytest_mark.parametrize("failure_site", ["context", "metrics"])
def test_unknown_user_start_restores_existing_session_after_initialization_failure(monkeypatch, failure_site: str) -> None:
    core = EngramCore()
    with core.engram.session_lock:
        prior_session = sessions.get_session(core.engram, "0")
        prior_session["previous_response"] = "prior response"
        prior_session["predicates"] = {"preserved": "value"}
        prior_values = deepcopy(prior_session)
    expected = RuntimeError(f"{failure_site} initialization failed")
    cause = ValueError(f"{failure_site} cause")
    replacement_sessions = []
    original_update = sessions.update_session_context

    def failing_update(engram, session_id, previous_response):
        replacement = engram.sessions.get(session_id, {})
        replacement_sessions.append(replacement)
        original_update(engram, session_id, previous_response)
        raise expected from cause

    def failing_metrics(engram):
        raise expected from cause

    if failure_site == "context":
        monkeypatch.setattr(sessions, "update_session_context", failing_update)
    else:
        monkeypatch.setattr(metrics, "get_metrics", failing_metrics)

    with pytest_raises(RuntimeError) as caught:
        core.start_conversation("0", initial_bot_text="replacement response")

    restored = core.engram.sessions.get("0", {})
    assert caught.value is expected
    assert caught.value.__cause__ is cause
    assert restored is prior_session
    assert restored == prior_values
    assert "0" not in core.conversations
    if failure_site == "context":
        assert replacement_sessions
        assert replacement_sessions[0] is not prior_session
        assert replacement_sessions[0].get("previous_response", "") == "replacement response"


def test_regulated_cache_does_not_require_a_chat_conversation() -> None:
    core = EngramCore()
    learned = core.learn_response(
        "When are you open?",
        "Support is open from nine to five.",
        "learn-1",
        human_id="Alice",
        namespace="support",
    )
    proposal = core.propose(
        "When are you open?",
        "proposal-1",
        human_id="Carol",
        namespace="support",
    )

    resolved = core.resolve(
        proposal.get("proposal_id", ""),
        "accepted",
        statement_id=learned.get("statement_id", ""),
    )

    assert resolved.get("resolved", False) is True
    assert core.engram.sessions.get("Carol", {}).get("previous_response", "") == "Support is open from nine to five."


@pytest_mark.parametrize("invalid", [[], (), "", 0, False])
def test_regulated_mapping_arguments_reject_falsey_non_objects(invalid) -> None:
    core = EngramCore()

    with pytest_raises(InvalidRequestError, match="required_metadata must be an object"):
        core.propose("What is cached?", "proposal-invalid-metadata", required_metadata=invalid)
    with pytest_raises(InvalidRequestError, match="metadata must be an object"):
        core.learn_response("What is cached?", "A cached answer.", "learn-invalid-metadata", metadata=invalid)


def test_regulated_mapping_arguments_copy_concrete_empty_objects() -> None:
    core = EngramCore()

    learned = core.learn_response("What is cached?", "A cached answer.", "learn-empty-metadata", metadata={})
    proposal = core.propose("What is cached?", "proposal-empty-metadata", required_metadata={})

    learned_id = learned.get("statement_id", "")
    assert learned.get("action", "") == "created"
    assert learned_id
    assert proposal.get("candidates", [])[0].get("statement_id", "") == learned_id


@pytest_mark.parametrize("field", ["identity", "budget"])
@pytest_mark.parametrize("invalid", [[], (), "", 0, False])
def test_unified_python_api_rejects_falsey_non_mapping_absence(field, invalid) -> None:
    core = EngramCore()
    arguments = {field: invalid}

    with pytest_raises(InvalidRequestError, match=f"{field} must be an object"):
        core.resolve_request("What is Engram?", f"invalid-{field}-{type(invalid).__name__}", **arguments)


def test_unified_python_api_accepts_mapping_absence_and_authoritative_identity() -> None:
    core = EngramCore()
    scope = scope_key("support", "python-api")
    identity = extract_standalone_identity("When did Engram launch?", scope)

    result = core.resolve_request(
        "When did Engram launch?",
        "python-api-authoritative",
        namespace="support",
        context_fingerprint="python-api",
        identity=identity,
        budget={},
        configured_resolvers=("exact",),
    )

    assert type(result) is dict
    assert set(result) == set(RESOLUTION_RESULT_FIELDS)
    evidence_package = result.get("evidence_package", {})
    assert result.get("selected_candidate_available", False) is False
    assert result.get("evidence_package_available", False) is False
    assert "records" in evidence_package
    assert evidence_package.get("records", ()) == ()


def test_unified_python_api_candidate_feedback_uses_keyed_records() -> None:
    core = EngramCore()
    learned = core.learn_response(
        "What is Engram?",
        "Engram is a bounded retrieval system.",
        "python-api-learn",
        namespace="support",
    )
    result = core.resolve_request(
        "What is Engram?",
        "python-api-resolve",
        namespace="support",
        configured_resolvers=("exact",),
    )

    candidate_id = result.get("response_candidates", ())[0].get("statement_id", "")
    learned_id = learned.get("statement_id", "")
    feedback = core.record_resolution_feedback(
        "python-api-resolve",
        "python-api-feedback",
        "accepted",
        candidate_id,
    )

    assert learned_id
    assert candidate_id == learned_id
    assert feedback.get("outcome", "") == "accepted"
    assert feedback.get("statement_id", "") == learned_id


def test_learn_response_is_dynamic_active_artifact_wrapper_with_user_context() -> None:
    core = EngramCore()

    learned = core.learn_response(
        "What is cached?",
        "Exact café response ☕.",
        "learn-artifact",
        human_id="Alice",
        namespace="support",
        context_fingerprint="tier:pro",
        source_label="actor:test",
        metadata={"actor_model": "actor-7"},
    )

    artifact = core.engram.response_repository.get_artifact(learned.get("statement_id", ""))
    scope = artifact.get("scope", {})
    provenance = artifact.get("provenance", {})
    assert artifact.get("response", "") == "Exact café response ☕."
    assert artifact.get("tier", Tier.STATIC) == Tier.DYNAMIC
    assert artifact.get("lifecycle", LifecycleState.RETIRED).value == "ACTIVE"
    assert artifact.get("generation", 0) == 1
    assert scope.get("namespace", "") == "support"
    assert scope.get("context_fingerprint", "") == "tier:pro"
    assert provenance.get("caller_id", "") == "Alice"
    assert provenance.get("source_label", "") == "actor:test"
    assert artifact.get("metadata", {}) == {"actor_model": "actor-7"}
    assert core.engram.sessions.get("Alice", {}).get("previous_response", "") == artifact.get("response", "")


def test_restart_discards_receipts_responses_and_conversations() -> None:
    first_engram = Engram()
    first_engram.load_static_data([{"pattern": "HELLO", "response": "Hello from static data."}])
    first = EngramCore(first_engram)
    created = first.learn_response("What is cached?", "Process-local response.", "learn-restart", human_id="Alice")
    first.engram.store("Process-local statement.", tier=Tier.DYNAMIC)
    first.start_conversation("Alice")

    restarted_engram = Engram()
    restarted_engram.load_static_data([{"pattern": "HELLO", "response": "Hello from static data."}])
    restarted = EngramCore(restarted_engram)

    assert restarted.engram.pattern_query("hello")[2] == "Hello from static data."
    restarted_snapshot = restarted.engram.response_repository.snapshot()
    assert [statement for statement in restarted.engram.statements if statement.get("tier", Tier.STATIC) == Tier.DYNAMIC] == []
    assert "artifacts" in restarted_snapshot
    assert restarted_snapshot.get("artifacts", {}) == {}
    assert restarted.engram.mutation_receipts.next_sequence == 1
    assert restarted.engram.sessions == {}
    assert restarted.proposals == {}
    assert restarted.proposal_requests == {}
    recreated = restarted.learn_response("What is cached?", "Process-local response.", "learn-restart", human_id="Alice")
    created_id = created.get("statement_id", "")
    assert created_id
    assert recreated.get("statement_id", "") == created_id
    assert "idempotent" in recreated
    assert recreated.get("idempotent", False) is False


def test_learn_response_newest_replaces_owned_identity() -> None:
    core = EngramCore()
    original = core.learn_response("What is current?", "Original exact response.", "learn-original")
    original_id = original.get("statement_id", "")
    assert original_id

    replacement = core.learn_response("What is current?", "Newer response.", "learn-replacement")
    replacement_id = replacement.get("statement_id", "")

    assert replacement.get("action", "") == "replaced"
    assert replacement.get("superseded_statement_ids", []) == [original_id]
    artifact = core.engram.response_repository.get_artifact(original_id)
    assert artifact.get("response", "") == "Original exact response."
    assert artifact.get("lifecycle", LifecycleState.RETIRED).value == "SUPERSEDED"
    assert artifact.get("superseded_by", "") == replacement_id
    assert artifact.get("generation", 0) == 2
    proposal = core.propose("What is current?", "proposal-current")
    assert [candidate.get("statement_id", "") for candidate in proposal.get("candidates", [])] == [replacement_id]
    assert proposal.get("candidates", [])[0].get("response", "") == "Newer response."


def test_proposal_and_resolution_accounting_mutate_only_the_artifact() -> None:
    core = EngramCore()
    learned = core.learn_response("What is counted?", "Counted response.", "learn-counted")
    learned_id = learned.get("statement_id", "")
    assert learned_id

    proposal = core.propose("What is counted?", "proposal-counted")
    core.resolve(proposal.get("proposal_id", ""), "accepted", learned_id)

    artifact = core.engram.response_repository.get_artifact(learned_id)
    statistics = artifact.get("statistics", {})
    assert artifact.get("generation", 0) == 3
    assert statistics.get("query_count", 0) == 1
    assert statistics.get("hit_count", 0) == 1
    assert core.engram.get_statement(learned_id) == {}
    assert statistics.get("last_hit_available", False) is True
    assert core.engram.mutation_receipts.next_sequence == 4


def test_proposal_accounting_derives_bounded_internal_receipt_identity() -> None:
    core = EngramCore()
    learned = core.learn_response("What has a bounded receipt?", "A bounded receipt.", "learn-bounded-receipt")
    external_request_id = "r" * 256

    proposal = core.propose("What has a bounded receipt?", external_request_id)
    core.resolve(proposal.get("proposal_id", ""), "accepted", learned.get("statement_id", ""))

    receipt_state = core.engram.mutation_receipts.snapshot().get("receipts", [])
    receipt_ids = [receipt.get("request_id", "") for receipt in receipt_state]
    accounting_ids = [request_id for request_id in receipt_ids if request_id.startswith("internal:")]
    assert len(accounting_ids) == 2
    assert all(len(request_id.encode("utf-8")) <= 256 for request_id in accounting_ids)
    assert all(external_request_id not in request_id for request_id in accounting_ids)


def test_transient_proposals_do_not_cross_process_restart() -> None:
    core = EngramCore()
    learned = core.learn_response("What is cached?", "The process-local answer.", "learn-process")
    proposal = core.propose("What is cached?", "proposal-before-restart")

    restarted = EngramCore()

    restarted_snapshot = restarted.engram.response_repository.snapshot()
    assert "artifacts" in restarted_snapshot
    assert restarted_snapshot.get("artifacts", {}) == {}
    with pytest_raises(ResourceNotFoundError, match="proposal"):
        restarted.resolve(
            proposal.get("proposal_id", ""),
            "accepted",
            statement_id=learned.get("statement_id", ""),
        )


@pytest_mark.parametrize("invalid", [[], (), "", 0, False])
def test_core_open_rejects_falsey_non_object_config(invalid) -> None:
    with pytest_raises(InvalidRequestError, match="config must be an object"):
        EngramCore(config=invalid)


def test_process_mutations_are_immediately_visible_to_the_owned_core() -> None:
    engine = Engram()
    engine.store("Hello!", pattern="HELLO", tier=Tier.STATIC)
    core = EngramCore(engine)

    core.start_conversation("Alice")
    core.chat("Alice", "hello")
    core.set_predicate("Alice", "mood", "curious")
    fact = core.add_fact("Tokyo is the capital of Japan.", source_label="research")
    learned = core.learn_response("What is cached?", "A cached answer.", "learn-process")

    assert core.engram.sessions.get("Alice", {}).get("previous_response", "") == "Hello!"
    assert core.engram.sessions.get("Alice", {}).get("predicates", {}).get("mood", "") == "curious"
    assert core.engram.get_statement(fact.get("id", "")).get("source_label", "") == "research"
    assert core.engram.response_repository.get_artifact(learned.get("statement_id", "")).get("response", "") == "A cached answer."


def test_core_exposes_stable_request_and_resource_errors() -> None:
    core = EngramCore()

    with pytest_raises(ResourceNotFoundError, match="Alice"):
        core.chat("Alice", "hello")
    with pytest_raises(InvalidRequestError, match="limit"):
        core.propose("question", "bad-limit", limit=0)
    with pytest_raises(ResourceNotFoundError, match="proposal"):
        core.resolve("missing", "accepted", statement_id="missing")

    core.start_conversation("Alice")
    with pytest_raises(ConflictError, match="already active"):
        core.start_conversation("Alice")


def test_close_is_idempotent_and_blocks_subsequent_operations() -> None:
    core = EngramCore()
    core.start_conversation("Alice")

    assert core.status().get("state", "") == "running"
    assert core.status().get("ready", False) is True
    assert core.close() is True
    assert core.close() is False

    status = core.status()
    assert {"ready", "healthy"} <= status.keys()
    assert status.get("state", "") == "closed"
    assert status.get("ready", False) is False
    assert status.get("healthy", False) is False
    with pytest_raises(LifecycleError, match="closed"):
        core.start_conversation("Carol")
    with pytest_raises(LifecycleError, match="closed"):
        core.add_fact("A fact after closure.")


def test_close_waits_for_an_active_core_operation(monkeypatch) -> None:
    engram = Engram()
    engram.store("Hello!", pattern="HELLO", tier=Tier.STATIC)
    core = EngramCore(engram)
    core.start_conversation("Alice")
    runtime = core.get_conversation("Alice")
    original_send = runtime.send
    entered = threading_Event()
    release = threading_Event()
    close_entered_wait = threading_Event()
    close_progress = threading_Event()
    close_thread_id = [0]
    real_condition = core.resolution_condition

    class ObservedCondition:
        """Signal when shutdown enters the condition wait while work is active."""

        def __enter__(self):
            if threading_get_ident() == close_thread_id[0]:
                close_entered_wait.set()
                close_progress.set()
            return real_condition.__enter__()

        def __exit__(self, exc_type, exc_value, traceback):
            return real_condition.__exit__(exc_type, exc_value, traceback)

        def wait(self, timeout=None):
            if threading_get_ident() == close_thread_id[0]:
                close_entered_wait.set()
                close_progress.set()
            return real_condition.wait(timeout)

        def notify_all(self) -> None:
            real_condition.notify_all()

    def delayed_send(text: object) -> dict:
        entered.set()
        assert release.wait(timeout=5)
        result = original_send(text)
        return result

    def run_close() -> bool:
        close_thread_id[0] = threading_get_ident()
        try:
            closed = core.close()
            return closed
        finally:
            close_progress.set()

    monkeypatch.setattr(core, "resolution_condition", ObservedCondition())
    setattr(runtime, "send", delayed_send)
    with ThreadPoolExecutor(max_workers=2) as executor:
        chat_future = executor.submit(core.chat, "Alice", "hello")
        try:
            assert entered.wait(timeout=5)
            close_future = executor.submit(run_close)
            assert close_progress.wait(timeout=5)
            assert close_entered_wait.is_set() is True
            assert chat_future.done() is False
            assert close_future.done() is False
            assert core.status().get("state", "") != "closed"
        finally:
            release.set()
        assert chat_future.result(timeout=5).get("response", "") == "Hello!"
        assert close_future.result(timeout=5) is True

    assert core.status().get("state", "") == "closed"


def test_cache_requests_that_cannot_become_a_lookup_key_are_rejected_before_any_work(monkeypatch) -> None:
    core = EngramCore()

    def no_work(*internal_args, **internal_kwargs):
        raise AssertionError("a rejected request reached the query frame builder")

    monkeypatch.setattr(core.query_frame_builder, "build", no_work)
    oversized = "x" * (MAX_CACHE_REQUEST_BYTES + 1)
    limit = f"request exceeds the limit of {MAX_CACHE_REQUEST_BYTES} UTF-8 bytes"
    with pytest_raises(InvalidRequestError, match=limit):
        core.resolve_request(oversized, "oversized-resolve")
    with pytest_raises(InvalidRequestError, match=limit):
        core.propose(oversized, "oversized-propose")
    with pytest_raises(InvalidRequestError, match=limit):
        core.learn_response(oversized, "An answer.", request_id="oversized-learn")

    # It fits, but normalization expands every contraction past the limit.
    expanding = ("I'd've " * 600)[:MAX_CACHE_REQUEST_BYTES]
    with pytest_raises(InvalidRequestError, match="once normalized"):
        core.resolve_request(expanding, "expanding-resolve")
    with pytest_raises(InvalidRequestError, match="searchable text"):
        core.propose("???", "punctuation-propose")

    assert core.resolution_requests == {}
    assert core.proposals == {}
    assert core.engram.response_repository.trusted_artifacts() == {}
    core.close()


def test_cache_requests_within_the_limit_resolve_and_chat_accepts_more() -> None:
    core = EngramCore()
    at_limit = ("alpha " * 700)[:MAX_CACHE_REQUEST_BYTES]
    long_url = "What does https://example.com/path?" + "&".join(f"key{i}=value{i}" for i in range(40)) + " return?"
    one_token = "x" * MAX_CACHE_REQUEST_BYTES
    for index, request in enumerate((at_limit, long_url, one_token)):
        resolved = core.resolve_request(request, f"within-limit-{index}")
        assert "outcome" in resolved
        assert resolved.get("outcome", ResolutionOutcome.MISS) == ResolutionOutcome.MISS
    assert core.learn_response(long_url, "It returns the report.", request_id="learn-long-url").get("statement_id", "")

    core.start_conversation(human_id="alice")
    long_message = " ".join(f"word{index}" for index in range(1_000))
    assert MAX_CACHE_REQUEST_BYTES < len(long_message.encode("utf-8")) <= MAX_REQUEST_BYTES
    assert core.chat("alice", long_message).get("turn", 0) == 1
    core.close()
