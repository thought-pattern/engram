"""Tests for core ENGRAM implementation."""

from datetime import UTC, datetime, timedelta

from pytest import raises as pytest_raises

from engram import metrics, pipeline, sessions
from engram.config import engram_config
from engram.constants import SessionOverflow
from engram.constants_artifacts import Tier
from engram.core import Engram
from engram.models import session_update_context
from engram.sessions import SessionLimitExceededError, SessionNotFoundError


def test_component_preflight_requires_offline_nltk_resources(monkeypatch) -> None:
    monkeypatch.setattr("engram.nltk_data.ensure_nltk_data", lambda download=False: [("corpora/missing", "missing")])

    with pytest_raises(ValueError, match="required NLTK resources are unavailable: missing"):
        Engram()


def test_component_preflight_reports_nltk_readiness() -> None:
    assert Engram().component_status.get("nltk", {}) == {"enabled": True, "ready": True}


def test_component_preflight_reports_disabled_sparse_readiness_independently() -> None:
    engine = Engram()

    assert engine.component_status.get("sparse", {}) == {"enabled": False, "ready": False}


# Tests for statement storage.


def test_engram_store_store_basic() -> None:
    engram = Engram()
    stmt_id = engram.store("Hello world")

    assert stmt_id.startswith("stmt_")
    assert metrics.get_statement_count(engram) == 1


def test_engram_store_and_sessions_take_identity_and_time_from_the_injected_sources() -> None:
    moment = datetime(2026, 8, 12, 16, 0, tzinfo=UTC)
    identifiers = iter(("first", "second"))
    engram = Engram(clock=lambda: moment, identifier_source=lambda: next(identifiers))

    stmt_id = engram.store("Hello world")
    session_id = sessions.start_session(engram)

    assert stmt_id == "stmt_first"
    assert engram.get_statement(stmt_id).get("created_at", datetime.min) == moment
    assert session_id == "sess_second"
    with engram.session_lock:
        assert sessions.get_session(engram, session_id).get("created_at", datetime.min) == moment


def test_engram_rejects_an_identifier_source_that_is_not_callable() -> None:
    with pytest_raises(ValueError, match="identifier_source"):
        Engram(identifier_source="fixed")


def test_engram_store_store_static() -> None:
    engram = Engram()
    engram.store("Static statement", tier=Tier.STATIC)

    assert metrics.get_static_count(engram) == 1
    assert metrics.get_dynamic_count(engram) == 0


def test_engram_store_store_keywords_indexed() -> None:
    engram = Engram()
    engram.store("Paris is the capital of France")

    assert metrics.get_keyword_count(engram) > 0


def test_engram_store_store_capacity_eviction() -> None:
    config = engram_config(capacity=3)
    engram = Engram(config=config)

    engram.store("First", tier=Tier.DYNAMIC)
    engram.store("Second", tier=Tier.DYNAMIC)
    engram.store("Third", tier=Tier.DYNAMIC)
    engram.store("Fourth", tier=Tier.DYNAMIC)

    assert metrics.get_dynamic_count(engram) == 3
    assert engram.eviction_count == 1


def test_engram_store_store_static_not_evicted() -> None:
    config = engram_config(capacity=2)
    engram = Engram(config=config)

    engram.store("Static", tier=Tier.STATIC)
    engram.store("Dynamic 1", tier=Tier.DYNAMIC)
    engram.store("Dynamic 2", tier=Tier.DYNAMIC)
    engram.store("Dynamic 3", tier=Tier.DYNAMIC)

    assert metrics.get_static_count(engram) == 1
    assert metrics.get_dynamic_count(engram) == 2


def test_engram_store_duplicate_statement_id_is_rejected_without_mutation() -> None:
    engram = Engram()
    engram.store("First", statement_id="fixed", pattern="FIRST")

    with pytest_raises(ValueError, match="duplicate statement id"):
        engram.store("Second", statement_id="fixed", pattern="SECOND")

    assert len(engram.statements) == 1
    assert engram.pattern_query("first")[2] == "First"
    assert not engram.pattern_query("second")


# Tests for query operations.


def test_engram_query_query_basic() -> None:
    engram = Engram()
    engram.store("Paris is the capital of France")

    result = engram.query("What is the capital of France?")

    matches = result.get("matches", [])
    assert len(matches) == 1
    assert "Paris" in matches[0][0].get("text", "")


def test_engram_query_query_multiple_matches() -> None:
    engram = Engram()
    engram.store("Paris is the capital of France")
    engram.store("France has a population of 67 million")
    engram.store("The Eiffel Tower is in Paris")

    result = engram.query("France Paris")

    assert len(result.get("matches", [])) >= 2


def test_engram_query_query_limit() -> None:
    engram = Engram()
    for i in range(10):
        engram.store(f"France statement number {i}")

    result = engram.query("France", limit=3)

    assert len(result.get("matches", [])) == 3


def test_engram_query_query_no_matches() -> None:
    engram = Engram()
    engram.store("Hello world")

    result = engram.query("quantum tensor")

    assert "matches" in result
    assert len(result.get("matches", [])) == 0


def test_engram_query_query_synonym_match_scores_discounted() -> None:
    """A synonym-only match surfaces with less than exact-match credit."""
    engram = Engram()
    engram.store("The automobile is fast")

    with_synonym = engram.query("car")

    synonym_matches = with_synonym.get("matches", [])
    assert len(synonym_matches) == 1
    _, score = synonym_matches[0]
    assert 0.0 < score < 0.5  # discounted below a same-shape exact match


def test_engram_query_query_stopwords_only() -> None:
    engram = Engram()
    engram.store("Hello world")

    result = engram.query("the is are")

    assert "keywords" in result
    assert "matches" in result
    assert len(result.get("keywords", [])) == 0
    assert len(result.get("matches", [])) == 0


def test_engram_query_query_increments_query_count() -> None:
    engram = Engram()
    engram.store("Paris France")

    engram.query("Paris")
    engram.query("Paris")
    engram.query("Paris")

    assert engram.query_count == 3


def test_engram_query_query_with_session_context() -> None:
    engram = Engram()
    engram.store("Paris is the capital of France")
    population_id = engram.store("France has a population of 67 million")

    session_id = sessions.start_session(engram)
    sessions.update_session_context(engram, session_id, "Paris is the capital of France")

    result = engram.query("What is its population?", context_id=session_id)

    keywords = result.get("keywords", [])
    matches = result.get("matches", [])
    assert {"population", "paris", "france"}.issubset(set(keywords))
    assert matches
    assert population_id in {stmt.get("id", "") for stmt, _ in matches}


# Tests for hit recording.


def test_engram_record_hit_record_hit() -> None:
    engram = Engram()
    engram.store("Paris France")

    engram.query("Paris")
    engram.record_hit(["paris"])

    assert engram.hit_count == 1


def test_engram_record_hit_record_hit_multiple_keywords() -> None:
    engram = Engram()
    engram.store("Paris is the capital of France")

    engram.query("Paris France")
    engram.record_hit(["paris", "france"])

    assert engram.hit_count == 1


def test_engram_record_hit_query_records_statement_candidacy() -> None:
    """Each returned match counts as a query against that statement."""
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")

    engram.query("capital of France")

    stmt = engram.get_statement(stmt_id)
    assert stmt.get("query_count", 0) == 1
    assert "hit_count" in stmt
    assert stmt.get("hit_count", 0) == 0


def test_engram_record_hit_record_hit_with_statement_id() -> None:
    """record_hit credits the answering statement when its id is given."""
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")

    result = engram.query("capital of France")
    assert "keywords" in result
    engram.record_hit(result.get("keywords", []), statement_id=stmt_id)

    stmt = engram.get_statement(stmt_id)
    assert stmt.get("hit_count", 0) == 1
    assert stmt.get("last_hit_available", False) is True


def test_engram_record_hit_record_hit_unknown_statement_id() -> None:
    """An unknown statement id updates keyword stats and nothing else."""
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")

    engram.query("capital of France")
    engram.record_hit(["capital"], statement_id="stmt_missing")

    stmt = engram.get_statement(stmt_id)
    assert engram.hit_count == 1
    assert engram.keywords.get("capital", {}).get("hit_count", 0) == 1
    assert "hit_count" in stmt
    assert stmt.get("hit_count", 0) == 0
    assert "last_hit_available" in stmt
    assert stmt.get("last_hit_available", False) is False


def test_engram_record_hit_pattern_query_records_statement_usage() -> None:
    """Pattern selection records both a query and a hit on the statement."""
    engram = Engram()
    stmt_id = engram.store("Hello there", pattern="HELLO")

    engram.pattern_query("hello")

    stmt = engram.get_statement(stmt_id)
    assert stmt.get("query_count", 0) == 1
    assert stmt.get("hit_count", 0) == 1
    assert stmt.get("last_hit_available", False) is True


def test_engram_evicting_without_the_store_locks_is_refused() -> None:
    engram = Engram()
    engram.store("First", tier=Tier.DYNAMIC)

    with pytest_raises(RuntimeError, match="mutation_lock and statement_lock"):
        engram.evict_least_recent_dynamic()

    assert metrics.get_dynamic_count(engram) == 1


# Tests for deterministic LRU eviction.


def test_eviction_lru_evicts_oldest_when_no_entry_was_reused() -> None:
    config = engram_config(capacity=3)
    engram = Engram(config=config)

    id1 = engram.store("First", tier=Tier.DYNAMIC)
    id2 = engram.store("Second", tier=Tier.DYNAMIC)
    id3 = engram.store("Third", tier=Tier.DYNAMIC)
    # Capacity reached, next store triggers eviction
    engram.store("Fourth", tier=Tier.DYNAMIC)

    # With no reuse, the first entry is least recently used.
    assert not engram.get_statement(id1)
    assert engram.get_statement(id2)
    assert engram.get_statement(id3)


def test_eviction_lru_preserves_recently_used_entries() -> None:
    """LRU evicts least recently used (oldest last_hit)."""
    cursor = [0]

    def clock() -> datetime:
        moment = datetime(2026, 8, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=cursor[0])
        cursor[0] += 1
        return moment

    config = engram_config(capacity=3)
    engram = Engram(config=config, clock=clock)

    id1 = engram.store("First", tier=Tier.DYNAMIC)
    id2 = engram.store("Second", tier=Tier.DYNAMIC)
    id3 = engram.store("Third", tier=Tier.DYNAMIC)

    # Record real hits on first and third through Engram, leaving second unused.
    engram.record_hit([], statement_id=id1)
    engram.record_hit([], statement_id=id3)

    # Store fourth: must evict second (never hit), preserving first and third.
    engram.store("Fourth", tier=Tier.DYNAMIC)

    assert engram.get_statement(id1).get("hit_count", 0) == 1
    assert not engram.get_statement(id2)
    assert engram.get_statement(id3).get("hit_count", 0) == 1


def test_eviction_lru_uses_recency_not_total_hit_count() -> None:
    cursor = [0]

    def clock() -> datetime:
        moment = datetime(2026, 8, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=cursor[0])
        cursor[0] += 1
        return moment

    config = engram_config(capacity=3)
    engram = Engram(config=config, clock=clock)

    id1 = engram.store("First", tier=Tier.DYNAMIC)
    id2 = engram.store("Second", tier=Tier.DYNAMIC)
    id3 = engram.store("Third", tier=Tier.DYNAMIC)

    # Hit second twice first (higher total hit count, older last_hit), then first and third once later.
    engram.record_hit([], statement_id=id2)
    engram.record_hit([], statement_id=id2)
    engram.record_hit([], statement_id=id1)
    engram.record_hit([], statement_id=id3)

    # Second has the oldest last_hit despite having more hits, so it is the LRU victim.
    engram.store("Fourth", tier=Tier.DYNAMIC)

    assert engram.get_statement(id1).get("hit_count", 0) == 1
    assert not engram.get_statement(id2)
    assert engram.get_statement(id3).get("hit_count", 0) == 1


def test_eviction_lru_ignores_hit_rate_when_ordering_candidates() -> None:
    cursor = [0]

    def clock() -> datetime:
        moment = datetime(2026, 8, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=cursor[0])
        cursor[0] += 1
        return moment

    config = engram_config(capacity=3)
    engram = Engram(config=config, clock=clock)

    id1 = engram.store("alpha entry", tier=Tier.DYNAMIC)
    id2 = engram.store("bravo entry", tier=Tier.DYNAMIC)
    id3 = engram.store("charlie entry", tier=Tier.DYNAMIC)

    # Bravo gets 8/10 hit rate earliest; alpha gets 1/10 later; charlie gets 5/10 latest.
    for _ in range(10):
        engram.query("bravo")
    for _ in range(8):
        engram.record_hit(["bravo"], statement_id=id2)

    for _ in range(10):
        engram.query("alpha")
    engram.record_hit(["alpha"], statement_id=id1)

    for _ in range(10):
        engram.query("charlie")
    for _ in range(5):
        engram.record_hit(["charlie"], statement_id=id3)

    # Bravo has the oldest last-hit timestamp despite its 0.8 hit rate, so LRU evicts it.
    engram.store("delta entry", tier=Tier.DYNAMIC)

    assert engram.get_statement(id1).get("hit_count", 0) == 1
    assert not engram.get_statement(id2)
    assert engram.get_statement(id3).get("hit_count", 0) == 5


def test_eviction_lru_has_no_hit_rate_protection() -> None:
    cursor = [0]

    def clock() -> datetime:
        moment = datetime(2026, 8, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=cursor[0])
        cursor[0] += 1
        return moment

    config = engram_config(capacity=3)
    engram = Engram(config=config, clock=clock)

    id1 = engram.store("alpha entry", tier=Tier.DYNAMIC)
    id2 = engram.store("bravo entry", tier=Tier.DYNAMIC)
    id3 = engram.store("charlie entry", tier=Tier.DYNAMIC)

    # Bravo has 0.5 hit rate at an earlier timestamp; alpha has 0.2 later; charlie has 0.5 latest.
    for _ in range(10):
        engram.query("bravo")
    for _ in range(5):
        engram.record_hit(["bravo"], statement_id=id2)

    for _ in range(10):
        engram.query("alpha")
    for _ in range(2):
        engram.record_hit(["alpha"], statement_id=id1)

    for _ in range(10):
        engram.query("charlie")
    for _ in range(5):
        engram.record_hit(["charlie"], statement_id=id3)

    # Hit rate does not create durable protection; bravo is least recent and is evicted.
    engram.store("delta entry", tier=Tier.DYNAMIC)

    assert engram.get_statement(id1).get("hit_count", 0) == 2
    assert not engram.get_statement(id2)
    assert engram.get_statement(id3).get("hit_count", 0) == 5


# Tests for session management.


def test_engram_sessions_create_session() -> None:
    engram = Engram()
    session_id = sessions.start_session(engram)

    assert session_id.startswith("sess_")
    assert metrics.get_session_count(engram) == 1


def test_engram_sessions_create_session_with_id() -> None:
    engram = Engram()
    session_id = sessions.start_session(engram, session_id="user_abc")

    assert session_id == "user_abc"


def test_engram_sessions_create_session_with_metadata() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="test", metadata={"human_id": "123"})

    with engram.session_lock:
        session = sessions.get_session(engram, "test")
        assert session.get("metadata", {}).get("human_id", "") == "123"


def test_engram_sessions_get_session() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="test")

    with engram.session_lock:
        session = sessions.get_session(engram, "test")

        assert session
        assert session.get("session_id", "") == "test"


def test_engram_sessions_get_session_requires_the_session_lock() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="test")

    with pytest_raises(RuntimeError, match="session_lock"):
        sessions.get_session(engram, "test")


def test_engram_sessions_get_session_create_if_missing() -> None:
    engram = Engram()

    with engram.session_lock:
        session = sessions.get_session(engram, "new_session", create_if_missing=True)

        assert session
        assert session.get("session_id", "") == "new_session"


def test_engram_sessions_get_session_not_found() -> None:
    engram = Engram()

    with engram.session_lock:
        session = sessions.get_session(engram, "nonexistent", create_if_missing=False)

    assert not session


def test_engram_sessions_update_session_context() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="test")

    sessions.update_session_context(engram, "test", "Previous response")

    with engram.session_lock:
        session = sessions.get_session(engram, "test")
        assert session.get("previous_response", "") == "Previous response"


def test_engram_sessions_update_session_context_not_found() -> None:
    engram = Engram()

    with pytest_raises(SessionNotFoundError):
        sessions.update_session_context(engram, "nonexistent", "Response")


def test_engram_sessions_delete_session() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="test")

    result = sessions.delete_session(engram, "test")

    assert result is True
    assert metrics.get_session_count(engram) == 0


def test_engram_sessions_delete_session_not_found() -> None:
    engram = Engram()

    result = sessions.delete_session(engram, "nonexistent")

    assert result is False


def test_engram_sessions_expire_sessions() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="old")
    sessions.start_session(engram, session_id="new")

    now = datetime.now(UTC)
    with engram.session_lock:
        old_session = sessions.get_session(engram, "old")
        old_session["last_active"] = now - timedelta(hours=2)

    count = sessions.expire_sessions(engram, now, inactive_threshold=timedelta(hours=1))

    assert count == 1
    assert metrics.get_session_count(engram) == 1
    assert "old" not in engram.sessions
    assert "new" in engram.sessions


def test_engram_sessions_list_sessions() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="a")
    sessions.start_session(engram, session_id="b")
    sessions.start_session(engram, session_id="c")

    session_list = sessions.list_sessions(engram)

    assert len(session_list) == 3


def test_engram_sessions_list_sessions_filtered() -> None:
    engram = Engram()
    sessions.start_session(engram, session_id="old")
    sessions.start_session(engram, session_id="new")

    with engram.session_lock:
        old_session = sessions.get_session(engram, "old")
        old_session["last_active"] = datetime.now(UTC) - timedelta(hours=2)

    session_list = sessions.list_sessions(engram, active_since=datetime.now(UTC) - timedelta(hours=1))

    assert len(session_list) == 1


def test_engram_sessions_session_limit_lru() -> None:
    config = engram_config(max_sessions=2, session_overflow=SessionOverflow.LRU)
    engram = Engram(config=config)

    sessions.start_session(engram, session_id="first")
    sessions.start_session(engram, session_id="second")
    sessions.start_session(engram, session_id="third")

    assert metrics.get_session_count(engram) == 2
    with engram.session_lock:
        assert not sessions.get_session(engram, "first", create_if_missing=False)


def test_engram_sessions_session_limit_reject() -> None:
    config = engram_config(max_sessions=2, session_overflow=SessionOverflow.REJECT)
    engram = Engram(config=config)

    sessions.start_session(engram, session_id="first")
    sessions.start_session(engram, session_id="second")

    with pytest_raises(SessionLimitExceededError):
        sessions.start_session(engram, session_id="third")


# Tests for process-memory lifetime.


def test_new_process_memory_starts_empty() -> None:
    first = Engram()
    first.store("Paris is the capital of France", tier=Tier.DYNAMIC)
    sessions.start_session(first, session_id="test")

    restarted = Engram()

    assert metrics.get_statement_count(first) == 1
    assert metrics.get_session_count(first) == 1
    assert metrics.get_statement_count(restarted) == 0
    assert metrics.get_session_count(restarted) == 0


def test_process_memory_keeps_runtime_configuration_without_serializing_it() -> None:
    config = engram_config(capacity=123, session_overflow=SessionOverflow.REJECT)
    engram = Engram(config=config)

    assert engram.config.get("capacity", 0) == 123
    assert engram.config.get("session_overflow", SessionOverflow.LRU) == SessionOverflow.REJECT


# Tests for initialization patterns.


def test_engram_initialization_load_corpus() -> None:
    engram = Engram()
    corpus = [
        "Paris is the capital of France",
        "London is the capital of England",
        "Berlin is the capital of Germany",
    ]

    count = engram.load_corpus(corpus, tier=Tier.STATIC)

    assert count == 3
    assert metrics.get_static_count(engram) == 3


def test_engram_initialization_loads_provided_static_data() -> None:
    engram = Engram()

    count = engram.load_static_data(
        [
            {"pattern": "HELLO", "response": "Hello!"},
            {"pattern": "I AM *", "response": "Nice to know.", "template": {"text": "Nice to meet you, {star1}."}},
        ]
    )

    assert count == 2
    assert metrics.get_static_count(engram) == 2
    assert metrics.get_dynamic_count(engram) == 0
    assert engram.pattern_query("hello")[2] == "Hello!"
    assert engram.pattern_query("I am Robin")[2] == "Nice to meet you, Robin."


def test_static_data_load_requires_a_fresh_engram() -> None:
    engram = Engram()
    engram.store("Process-local fact.", tier=Tier.DYNAMIC)

    with pytest_raises(ValueError, match="fresh Engram"):
        engram.load_static_data([{"pattern": "HELLO", "response": "Hello!"}])


def test_static_data_validation_precedes_mutation() -> None:
    engram = Engram()

    with pytest_raises(ValueError, match="response or template"):
        engram.load_static_data(
            [
                {"pattern": "HELLO", "response": "Hello!"},
                {"pattern": "INVALID", "response": ""},
            ]
        )

    assert engram.statements == []


# Tests for metrics.


def test_engram_metrics_get_metrics() -> None:
    engram = Engram()
    engram.store("Static", tier=Tier.STATIC)
    engram.store("Dynamic", tier=Tier.DYNAMIC)
    sessions.start_session(engram)
    engram.query("test")

    metric_data = metrics.get_metrics(engram)

    assert metric_data.get("statement_count", 0) == 2
    assert metric_data.get("static_count", 0) == 1
    assert metric_data.get("dynamic_count", 0) == 1
    assert metric_data.get("session_count", 0) == 1
    assert metric_data.get("query_count", 0) == 1


def test_engram_metrics_overall_hit_rate() -> None:
    engram = Engram()
    engram.store("Paris France")

    engram.query("Paris")
    engram.query("Paris")
    engram.record_hit(["paris"])

    assert metrics.get_overall_hit_rate(engram) == 0.5


# Tests for context-aware pattern matching with that/topic.


def test_engram_context_matching_pattern_with_topic() -> None:
    """Pattern with topic should match when session topic matches."""
    engram = Engram()
    session_id = sessions.start_session(engram)

    # Add patterns
    engram.store("Weather info", pattern="WHAT IS IT", topic="WEATHER")
    engram.store("General info", pattern="WHAT IS IT")

    # Without topic, general pattern wins
    result = engram.pattern_query("what is it", context_id=session_id)
    assert result
    assert result[2] == "General info"

    # Set topic in session
    with engram.session_lock:
        session = sessions.get_session(engram, session_id)
        predicates = session.get("predicates", {})
        predicates["topic"] = "WEATHER"

    # Now weather-specific pattern wins
    result = engram.pattern_query("what is it", context_id=session_id)
    assert result
    assert result[0].get("text", "") == "Weather info"


def test_engram_context_matching_pattern_with_that() -> None:
    """Pattern with that should match based on bot's previous response."""
    engram = Engram()
    session_id = sessions.start_session(engram)

    # Add patterns
    engram.store("Pizza follow-up", pattern="YES", that="DO YOU LIKE PIZZA")
    engram.store("General yes", pattern="YES")

    # Without previous response, general pattern wins
    result = engram.pattern_query("yes", context_id=session_id)
    assert result
    assert result[2] == "General yes"

    # Simulate previous response
    with engram.session_lock:
        session = sessions.get_session(engram, session_id)
        session_update_context(session, "Do you like pizza?", moment=engram.clock())

    # Now that-specific pattern wins
    result = engram.pattern_query("yes", context_id=session_id)
    assert result
    assert result[2] == "Pizza follow-up"


def test_engram_context_matching_pattern_with_topic_and_that() -> None:
    """Pattern with both topic and that should require both."""
    engram = Engram()
    topic_only_session = sessions.start_session(engram)
    that_only_session = sessions.start_session(engram)
    full_context_session = sessions.start_session(engram)

    # Add patterns with increasing specificity
    engram.store("Full context", pattern="HELLO", topic="GREETINGS", that="HI THERE")
    engram.store("Topic only", pattern="HELLO", topic="GREETINGS")
    engram.store("General", pattern="HELLO")

    with engram.session_lock:
        sessions.get_session(engram, topic_only_session).get("predicates", {})["topic"] = "GREETINGS"
        session_update_context(sessions.get_session(engram, that_only_session), "Hi there!", moment=engram.clock())
        full_session = sessions.get_session(engram, full_context_session)
        full_session.get("predicates", {})["topic"] = "GREETINGS"
        session_update_context(full_session, "Hi there!", moment=engram.clock())

    topic_result = engram.pattern_query("hello", context_id=topic_only_session)
    assert topic_result
    assert topic_result[2] == "Topic only"

    that_result = engram.pattern_query("hello", context_id=that_only_session)
    assert that_result
    assert that_result[2] == "General"

    full_result = engram.pattern_query("hello", context_id=full_context_session)
    assert full_result
    assert full_result[2] == "Full context"


def test_engram_context_matching_thatstar_in_template() -> None:
    """Thatstar captures should be available in templates."""
    engram = Engram()
    session_id = sessions.start_session(engram)

    # Add pattern with that wildcard and template using thatstar
    engram.store(
        "You mentioned {thatstar1}",
        pattern="YES",
        that="DO YOU LIKE *",
        template={"text": "You mentioned {thatstar1}"},
    )

    # Set up that context
    with engram.session_lock:
        session = sessions.get_session(engram, session_id)
        session_update_context(session, "Do you like pizza?", moment=engram.clock())

    result = engram.pattern_query("yes", context_id=session_id)
    assert result
    assert "pizza" in result[2]


def test_engram_context_matching_that_expands_contractions() -> None:
    engram = Engram()
    session_id = sessions.start_session(engram)
    engram.store("Yes I am.", pattern="YES", that="I AM *")
    with engram.session_lock:
        session = sessions.get_session(engram, session_id)
        session_update_context(session, "I'm ENGRAM.", moment=engram.clock())

    result = engram.pattern_query("yes", context_id=session_id)

    assert result
    assert result[2] == "Yes I am."


def test_engram_context_matching_redirect_keeps_that() -> None:
    engram = Engram()
    session_id = sessions.start_session(engram)
    engram.store("Pizza follow-up", pattern="YES", that="DO YOU LIKE PIZZA")
    engram.store("", pattern="SURE", template={"redirect": "YES"})
    with engram.session_lock:
        session = sessions.get_session(engram, session_id)
        session_update_context(session, "Do you like pizza?", moment=engram.clock())

    result = engram.pattern_query("sure", context_id=session_id)

    assert result
    assert result[2] == "Pizza follow-up"


def test_engram_polish_repairs_spliced_captures_but_keeps_authored_code() -> None:
    engram = Engram()
    authored = "Ranges count from zero. s[1:4] takes a slice, and pop() removes the last item."
    engram.store(authored, pattern="HOW DO I SLICE")
    engram.store("{star1} is a nice color.", pattern="I LIKE *")

    assert engram.pattern_query("How do I slice?")[2] == authored
    assert engram.pattern_query("i like blue")[2] == "Blue is a nice color."


def test_engram_redirect_reaches_a_learned_fact_alias() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    pipeline.chat(engram, "Sushi is good.", human_id="Robin")
    engram.store("", pattern="WHAT TASTES GOOD", template={"redirect": "what is good"})

    assert engram.pattern_query("What is good?", human_id="Robin")[2] == "Sushi is good."
    result = engram.pattern_query("What tastes good?", human_id="Robin")

    assert result
    assert result[2] == "Sushi is good."
    assert engram.pattern_query("What tastes good?", human_id="Alex")[2] == "Go on."


def test_engram_context_matching_set_topic_applies_to_the_next_sentence() -> None:
    engram = Engram()
    session_id = sessions.start_session(engram)
    engram.store(
        "",
        pattern="HELLO",
        template={"sequence": [{"set": {"name": "topic", "value": "WEATHER"}}, {"text": "Hello."}]},
    )
    engram.store("Weather info", pattern="WHAT IS IT", topic="WEATHER")
    engram.store("General info", pattern="WHAT IS IT")

    result = engram.pattern_query("Hello. What is it?", context_id=session_id)

    assert result
    assert result[2] == "Hello. Weather info"


def test_engram_context_matching_context_remains_available_in_process() -> None:
    engram = Engram()
    engram.store("Weather", pattern="INFO", topic="WEATHER", that="ASK ME")

    patterns = engram.pattern_matcher.get_patterns_with_context()
    found = False
    for pattern, _, that, topic in patterns:
        if pattern == "INFO":
            assert that == "ASK ME"
            assert topic == "WEATHER"
            found = True
    assert found


# Tests for word sets and bot properties.


def test_engram_sets_and_bot_properties_replace_and_read_sets() -> None:
    """The matcher's word sets change only through replace_sets and read back as copies."""
    engram = Engram()
    engram.pattern_matcher.replace_sets({"colors": ["red", "blue", "green"], "sizes": ["big"]})

    word_sets = engram.pattern_matcher.word_sets()
    assert word_sets == {"colors": ["red", "blue", "green"], "sizes": ["big"]}
    word_sets.get("colors", []).append("purple")
    assert engram.pattern_matcher.word_sets().get("colors", []) == ["red", "blue", "green"]


def test_engram_sets_and_bot_properties_set_pattern_matching() -> None:
    """Test {set:name} pattern matching through Engram."""
    engram = Engram()
    engram.pattern_matcher.replace_sets({"color": ["red", "blue", "green"]})
    engram.store("{star1} is a nice color!", pattern="I LIKE {set:color}")

    result = engram.pattern_query("i like blue")
    assert result
    assert "blue" in result[1]
    assert "nice color" in result[2]

    # Non-set word should not match
    result = engram.pattern_query("i like purple")
    assert not result


def test_engram_sets_and_bot_properties_bot_property_get_set() -> None:
    """Test getting and setting bot properties."""
    engram = Engram()

    # Default properties
    assert engram.pattern_matcher.bot_properties().get("name", "") == "ENGRAM"

    # Custom property
    engram.pattern_matcher.replace_bot_properties({**engram.pattern_matcher.bot_properties(), "master": "Alice"})
    assert engram.pattern_matcher.bot_properties().get("master", "") == "Alice"
    assert engram.pattern_matcher.bot_properties().get("unknown", "") == ""


def test_engram_sets_and_bot_properties_get_bot_properties() -> None:
    """Bot properties read back as an isolated copy."""
    engram = Engram()
    engram.pattern_matcher.replace_bot_properties({**engram.pattern_matcher.bot_properties(), "custom": "value"})

    props = engram.pattern_matcher.bot_properties()
    assert {"name", "custom"} <= props.keys()
    assert props.get("custom", "") == "value"
    props["custom"] = "changed"
    assert engram.pattern_matcher.bot_properties().get("custom", "") == "value"


def test_engram_sets_and_bot_properties_bot_pattern_matching() -> None:
    """Test {bot:name} pattern matching through Engram."""
    engram = Engram()
    engram.store("Yes, that's my name!", pattern="YOUR NAME IS {bot:name}")

    result = engram.pattern_query("your name is engram")
    assert result
    assert "my name" in result[2]

    # Wrong name should not match
    result = engram.pattern_query("your name is alice")
    assert not result


def test_engram_sets_and_bot_properties_sets_pattern_added_after_set() -> None:
    """Test that patterns can use sets added before pattern."""
    engram = Engram()

    # Add set first
    engram.pattern_matcher.replace_sets({"greeting": ["hello", "hi", "hey"]})

    # Then add pattern using set
    engram.store("Greeting received!", pattern="{set:greeting} THERE")

    result = engram.pattern_query("hello there")
    assert result
    assert "Greeting" in result[2]

    result = engram.pattern_query("hey there")
    assert result


# Tests for multi-sentence input processing.


def test_multi_sentence_input_selects_the_final_response() -> None:
    engram = Engram()
    engram.store("Hello to you!", pattern="HELLO")
    engram.store("Goodbye to you!", pattern="GOODBYE")

    result = engram.pattern_query("Hello. Goodbye.")
    assert result
    assert result[2] == "Hello to you! Goodbye to you!"


def test_multi_sentence_input_returns_selected_statement() -> None:
    engram = Engram()
    engram.store("First response", pattern="FIRST")
    stmt2_id = engram.store("Second response", pattern="SECOND")

    result = engram.pattern_query("First. Second.")
    assert result
    assert result[0].get("id", "") == stmt2_id


def test_multi_sentence_input_that_context_flows_between_sentences() -> None:
    """That context should flow between sentences in same input."""
    engram = Engram()
    session_id = sessions.start_session(engram)

    # First pattern sets up a question
    engram.store("Do you like pizza?", pattern="HELLO")

    # Second pattern only matches if 'that' is the pizza question
    engram.store("I like pizza too!", pattern="YES", that="DO YOU LIKE PIZZA")

    # Both in same input - the "YES" should match because
    # the first response becomes the 'that' for the second sentence
    result = engram.pattern_query("Hello. Yes.", context_id=session_id)
    assert result
    assert result[2] == "Do you like pizza? I like pizza too!"


def test_multi_sentence_input_no_match_returns_empty_result() -> None:
    """If no sentences match, the result is the empty tuple."""
    engram = Engram()
    engram.store("Hello!", pattern="HELLO")

    result = engram.pattern_query("Unknown. Also unknown.")
    assert not result


def test_multi_sentence_input_empty_input() -> None:
    """Empty input yields the empty tuple."""
    engram = Engram()
    engram.store("Hello!", pattern="HELLO")

    result = engram.pattern_query("")
    assert not result

    result = engram.pattern_query("   ")
    assert not result


# Priority prefers a statement among equals (keyword and pattern paths).


def test_statement_priority_pattern_query_prefers_priority() -> None:
    engram = Engram()
    engram.store("Standard answer", pattern="PRICING")
    engram.store("Priority answer", pattern="PRICING", priority=5)

    result = engram.pattern_query("pricing")

    assert result[2] == "Priority answer"


def test_statement_priority_query_priority_outranks_recency() -> None:
    engram = Engram()
    engram.store("shared topic boosted", priority=1)
    engram.store("shared topic plain")

    result = engram.query("shared topic")

    matches = result.get("matches", [])
    assert matches[0][0].get("text", "") == "shared topic boosted"
    assert matches[0][1] > 1.0  # priority added on top of the calibrated score


def test_statement_priority_priority_requires_a_match() -> None:
    engram = Engram()
    engram.store("boosted but unrelated", priority=5)

    result = engram.query("quantum tensor")

    assert "matches" in result
    assert result.get("matches", []) == []


# Tests for aging hit statistics.


def test_decay_statistics_decay_halves_counts() -> None:
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")
    query_result = {}
    for _ in range(4):
        query_result = engram.query("capital of France")
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)

    changed = metrics.decay_statistics(engram, factor=0.5)

    assert changed > 0
    stmt = engram.get_statement(stmt_id)
    assert stmt.get("query_count", 0) == 2
    assert stmt.get("hit_count", 0) == 1
    capital = engram.keywords.get("capital", {})
    assert capital.get("query_count", 0) == 2
    assert capital.get("hit_count", 0) == 1


def test_decay_statistics_repeated_decay_returns_entry_to_no_history() -> None:
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")
    query_result = {}
    for _ in range(4):
        query_result = engram.query("capital of France")
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)

    for _ in range(4):
        metrics.decay_statistics(engram, factor=0.5)

    stmt = engram.get_statement(stmt_id)
    assert "query_count" in stmt
    assert "hit_count" in stmt
    assert stmt.get("query_count", 0) == 0
    assert stmt.get("hit_count", 0) == 0
    assert stmt_id in engram.dynamic_statement_ids


def test_decay_statistics_decay_zero_resets_everything() -> None:
    engram = Engram()
    stmt_id = engram.store("Paris is the capital of France")
    query_result = {}
    for _ in range(4):
        query_result = engram.query("capital of France")
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)
    engram.record_hit(query_result.get("keywords", []), statement_id=stmt_id)

    metrics.decay_statistics(engram, factor=0.0)

    stmt = engram.get_statement(stmt_id)
    assert "query_count" in stmt
    assert stmt.get("query_count", 0) == 0
    for entry in engram.keywords.values():
        assert "query_count" in entry
        assert "hit_count" in entry
        assert entry.get("query_count", 0) == 0
        assert entry.get("hit_count", 0) == 0


def test_decay_statistics_decay_validates_factor() -> None:
    engram = Engram()
    with pytest_raises(ValueError):
        metrics.decay_statistics(engram, factor=1.0)
    with pytest_raises(ValueError):
        metrics.decay_statistics(engram, factor=-0.1)
    with pytest_raises(ValueError):
        metrics.decay_statistics(engram, factor=False)
    with pytest_raises(ValueError):
        metrics.decay_statistics(engram, factor=float("nan"))


# Integration tests for spelling correction and response polish.


def test_input_output_cleanup_pattern_query_leaves_typos_unmatched() -> None:
    engram = Engram()
    engram.store("Cats are small felines.", pattern="TELL ME ABOUT CATS")

    assert engram.pattern_query("tell me abotu cats") == ()


def test_input_output_cleanup_query_corrects_typo() -> None:
    engram = Engram()
    engram.store("The capital of France is Paris.")

    result = engram.query("capitla of france")

    assert result.get("matches", [])
    assert "capital" in result.get("keywords", [])


def test_input_output_cleanup_spell_correction_disabled() -> None:
    config = engram_config(use_spell_correction=False)
    engram = Engram(config=config)
    engram.store("The capital of France is Paris.")

    result = engram.query("capitla")

    assert result.get("matches", []) == []
    assert "capitla" in result.get("keywords", [])
    assert "capital" not in result.get("keywords", [])


def test_input_output_cleanup_response_polish_repairs_casing() -> None:
    engram = Engram()
    engram.store("you said {star1}. i heard you.", pattern="ECHO *")

    result = engram.pattern_query("echo something loud")

    assert result[2] == "You said something loud. I heard you."


def test_input_output_cleanup_wildcard_capture_preserves_caller_name_casing() -> None:
    engram = Engram()
    engram.store("Nice to meet you, {star1}!", pattern="MY NAME IS *")

    result = engram.pattern_query("My name is Robin.")

    assert result[1] == ["Robin"]
    assert result[2] == "Nice to meet you, Robin!"


def test_input_output_cleanup_response_polish_disabled() -> None:
    config = engram_config(polish_responses=False)
    engram = Engram(config=config)
    engram.store("you said {star1}.", pattern="ECHO *")

    result = engram.pattern_query("echo something")

    assert result[2] == "you said something."


def test_input_output_cleanup_sentiment_clause_flow_end_to_end() -> None:
    """The conversation scenario: compound 'I am' input gets a clean, trimmed reply."""
    engram = Engram()
    engram.store(
        "Nice to know.",
        pattern="I AM *",
        template={
            "sequence": [
                {"set": {"name": "_mood", "value": "{sentiment:{star1}}"}},
                {
                    "condition": {
                        "name": "_mood",
                        "branches": [
                            {
                                "value": "negative",
                                "then": {"text": "i'm sorry to hear you're {clause:{star1}}. Want to talk about it?"},
                            },
                            {"then": {"text": "Nice to know you're {clause:{star1}}."}},
                        ],
                    }
                },
            ]
        },
    )

    result = engram.pattern_query("I'm tired, I have been working really hard.")

    assert result[2] == "I'm sorry to hear you're tired. Want to talk about it?"


# The catch-all template can branch on input intent via {qtype:...}.


INTENT_CATCHALL_TEMPLATE = {
    "sequence": [
        {"set": {"name": "_kind", "value": "{qtype:{request}}"}},
        {
            "condition": {
                "name": "_kind",
                "branches": [
                    {"value": "question", "then": {"text": "I don't know that one yet."}},
                    {"then": {"text": "Tell me more about that."}},
                ],
            }
        },
    ]
}


def test_question_aware_catchall_question_gets_question_fallback() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC, template=INTENT_CATCHALL_TEMPLATE)
    result = engram.pattern_query("Where is the nearest coffee shop?")
    assert result[2] == "I don't know that one yet."


def test_question_aware_catchall_statement_gets_statement_fallback() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC, template=INTENT_CATCHALL_TEMPLATE)
    result = engram.pattern_query("The coffee here tastes burnt")
    assert result[2] == "Tell me more about that."


# Underscore-prefixed predicates are template-local, never session state.


def test_scratch_predicates_scratch_predicate_does_not_persist() -> None:
    engram = Engram()
    engram.store(
        "Noted.",
        pattern="I AM *",
        template={
            "sequence": [
                {"set": {"name": "_mood", "value": "{sentiment:{star1}}"}},
                {"set": {"name": "last_feeling", "value": "{clause:{star1}}"}},
                {"text": "Noted."},
            ]
        },
    )
    session_id = sessions.start_session(engram, session_id="scratch")

    engram.pattern_query("I am delighted", context_id=session_id)

    predicates = engram.sessions.get("scratch", {}).get("predicates", {})
    assert "_mood" not in predicates
    assert predicates.get("last_feeling", "") == "delighted"


def test_scratch_predicates_leaked_scratch_purged_from_existing_sessions() -> None:
    engram = Engram()
    engram.store("Okay.", pattern="HELLO")
    session_id = sessions.start_session(engram, session_id="existing")
    existing_predicates = engram.sessions.get("existing", {}).get("predicates", {})
    existing_predicates["_mood"] = "stale"

    engram.pattern_query("hello", context_id=session_id)

    existing_session = engram.sessions.get("existing", {})
    assert "predicates" in existing_session
    assert "_mood" not in existing_session.get("predicates", {})


def test_query_session_symmetry_query_creates_missing_session() -> None:
    """query() creates the session like pattern_query does."""
    engram = Engram()
    engram.store("Paris is the capital of France")

    engram.query("capital of France", context_id="fresh_session")

    assert "fresh_session" in engram.sessions


# Engine-level regressions from the 100-turn conversation soak.


def test_soak_regressions_typo_question_not_learned_as_fact() -> None:
    """Spelling correction reveals a typo'd question before fact learning."""
    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Fallback.", pattern="*", tier=Tier.STATIC)
    engram.store("It is time.", pattern="WHAT TIME IS IT", tier=Tier.STATIC)

    engram.pattern_query("waht is rust")

    patterns = [s.get("pattern", "") for s in engram.statements]
    assert "WAHT" not in patterns


def test_soak_regressions_possessive_sentence_not_greeted() -> None:
    """'His name is Rex.' must not stem-match a greeting pattern."""
    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Hi there!", pattern="HI *", tier=Tier.STATIC)
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)

    result = engram.pattern_query("His name is Rex.")

    assert result[2] != "Hi there!"


def test_soak_regressions_learned_facts_keep_the_category() -> None:

    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)

    for i in range(12):
        result = engram.pattern_query(f"Gadget{i} is a useful tool")
        assert result[2] == "Go on."

    learned = [item for item in engram.statements if item.get("tier", Tier.STATIC) == Tier.DYNAMIC]
    assert len(learned) == 12


def test_user_assertions_answer_only_their_speaker() -> None:
    engram = Engram()
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)

    engram.pattern_query(
        "The support code is 9999.",
        human_id="user-a",
    )

    assert engram.pattern_query("What is the support code?", human_id="user-b")[2] == "Go on."
    assert engram.pattern_query("What is the support code?")[2] == "Go on."
    assert engram.pattern_query("What is the support code?", human_id="user-a")[2] == "The support code is 9999."
    learned_ids = engram.pattern_statements.get("SUPPORT CODE", [])
    assert [engram.get_statement(learned_id).get("introduced_by_human_id", "") for learned_id in learned_ids] == ["user-a"]


# Research facts enter shared knowledge without entering a user context.


def test_external_fact_ingestion_add_fact_is_unattributed_and_globally_retrievable() -> None:
    engram = Engram()

    stmt_id = engram.add_fact(
        "Tokyo is the capital of Japan",
        source_label="research-tool",
    )

    stmt = engram.get_statement(stmt_id)
    assert "introduced_by_human_id" in stmt
    assert stmt.get("introduced_by_human_id", "") == ""
    assert stmt.get("source_label", "") == "research-tool"
    assert engram.sessions == {}
    assert engram.pattern_query("What is Tokyo?", human_id="carol")[2] == ("Tokyo is the capital of Japan.")
    assert metrics.get_dynamic_count(engram) == 1
    assert "WHAT IS TOKYO" in stmt.get("pattern_aliases", [])


def test_external_fact_ingestion_fact_aliases_remain_until_retirement() -> None:
    engram = Engram()
    stmt_id = engram.add_fact("Tokyo is the capital of Japan")

    assert engram.pattern_query("What is Tokyo?")[2] == "Tokyo is the capital of Japan."
    assert engram.pattern_statements.get("WHAT IS TOKYO", []) == [stmt_id]

    engram.retire_statement(stmt_id)
    assert engram.pattern_query("What is Tokyo?") == ()
    assert "WHAT IS TOKYO" not in engram.pattern_statements


def test_external_fact_ingestion_add_fact_retains_unstructured_text() -> None:
    engram = Engram()

    stmt_id = engram.add_fact("Sushi: good, portable, and widely available.")

    stored = engram.get_statement(stmt_id)
    assert stored.get("text", "") == ("Sushi: good, portable, and widely available.")
    assert "pattern" in stored
    assert stored.get("pattern", "") == ""


def test_external_fact_ingestion_add_fact_is_idempotent_for_existing_fact() -> None:
    engram = Engram()

    first = engram.add_fact("Tokyo is the capital of Japan")
    second = engram.add_fact("Tokyo is the capital of Japan")

    assert second == first
    assert sum(stmt.get("pattern", "") == "TOKYO" for stmt in engram.statements) == 1


def test_external_fact_ingestion_add_fact_validates_input() -> None:
    engram = Engram()

    with pytest_raises(ValueError):
        engram.add_fact("")
    with pytest_raises(ValueError):
        engram.add_fact("A fact", source_label=())


# A known fact stays stored. The matched category is what is spoken.


def test_known_fact_contradiction_keeps_the_category_and_replaces_the_stored_fact() -> None:

    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    engram.pattern_query("The sky is blue.")
    result = engram.pattern_query("The sky is green.")

    assert result[2] == "Go on."
    assert engram.pattern_query("What is the sky?")[2] == "The sky is green."
    stored = [item for item in engram.statements if item.get("pattern", "") == "SKY"]
    assert len(stored) == 1


def test_known_fact_restatement_keeps_the_category() -> None:

    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    engram.pattern_query("The sky is blue.")
    result = engram.pattern_query("The sky is blue.")

    assert result[2] == "Go on."
    stored = [item for item in engram.statements if item.get("pattern", "") == "SKY"]
    assert len(stored) == 1


# Learned facts are keyword-indexed under their full content.


def test_fact_content_retrieval_yes_no_question_keeps_the_wildcard_category() -> None:

    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    engram.pattern_query("The sky is blue.")

    result = pipeline.respond(engram, "Is the sky blue?")

    assert result.get("source", "") == "pattern"
    assert result.get("response", "") == "Go on."
    assert engram.pattern_query("What is the sky?")[2] == "The sky is blue."


def test_fact_content_retrieval_who_is_pattern_generated() -> None:
    engram = Engram(config=engram_config(learn_human_facts=True))
    engram.store("Go on.", pattern="*", tier=Tier.STATIC)
    engram.pattern_query("Rex is a golden retriever.")

    assert engram.pattern_query("Who is rex?")[2] == "Rex is a golden retriever."
