"""Strict fixed-query Proposition projection boundary tests for EGR-704."""

from copy import deepcopy
from json import dumps as json_dumps, loads as json_loads

from pytest import approx as pytest_approx, mark as pytest_mark, raises as pytest_raises

from engram.constants_graph import PROPOSITION_PROJECTION_FIELDS, UNCONSTRAINED_ASSERTION_BASIS, PropositionProjectionQuery
from engram.core import Engram
from engram.errors import InvalidRequestError
from engram.graph import (
    MemGraphConnection,
    proposition_projection_from_graph_row,
    proposition_projection_to_dict,
    validate_proposition_projection,
)

# Read-only graph rows: every use copies them before handing them to a fake driver or mutating them.
STRUCTURED_PROPOSITION_ROW = {
    "proposition_id": "proposition:01J5M6Q9J8",
    "subject_entity_id": "entity:alan-turing",
    "predicate_id": "predicate:birth-date",
    "object_entity_id": "entity:1912-06-23",
    "polarity": "positive",
    "modality_family": "none",
    "modality_operator": "none",
    "argument_count": 2,
    "qualification_count": 0,
    "context_count": 0,
    "applicability_count": 0,
    "invalidated_at": "",
    "invalidated_at_available": False,
    "system_from": "2026-08-01T00:00:00Z",
    "system_from_available": True,
    "system_to": "",
    "system_to_available": False,
    "valid_from": "1912-06-23T00:00:00Z",
    "valid_from_available": True,
    "valid_to": "",
    "valid_to_available": False,
    "predicate_canonical": True,
    "trust_category": "verified_public",
    "trust_category_available": True,
    "supplied_trust": 0.84,
    "supplied_trust_available": True,
    "structured_match": 1.0,
    "structured_match_available": True,
    "semantic_similarity": 0.0,
    "semantic_similarity_available": False,
}

SEMANTIC_PROPOSITION_ROW = {
    **STRUCTURED_PROPOSITION_ROW,
    "structured_match": 0.0,
    "structured_match_available": False,
    "semantic_similarity": 0.81,
    "semantic_similarity_available": True,
}


def test_structured_projection_uses_fixed_query_and_safe_exact_fields() -> None:
    client = MemGraphConnection()
    captured = {}

    def execute(query: str, parameters=()) -> list[dict[str, object]]:
        captured.update({"query": query, "parameters": parameters})
        result = [dict(STRUCTURED_PROPOSITION_ROW)]
        return result

    client.execute = execute
    projections = client.structured_proposition_projections(
        "Alan Turing",
        projection_id=PropositionProjectionQuery.STRUCTURED_ENTITY,
        limit=3,
    )

    assert len(projections) == 1
    projection = projections[0]
    assert type(projection) is dict
    assert projection.get("projection_id", "") == PropositionProjectionQuery.STRUCTURED_ENTITY
    assert "vector_index_id_available" in projection
    assert projection.get("vector_index_id_available", False) is False
    assert projection.get("structured_match", 0.0) == 1.0
    assert "semantic_similarity_available" in projection
    assert projection.get("semantic_similarity_available", False) is False
    assert set(STRUCTURED_PROPOSITION_ROW) == PROPOSITION_PROJECTION_FIELDS
    assert captured.get("parameters", {}) == {"value": "Alan Turing", "limit": 3, **UNCONSTRAINED_ASSERTION_BASIS}
    assert "Alan Turing" not in captured.get("query", "")
    assert "subject.canonical_id AS subject_entity_id" in captured.get("query", "")
    assert "predicate.canonical_id AS predicate_id" in captured.get("query", "")
    assert "object.canonical_id AS object_entity_id" in captured.get("query", "")
    assert "c.subject AS subject" not in captured.get("query", "")
    assert "c.predicate AS predicate" not in captured.get("query", "")
    assert "c.object AS object" not in captured.get("query", "")
    assert "properties(" not in captured.get("query", "").lower()
    assert "null" not in json_dumps(proposition_projection_to_dict(projection), sort_keys=True)


def test_vector_projection_preserves_fixed_index_and_raw_similarity() -> None:
    client = MemGraphConnection()
    captured = {}

    def execute(query: str, parameters=()) -> list[dict[str, object]]:
        # The projection read comes first; a short window is followed by the index reach read.
        if "AS reached" in query:
            reach_result: list[dict[str, object]] = [{"reached": 1}]
            return reach_result
        captured.setdefault("query", query)
        captured.setdefault("parameters", parameters)
        result = [dict(SEMANTIC_PROPOSITION_ROW)]
        return result

    client.execute = execute
    point_window = {
        "basis_start": "2026-08-12T18:00:00Z",
        "basis_start_available": True,
        "basis_end": "2026-08-12T18:00:00Z",
        "basis_end_available": True,
        "basis_end_inclusive": True,
    }
    projections = client.vector_search_proposition_projections(
        [0.0, 1.0],
        index_name="proposition_embeddings",
        limit=7,
        min_similarity=0.45,
        basis_window=point_window,
    )

    projection = projections[0]
    assert projection.get("projection_id", "") == PropositionProjectionQuery.VECTOR
    assert projection.get("vector_index_id", "") == "proposition_embeddings"
    assert projection.get("vector_index_id_available", False) is True
    assert projection.get("semantic_similarity", 0.0) == pytest_approx(0.81)
    assert "structured_match_available" in projection
    assert projection.get("structured_match_available", False) is False
    assert "CALL vector_search.search" in captured.get("query", "")
    assert captured.get("parameters", {}) == {
        "index_name": "proposition_embeddings",
        "limit": 7,
        "window": 7,
        "query_embedding": [0.0, 1.0],
        "min_similarity": 0.45,
        **point_window,
    }


@pytest_mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.pop("proposition_id"), "invalid fields"),
        (lambda row: row.update({"raw_proposition": "secret"}), "invalid fields"),
        (lambda row: row.update({"proposition_id": "x" * 257}), "256 UTF-8 bytes"),
        (lambda row: row.update({"proposition_id": "proposition id"}), "whitespace"),
        (lambda row: row.update({"system_to": "2026-08-02T00:00:00Z"}), "empty when unavailable"),
        (lambda row: row.update({"valid_from": "2026-08-01T00:00:00+00:00"}), "ending in Z"),
        (
            lambda row: row.update(
                {
                    "valid_to": "1900-01-01T00:00:00Z",
                    "valid_to_available": True,
                }
            ),
            "valid_from must be earlier",
        ),
        (lambda row: row.update({"supplied_trust": float("nan")}), "finite"),
        (lambda row: row.update({"structured_match": 0.0, "structured_match_available": False}), "measurements"),
    ],
)
def test_projection_decoder_rejects_malformed_or_content_bearing_rows(mutate, message) -> None:
    row = dict(STRUCTURED_PROPOSITION_ROW)
    mutate(row)

    with pytest_raises(InvalidRequestError, match=message):
        proposition_projection_from_graph_row(row, PropositionProjectionQuery.STRUCTURED_ENTITY)


def test_projection_decoder_normalizes_external_nulls_at_boundary() -> None:
    row = dict(STRUCTURED_PROPOSITION_ROW)
    external_null = json_loads("null")
    for field in ("invalidated_at", "system_to", "valid_to"):
        row[field] = external_null
    row.update(
        {
            "trust_category": external_null,
            "trust_category_available": False,
            "supplied_trust": external_null,
            "supplied_trust_available": False,
        }
    )

    projection = proposition_projection_from_graph_row(row, PropositionProjectionQuery.STRUCTURED_ENTITY)

    for field in ("invalidated_at", "system_to", "valid_to", "trust_category", "supplied_trust"):
        assert field in projection
    assert projection.get("invalidated_at", "") == projection.get("system_to", "") == projection.get("valid_to", "") == ""
    assert projection.get("trust_category", "") == ""
    assert projection.get("supplied_trust", 0.0) == 0.0
    assert "null" not in json_dumps(proposition_projection_to_dict(projection), sort_keys=True)


def test_projection_validation_revalidates_and_copies_mutable_records() -> None:
    source = proposition_projection_from_graph_row(dict(STRUCTURED_PROPOSITION_ROW), PropositionProjectionQuery.STRUCTURED_ENTITY)
    validated = validate_proposition_projection(source)

    assert type(validated) is dict
    assert validated == source
    assert validated is not source
    source["proposition_id"] = "proposition:mutated"
    assert validated.get("proposition_id", "") == "proposition:01J5M6Q9J8"

    malformed = dict(validated)
    malformed["unexpected"] = "value"
    with pytest_raises(InvalidRequestError, match="invalid fields"):
        validate_proposition_projection(malformed)


def test_projection_boundary_deduplicates_identical_rows_and_rejects_conflicts() -> None:
    client = MemGraphConnection()
    client.execute = lambda query, parameters=(): [dict(STRUCTURED_PROPOSITION_ROW), deepcopy(STRUCTURED_PROPOSITION_ROW)]

    assert (
        len(
            client.structured_proposition_projections(
                "Turing", projection_id=PropositionProjectionQuery.STRUCTURED_KEYWORD, limit=2
            )
        )
        == 1
    )

    conflict = dict(STRUCTURED_PROPOSITION_ROW)
    conflict["object_entity_id"] = "entity:conflict"
    client.execute = lambda query, parameters=(): [dict(STRUCTURED_PROPOSITION_ROW), conflict]
    with pytest_raises(InvalidRequestError, match="conflicting Proposition projections"):
        client.structured_proposition_projections("Turing", projection_id=PropositionProjectionQuery.STRUCTURED_KEYWORD, limit=2)


def test_projection_boundary_rejects_excess_rows_and_untrusted_identifiers() -> None:
    client = MemGraphConnection()
    client.execute = lambda query, parameters=(): [dict(STRUCTURED_PROPOSITION_ROW), deepcopy(STRUCTURED_PROPOSITION_ROW)]

    with pytest_raises(InvalidRequestError, match="more rows than requested"):
        client.structured_proposition_projections("Turing", projection_id=PropositionProjectionQuery.STRUCTURED_KEYWORD, limit=1)
    with pytest_raises(InvalidRequestError, match="unsupported"):
        client.structured_proposition_projections("Turing", projection_id=PropositionProjectionQuery.VECTOR)
    with pytest_raises(InvalidRequestError, match="vector index"):
        client.vector_search_proposition_projections([0.0], index_name="bad index")
    with pytest_raises(InvalidRequestError, match="finite numeric"):
        client.vector_search_proposition_projections([float("inf")])
    with pytest_raises(InvalidRequestError, match="65536 dimensions"):
        client.vector_search_proposition_projections([0.0] * 65_537)


def test_transport_neutral_structured_projection_boundary_is_bounded(monkeypatch) -> None:
    first_projection = proposition_projection_from_graph_row(
        dict(STRUCTURED_PROPOSITION_ROW), PropositionProjectionQuery.STRUCTURED_ENTITY
    )
    second_row = dict(STRUCTURED_PROPOSITION_ROW)
    second_row["proposition_id"] = "proposition:01J5M6Q9J9"
    second_projection = proposition_projection_from_graph_row(second_row, PropositionProjectionQuery.STRUCTURED_ENTITY)
    third_row = dict(STRUCTURED_PROPOSITION_ROW)
    third_row["proposition_id"] = "proposition:01J5M6Q9JA"
    third_projection = proposition_projection_from_graph_row(third_row, PropositionProjectionQuery.STRUCTURED_ENTITY)
    calls = []

    def structured_proposition_projections(value, *, projection_id, limit=10, basis_window=UNCONSTRAINED_ASSERTION_BASIS):
        assert basis_window == UNCONSTRAINED_ASSERTION_BASIS
        assert projection_id == PropositionProjectionQuery.STRUCTURED_ENTITY
        calls.append((value, limit))
        if value == "Alan Turing":
            result = [first_projection, second_projection][:limit]
            return result
        if value == "Bletchley Park":
            result = [third_projection][:limit]
            return result
        raise AssertionError(f"unexpected lookup after row budget was spent: {value}")

    engine = Engram()
    client = MemGraphConnection()
    monkeypatch.setattr(client, "structured_proposition_projections", structured_proposition_projections)
    engine.internal_graph_client = client
    monkeypatch.setattr(
        "engram.graph_recall.extract_entities",
        lambda internal_text: [{"text": "Alan Turing"}, {"text": "Bletchley Park"}, {"text": "Cambridge"}],
    )

    result = engine.structured_proposition_projections("Where did Alan Turing work at Bletchley Park?", row_limit=3)

    assert calls == [("Alan Turing", 3), ("Bletchley Park", 1)]
    assert result == [first_projection, second_projection, third_projection]

    calls.clear()
    single = engine.structured_proposition_projections("Who was Alan Turing?", row_limit=1)
    assert calls == [("Alan Turing", 1)]
    assert single == [first_projection]
    with pytest_raises(ValueError, match="0 through 1000"):
        engine.structured_proposition_projections("query", row_limit=1_001)


def test_transport_neutral_structured_projection_caps_zero_row_query_attempts(monkeypatch) -> None:
    calls = []

    def structured_proposition_projections(value, *, projection_id, limit=10, basis_window=UNCONSTRAINED_ASSERTION_BASIS):
        del basis_window
        calls.append((value, projection_id, limit))
        result = []
        return result

    engine = Engram()
    client = MemGraphConnection()
    monkeypatch.setattr(client, "structured_proposition_projections", structured_proposition_projections)
    engine.internal_graph_client = client
    monkeypatch.setattr(
        "engram.graph_recall.extract_entities",
        lambda internal_text: [{"text": f"entity-{index}"} for index in range(5)],
    )

    result = engine.structured_proposition_projections("query", row_limit=10)

    assert result == []
    assert tuple(value for value, internal_projection_id, internal_limit in calls) == (
        "entity-0",
        "entity-1",
        "entity-2",
        "query",
    )


def test_transport_neutral_vector_projection_fails_soft_and_logs_only_the_failure_class(monkeypatch, caplog) -> None:
    sensitive_proposition_id = "proposition:sensitive-customer-identifier"
    calls = 0

    def broken_vector_search(*internal_args, **internal_kwargs):
        nonlocal calls
        del internal_args, internal_kwargs
        calls += 1
        raise InvalidRequestError(f"malformed graph row for {sensitive_proposition_id}")

    engine = Engram()
    client = MemGraphConnection()
    monkeypatch.setattr(client, "vector_search_proposition_projections", broken_vector_search)
    engine.internal_graph_client = client
    assert "graph" in engine.config
    engine.config.get("graph", {}).update(
        {
            "enabled": True,
            "vector_enabled": True,
            "vector_index_name": "proposition_premise_embeddings",
            "vector_min_similarity": 0.0,
            "vector_limit": 3,
        }
    )
    monkeypatch.setattr(engine, "encode_graph_query", lambda internal_text: [0.0] * 384)

    assert engine.graph_vector_proposition_projections("query", limit=3) == []
    assert calls == 1
    # The operator log names the failure class and origin, never the graph values in its message.
    assert "InvalidRequestError" in caplog.text
    assert sensitive_proposition_id not in caplog.text

    projection = proposition_projection_from_graph_row(
        dict(SEMANTIC_PROPOSITION_ROW),
        PropositionProjectionQuery.VECTOR,
        "proposition_premise_embeddings",
    )

    def over_returning_vector_search(*internal_args, **internal_kwargs):
        del internal_args, internal_kwargs
        result = [projection, projection, projection, projection]
        return result

    over_returning_client = MemGraphConnection()
    monkeypatch.setattr(over_returning_client, "vector_search_proposition_projections", over_returning_vector_search)
    engine.internal_graph_client = over_returning_client

    assert engine.graph_vector_proposition_projections("query", limit=3) == []


def test_fixed_by_id_projection_supports_publication_revalidation() -> None:
    client = MemGraphConnection()
    captured = {}
    row = dict(STRUCTURED_PROPOSITION_ROW)
    row.update(
        {
            "structured_match": 0.0,
            "structured_match_available": False,
            "semantic_similarity": 0.0,
            "semantic_similarity_available": False,
        }
    )

    def execute(query: str, parameters=()) -> list[dict[str, object]]:
        captured.update({"query": query, "parameters": parameters})
        result = [row]
        return result

    client.execute = execute
    projections = client.proposition_projection_by_id("proposition:01J5M6Q9J8")

    assert len(projections) == 1
    by_id_projection = projections[0]
    assert by_id_projection.get("projection_id", "") == PropositionProjectionQuery.BY_ID
    assert "structured_match_available" in by_id_projection
    assert by_id_projection.get("structured_match_available", False) is False
    assert "semantic_similarity_available" in by_id_projection
    assert by_id_projection.get("semantic_similarity_available", False) is False
    assert captured.get("parameters", {}) == {"proposition_id": "proposition:01J5M6Q9J8", **UNCONSTRAINED_ASSERTION_BASIS}
    assert "c.id = $proposition_id" in captured.get("query", "")
    assert "LIMIT 2" in captured.get("query", "")
    assert "c.subject AS subject" not in captured.get("query", "")

    conflicting = deepcopy(row)
    conflicting["object_entity_id"] = "entity:conflicting-object"
    client.execute = lambda query, parameters=(): [row, conflicting]
    with pytest_raises(InvalidRequestError, match="more rows than requested"):
        client.proposition_projection_by_id("proposition:01J5M6Q9J8")

    engine = Engram()
    engine.internal_graph_client = client
    client.execute = execute
    assert engine.current_proposition_projection("proposition:01J5M6Q9J8") == tuple(projections)
