"""Knowledge Graph integration for ENGRAM.

Connects to a Bolt graph database (Memgraph, Neo4j, or another Bolt/Cypher
store) through the neo4j driver. Runtime access is strictly read-only: every
public execution path rejects mutating Cypher before reaching the database.

Graph unavailability and query failure remain explicit; an empty row list means
only that a successful read matched no records. A read has no deadline; a database
that stops answering is detected by the TCP keepalive watchdog (graph_keepalive.py);
see ``MemGraphConnection``.
"""

from asyncio import (
    all_tasks as asyncio_all_tasks,
    current_task as asyncio_current_task,
    get_running_loop as asyncio_get_running_loop,
    new_event_loop as asyncio_new_event_loop,
    run_coroutine_threadsafe as asyncio_run_coroutine_threadsafe,
    to_thread as asyncio_to_thread,
    wait as asyncio_wait,
)
from collections.abc import Mapping
from concurrent.futures import wait as futures_wait
from datetime import datetime, timedelta
from logging import getLogger as logging_getLogger
from math import isfinite as math_isfinite
from ssl import SSLError, create_default_context
from threading import Lock as threading_Lock, RLock as threading_RLock, Thread as threading_Thread
from uuid import UUID

from neo4j import AsyncGraphDatabase
from neo4j.exceptions import ClientError, DriverError, Neo4jError, ServiceUnavailable, SessionExpired
from neo4j.time import Date as neo4j_Date, DateTime as neo4j_DateTime, Time as neo4j_Time

from engram.constants import (
    DEFAULT_GRAPH_HOST,
    DEFAULT_GRAPH_PORT,
    DEFAULT_GRAPH_VECTOR_LIMIT,
    DEFAULT_VECTOR_MIN_SIMILARITY,
    MAX_GRAPH_VECTOR_LIMIT,
    PROPOSITION_VECTOR_INDEX_NAME,
)
from engram.constants_evidence import MAX_PROPOSITION_TRUST_CATEGORY_BYTES
from engram.constants_graph import (
    ASSERTION_BASIS_WINDOW_FIELDS,
    CANONICAL_ENTITY_MATCH_QUERY,
    CANONICAL_PREDICATE_MATCH_QUERY,
    GRAPH_KEEPALIVE_CHECK_SECONDS,
    MAX_PROPOSITION_PROJECTION_EMBEDDING_DIMENSIONS,
    MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES,
    MAX_PROPOSITION_PROJECTION_ROWS,
    MAX_PROPOSITION_PROJECTION_STRUCTURE_COUNT,
    MAX_PROPOSITION_PROJECTION_TERM_BYTES,
    MAX_PROPOSITION_PROJECTION_TIMESTAMP_BYTES,
    MAX_VECTOR_INDEX_NAME_BYTES,
    PROPOSITION_MODALITY_OPERATORS,
    PROPOSITION_POLARITIES,
    PROPOSITION_PROJECTION_ASSERTION_SELECTION,
    PROPOSITION_PROJECTION_BY_ID_QUERY,
    PROPOSITION_PROJECTION_FIELDS,
    PROPOSITION_PROJECTION_RECORD_FIELDS,
    PROPOSITION_PROJECTION_RETURN,
    RELATION_ONE_HOP_PROPOSITION_PROJECTION_QUERY,
    RELATION_ONE_HOP_RESULT_FIELDS,
    STRUCTURED_ENTITY_PROPOSITION_PROJECTION_QUERY,
    STRUCTURED_KEYWORD_PROPOSITION_PROJECTION_QUERY,
    UNCONSTRAINED_ASSERTION_BASIS,
    VECTOR_INDEX_NAME,
    VECTOR_INDEX_NEGATIVE_DISTANCE_QUERY,
    VECTOR_INDEX_REACH_QUERY,
    VECTOR_PROPOSITION_PROJECTION_QUERY,
    VECTOR_SEARCH_PROPOSITIONS_QUERY,
    WRITE_CLAUSE,
    PropositionProjectionQuery,
)
from engram.constants_identity import MAX_ENUM_WIRE_BYTES
from engram.constants_relation import (
    CANONICAL_ENTITY_MATCH_FIELDS,
    CANONICAL_PREDICATE_MATCH_FIELDS,
    MAX_RELATION_CANDIDATES,
    MAX_RELATION_LABEL_BYTES,
    MAX_RELATION_PLAN_ROWS,
    ExpectedObjectType,
    PredicateCardinality,
)
from engram.constants_resolution import MAX_GRAPH_READ_ROWS
from engram.errors import InvalidRequestError, failure_origin
from engram.graph_keepalive import keep_graph_sockets_alive
from engram.schema_admin import verify_schema
from engram.schema_catalog import packaged_schema
from engram.validation import parse_utc_timestamp, require_bool, require_identifier, require_text, utc_datetime

logger = logging_getLogger(__name__)


FIXED_READ_PROCEDURE_QUERIES = (
    VECTOR_PROPOSITION_PROJECTION_QUERY,
    VECTOR_SEARCH_PROPOSITIONS_QUERY,
    VECTOR_INDEX_REACH_QUERY,
    VECTOR_INDEX_NEGATIVE_DISTANCE_QUERY,
)
PROPOSITION_PROJECTIONS_BY_IDS_QUERY = (
    "MATCH (c:Proposition)-[:HAS_ARGUMENT]->(subject_binding:SemanticBinding)-[:BINDS_ENTITY]->(subject:Entity) "
    "MATCH (c)-[:USES_PREDICATE]->(predicate:Predicate) "
    "MATCH (c)-[:HAS_ARGUMENT]->(object_binding:SemanticBinding)-[:BINDS_ENTITY]->(object:Entity) "
    "MATCH (c)-[support:SUPPORTED_BY]->(assertion:Assertion) "
    "WHERE subject_binding.role = 'subject' AND object_binding.role = 'object' "
    "AND c.id IN $proposition_ids "
    "AND ((c.lifecycle_disposition = 'active' AND c.retired_at IS NULL) OR c.retired_at IS NOT NULL) "
    "AND assertion.lifecycle_disposition = 'active' "
    "AND assertion.retired_at IS NULL AND support.retired_at IS NULL "
    + PROPOSITION_PROJECTION_ASSERTION_SELECTION
    + PROPOSITION_PROJECTION_RETURN
    + "0.0 AS structured_match, false AS structured_match_available, "
    "0.0 AS semantic_similarity, false AS semantic_similarity_available "
    "ORDER BY c.id LIMIT $limit"
)
CANONICAL_PREDICATE_MATCH_BATCH_QUERY = (
    "MATCH (predicate:Predicate) "
    "WITH predicate, coalesce(predicate.synonyms, []) AS synonyms, "
    "coalesce(predicate.primary_label, predicate.label, predicate.canonical_id) AS primary_label, "
    "coalesce(predicate.object_type, 'UNKNOWN') AS object_type "
    "WITH predicate.canonical_id AS canonical_id, primary_label, synonyms, object_type, "
    "toLower(predicate.canonical_id) AS folded_id, toLower(primary_label) AS folded_label, "
    "[synonym IN synonyms | toLower(synonym)] AS folded_synonyms "
    "UNWIND $surfaces AS surface "
    "WITH surface, toLower(surface) AS folded_surface, canonical_id, primary_label, synonyms, object_type, "
    "folded_id, folded_label, folded_synonyms "
    "WHERE folded_id = folded_surface OR folded_label = folded_surface OR folded_surface IN folded_synonyms "
    "WITH surface, "
    "CASE WHEN folded_id = folded_surface OR folded_label = folded_surface THEN 0 ELSE 1 END AS match_rank, "
    "canonical_id, primary_label, synonyms, object_type "
    "ORDER BY surface, match_rank, canonical_id "
    "WITH surface, collect({ "
    "canonical_id: canonical_id, primary_label: primary_label, synonyms: synonyms, object_type: object_type "
    "})[..$per_input_limit] AS matches "
    "UNWIND matches AS match "
    "RETURN surface, match.canonical_id AS canonical_id, match.primary_label AS primary_label, "
    "match.synonyms AS synonyms, match.object_type AS object_type "
    "LIMIT $limit"
)
RELATION_ONE_HOP_BATCH_QUERY = (
    "MATCH (c:Proposition)-[:HAS_ARGUMENT]->(subject_binding:SemanticBinding)-[:BINDS_ENTITY]->(subject:Entity) "
    "MATCH (c)-[:USES_PREDICATE]->(predicate:Predicate) "
    "MATCH (c)-[:HAS_ARGUMENT]->(object_binding:SemanticBinding)-[:BINDS_ENTITY]->(object:Entity) "
    "MATCH (c)-[support:SUPPORTED_BY]->(assertion:Assertion) "
    "WHERE subject_binding.role = 'subject' AND object_binding.role = 'object' "
    "AND subject.canonical_id IN $subject_entity_ids AND predicate.canonical_id = $predicate_id "
    "AND ((c.lifecycle_disposition = 'active' AND c.retired_at IS NULL) "
    "OR ($include_historical = true AND c.retired_at IS NOT NULL)) "
    "AND assertion.lifecycle_disposition = 'active' AND assertion.retired_at IS NULL "
    "AND support.retired_at IS NULL "
    + PROPOSITION_PROJECTION_ASSERTION_SELECTION
    + "WITH DISTINCT c, subject, predicate, object, assertion "
    "ORDER BY subject.canonical_id, c.id "
    "WITH subject, collect({c: c, predicate: predicate, object: object, assertion: assertion})[..$per_input_limit] AS entries "
    "UNWIND entries AS entry "
    "WITH entry.c AS c, subject, entry.predicate AS predicate, entry.object AS object, entry.assertion AS assertion "
    + PROPOSITION_PROJECTION_RETURN
    + "1.0 AS structured_match, true AS structured_match_available, "
    "0.0 AS semantic_similarity, false AS semantic_similarity_available, "
    "object.primary_label AS object_label, coalesce(object.entity_type, 'UNKNOWN') AS object_type, "
    "coalesce(predicate.cardinality, 'UNKNOWN') AS predicate_cardinality "
    "ORDER BY subject.canonical_id, c.id LIMIT $limit"
)
REVALIDATED_RELATION_ONE_HOP_QUERY = (
    "MATCH (c:Proposition)-[:HAS_ARGUMENT]->(subject_binding:SemanticBinding)-[:BINDS_ENTITY]->(subject:Entity) "
    "MATCH (c)-[:USES_PREDICATE]->(predicate:Predicate) "
    "MATCH (c)-[:HAS_ARGUMENT]->(object_binding:SemanticBinding)-[:BINDS_ENTITY]->(object:Entity) "
    "MATCH (c)-[support:SUPPORTED_BY]->(assertion:Assertion) "
    "WHERE subject_binding.role = 'subject' AND object_binding.role = 'object' "
    "AND subject.canonical_id = $subject_entity_id AND predicate.canonical_id = $predicate_id "
    "AND ((c.lifecycle_disposition = 'active' AND c.retired_at IS NULL) "
    "OR ($include_historical = true AND c.retired_at IS NOT NULL)) "
    "AND assertion.lifecycle_disposition = 'active' AND assertion.retired_at IS NULL "
    "AND support.retired_at IS NULL "
    + PROPOSITION_PROJECTION_ASSERTION_SELECTION
    + PROPOSITION_PROJECTION_RETURN
    + "1.0 AS structured_match, true AS structured_match_available, "
    "0.0 AS semantic_similarity, false AS semantic_similarity_available, "
    "object.primary_label AS object_label, coalesce(object.entity_type, 'UNKNOWN') AS object_type, "
    "coalesce(predicate.cardinality, 'UNKNOWN') AS predicate_cardinality, "
    "subject.primary_label AS subject_label, "
    "coalesce(predicate.primary_label, predicate.label, predicate.canonical_id) AS predicate_label "
    "ORDER BY c.id LIMIT $limit"
)
REVALIDATED_RELATION_ONE_HOP_FIELDS = RELATION_ONE_HOP_RESULT_FIELDS | {"subject_label", "predicate_label"}


def is_connection_error(err: BaseException) -> bool:
    """Distinguish a lost connection from a failed query.

    True means the connection cannot be trusted and is replaced after the
    turn; this includes a socket the keepalive watchdog failed. Query-level
    errors (syntax, missing procedure, constraint) arrive over a healthy
    connection and return False.
    """
    result = isinstance(err, (ServiceUnavailable, SessionExpired, OSError))
    return result


def native_value(value: object) -> object:
    """Return driver temporal values as Python ``datetime``, ``date``, and ``time``.

    Projection decoding expects Python types; the driver returns its own
    nanosecond-precision classes.
    """
    if isinstance(value, list):
        result = [native_value(item) for item in value]
        return result
    if isinstance(value, dict):
        result = {key: native_value(item) for key, item in value.items()}
        return result
    if isinstance(value, (neo4j_DateTime, neo4j_Date, neo4j_Time)):
        result = value.to_native()
        return result
    return value


async def read_rows(driver, statement: str, parameters: dict, max_rows: int) -> list[dict]:
    """Run one auto-commit statement and return its rows as column -> value dicts.

    Records are consumed one at a time. A read that reaches ``max_rows`` keeps the
    rows already read and logs the truncation; its remaining rows are never fetched,
    decoded or rendered.
    """
    rows = []
    async with driver.session() as session:
        result = await session.run(statement, parameters)
        columns = list(result.keys())
        async for record in result:
            if len(rows) >= max_rows:
                logger.info("code=graph_read_truncated Graph read kept the first %d rows; the rest were not read", max_rows)
                break
            rows.append(dict(zip(columns, (native_value(value) for value in record.values()), strict=False)))
    return rows


def projection_int(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise InvalidRequestError(f"{name} must be an integer from {minimum} through {maximum}")
    return value


def projection_score(value: object, available: bool, name: str) -> float:
    if not available and value is None:
        result = 0.0
        return result
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidRequestError(f"{name} must be numeric")
    score = float(value)
    if not math_isfinite(score) or not 0.0 <= score <= 1.0:
        raise InvalidRequestError(f"{name} must be finite and from 0 through 1")
    if not available and score != 0.0:
        raise InvalidRequestError(f"{name} must be zero when unavailable")
    return score


def projection_timestamp(value: object, available: bool, name: str) -> str:
    if not available:
        if value is None or value == "":
            result = ""
            return result
        raise InvalidRequestError(f"{name} must be empty when unavailable")
    if isinstance(value, datetime):
        if not value.tzinfo or value.utcoffset() != timedelta(0):
            raise InvalidRequestError(f"{name} must be timezone-aware UTC")
        text = value.isoformat().replace("+00:00", "Z")
    else:
        text = require_text(value, name, MAX_PROPOSITION_PROJECTION_TIMESTAMP_BYTES, allow_empty=False)
    parse_utc_timestamp(text, name)
    return text


def assertion_basis_parameters(window: object) -> dict:
    """Validate a request's Assertion basis window as fixed projection query parameters."""
    if not isinstance(window, dict) or set(window) != ASSERTION_BASIS_WINDOW_FIELDS:
        raise InvalidRequestError("Assertion basis window has an invalid shape")
    flags = {name: window.get(name, False) for name in ("basis_start_available", "basis_end_available", "basis_end_inclusive")}
    if not all(isinstance(value, bool) for value in flags.values()):
        raise InvalidRequestError("Assertion basis window flags must be booleans")
    basis_start = projection_timestamp(
        window.get("basis_start", ""), flags.get("basis_start_available", False), "Assertion basis start"
    )
    basis_end = projection_timestamp(window.get("basis_end", ""), flags.get("basis_end_available", False), "Assertion basis end")
    result = {**flags, "basis_start": basis_start, "basis_end": basis_end}
    return result


def optional_projection_text(value: object, available: bool, name: str, maximum_bytes: int) -> str:
    if not available:
        if value is None or value == "":
            result = ""
            return result
        raise InvalidRequestError(f"{name} must be empty when unavailable")
    result = require_text(value, name, maximum_bytes, allow_empty=False)
    return result


def projection_text_collection(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise InvalidRequestError(f"{name} must be a sequence of strings")
    normalized = tuple(require_text(item, f"{name} value", MAX_RELATION_LABEL_BYTES, allow_empty=False) for item in value)
    if normalized != tuple(dict.fromkeys(normalized)):
        raise InvalidRequestError(f"{name} must contain unique values")
    return normalized


def projection_object_type(value: object, name: str) -> ExpectedObjectType:
    raw = require_text(value, name, MAX_ENUM_WIRE_BYTES, allow_empty=False).upper()
    try:
        result = ExpectedObjectType(raw)
    except ValueError as err:
        raise InvalidRequestError(f"{name} is unsupported") from err
    return result


def projection_entity_object_type(value: object, name: str) -> ExpectedObjectType:
    """Map the graph's open entity taxonomy onto Engram's coarse answer types."""
    raw = require_text(value, name, MAX_ENUM_WIRE_BYTES, allow_empty=False).upper()
    try:
        result = ExpectedObjectType(raw)
    except ValueError:
        result = ExpectedObjectType.ENTITY
    return result


def projection_cardinality(value: object, name: str) -> PredicateCardinality:
    raw = require_text(value, name, MAX_ENUM_WIRE_BYTES, allow_empty=False).upper()
    try:
        result = PredicateCardinality(raw)
    except ValueError as err:
        raise InvalidRequestError(f"{name} is unsupported") from err
    return result


def canonical_entity_match_from_graph_row(value: object) -> dict:
    """Decode one exact canonical entity match row without arbitrary graph properties."""
    if not isinstance(value, Mapping) or set(value) != CANONICAL_ENTITY_MATCH_FIELDS:
        raise InvalidRequestError("canonical entity match row has invalid fields")
    # The exact field set is checked above, so every typed default below is unreachable.
    result: dict = {
        "canonical_id": require_identifier(
            value.get("canonical_id", ""), "canonical entity ID", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        ),
        "primary_label": require_text(
            value.get("primary_label", ""), "canonical entity primary label", MAX_RELATION_LABEL_BYTES, allow_empty=False
        ),
        "aliases": projection_text_collection(value.get("aliases", []), "canonical entity aliases"),
        "entity_type": projection_entity_object_type(value.get("entity_type", ""), "canonical entity type"),
    }
    return result


def canonical_predicate_match_from_graph_row(value: object) -> dict:
    """Decode one exact canonical Predicate match row."""
    if not isinstance(value, Mapping) or set(value) != CANONICAL_PREDICATE_MATCH_FIELDS:
        raise InvalidRequestError("canonical Predicate match row has invalid fields")
    # The exact field set is checked above, so every typed default below is unreachable.
    result: dict = {
        "canonical_id": require_identifier(
            value.get("canonical_id", ""), "canonical Predicate ID", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        ),
        "primary_label": require_text(
            value.get("primary_label", ""), "canonical Predicate primary label", MAX_RELATION_LABEL_BYTES, allow_empty=False
        ),
        "synonyms": projection_text_collection(value.get("synonyms", []), "canonical Predicate synonyms"),
        "object_type": projection_object_type(value.get("object_type", ""), "canonical Predicate object type"),
    }
    return result


def proposition_projection(
    *,
    proposition_id: object,
    subject_entity_id: object,
    predicate_id: object,
    object_entity_id: object,
    polarity: object,
    modality_family: object,
    modality_operator: object,
    argument_count: object,
    qualification_count: object,
    context_count: object,
    applicability_count: object,
    invalidated_at: object,
    invalidated_at_available: object,
    system_from: object,
    system_from_available: object,
    system_to: object,
    system_to_available: object,
    valid_from: object,
    valid_from_available: object,
    valid_to: object,
    valid_to_available: object,
    predicate_canonical: object,
    trust_category: object,
    trust_category_available: object,
    supplied_trust: object,
    supplied_trust_available: object,
    structured_match: object,
    structured_match_available: object,
    semantic_similarity: object,
    semantic_similarity_available: object,
    projection_id: object,
    vector_index_id: object,
    vector_index_id_available: object,
) -> dict:
    """Build one validated strict Proposition projection dictionary."""
    normalized_proposition_id = require_identifier(
        proposition_id, "Proposition projection proposition_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
    )
    normalized_subject_id = require_identifier(
        subject_entity_id, "Proposition projection subject_entity_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
    )
    normalized_predicate_id = require_identifier(
        predicate_id, "Proposition projection predicate_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
    )
    normalized_object_id = require_identifier(
        object_entity_id, "Proposition projection object_entity_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
    )
    normalized_polarity = require_text(polarity, "Proposition projection polarity", MAX_ENUM_WIRE_BYTES, allow_empty=False)
    if normalized_polarity not in PROPOSITION_POLARITIES:
        raise InvalidRequestError("Proposition projection polarity is unsupported")
    normalized_modality_family = require_text(
        modality_family, "Proposition projection modality family", MAX_ENUM_WIRE_BYTES, allow_empty=False
    )
    normalized_modality_operator = require_text(
        modality_operator, "Proposition projection modality operator", MAX_ENUM_WIRE_BYTES, allow_empty=False
    )
    if normalized_modality_operator not in PROPOSITION_MODALITY_OPERATORS.get(normalized_modality_family, set()):
        raise InvalidRequestError("Proposition projection modality is unsupported")
    structure_limit = MAX_PROPOSITION_PROJECTION_STRUCTURE_COUNT
    normalized_argument_count = projection_int(argument_count, "Proposition projection argument_count", 0, structure_limit)
    normalized_qualification_count = projection_int(
        qualification_count, "Proposition projection qualification_count", 0, structure_limit
    )
    normalized_context_count = projection_int(context_count, "Proposition projection context_count", 0, structure_limit)
    normalized_applicability_count = projection_int(
        applicability_count, "Proposition projection applicability_count", 0, structure_limit
    )
    normalized_invalidated_available = require_bool(invalidated_at_available, "Proposition projection invalidated_at_available")
    normalized_system_from_available = require_bool(system_from_available, "Proposition projection system_from_available")
    normalized_system_to_available = require_bool(system_to_available, "Proposition projection system_to_available")
    normalized_valid_from_available = require_bool(valid_from_available, "Proposition projection valid_from_available")
    normalized_valid_to_available = require_bool(valid_to_available, "Proposition projection valid_to_available")
    normalized_invalidated_at = projection_timestamp(
        invalidated_at, normalized_invalidated_available, "Proposition projection invalidated_at"
    )
    normalized_system_from = projection_timestamp(
        system_from, normalized_system_from_available, "Proposition projection system_from"
    )
    normalized_system_to = projection_timestamp(system_to, normalized_system_to_available, "Proposition projection system_to")
    normalized_valid_from = projection_timestamp(valid_from, normalized_valid_from_available, "Proposition projection valid_from")
    normalized_valid_to = projection_timestamp(valid_to, normalized_valid_to_available, "Proposition projection valid_to")
    if (
        normalized_system_from_available
        and normalized_system_to_available
        and utc_datetime(normalized_system_from) >= utc_datetime(normalized_system_to)
    ):
        raise InvalidRequestError("Proposition projection system_from must be earlier than system_to")
    if (
        normalized_valid_from_available
        and normalized_valid_to_available
        and utc_datetime(normalized_valid_from) >= utc_datetime(normalized_valid_to)
    ):
        raise InvalidRequestError("Proposition projection valid_from must be earlier than valid_to")
    normalized_predicate_canonical = require_bool(predicate_canonical, "Proposition projection predicate_canonical")
    normalized_trust_category_available = require_bool(trust_category_available, "Proposition projection trust_category_available")
    normalized_trust_category = optional_projection_text(
        trust_category,
        normalized_trust_category_available,
        "Proposition projection trust_category",
        MAX_PROPOSITION_TRUST_CATEGORY_BYTES,
    )
    normalized_trust_available = require_bool(supplied_trust_available, "Proposition projection supplied_trust_available")
    normalized_trust = projection_score(supplied_trust, normalized_trust_available, "Proposition projection supplied_trust")
    normalized_structured_available = require_bool(structured_match_available, "Proposition projection structured_match_available")
    normalized_structured = projection_score(
        structured_match, normalized_structured_available, "Proposition projection structured_match"
    )
    normalized_semantic_available = require_bool(
        semantic_similarity_available, "Proposition projection semantic_similarity_available"
    )
    normalized_semantic = projection_score(
        semantic_similarity, normalized_semantic_available, "Proposition projection semantic_similarity"
    )
    if not isinstance(projection_id, PropositionProjectionQuery):
        raise InvalidRequestError("Proposition projection projection_id must be a PropositionProjectionQuery")
    normalized_vector_available = require_bool(vector_index_id_available, "Proposition projection vector_index_id_available")
    normalized_vector_id = require_text(
        vector_index_id,
        "Proposition projection vector_index_id",
        MAX_VECTOR_INDEX_NAME_BYTES,
        allow_empty=not normalized_vector_available,
    )
    if normalized_vector_available and not VECTOR_INDEX_NAME.fullmatch(normalized_vector_id):
        raise InvalidRequestError("Proposition projection vector_index_id is invalid")
    if not normalized_vector_available and normalized_vector_id:
        raise InvalidRequestError("Proposition projection vector_index_id must be empty when unavailable")
    if projection_id == PropositionProjectionQuery.VECTOR:
        if normalized_structured_available or not normalized_semantic_available or not normalized_vector_available:
            raise InvalidRequestError("vector Proposition projection measurements or index provenance are inconsistent")
    elif projection_id == PropositionProjectionQuery.BY_ID:
        if normalized_structured_available or normalized_semantic_available or normalized_vector_available:
            raise InvalidRequestError("by-ID Proposition projection measurements or index provenance are inconsistent")
    elif not normalized_structured_available or normalized_semantic_available or normalized_vector_available:
        raise InvalidRequestError("structured Proposition projection measurements or index provenance are inconsistent")
    result: dict = {
        "proposition_id": normalized_proposition_id,
        "subject_entity_id": normalized_subject_id,
        "predicate_id": normalized_predicate_id,
        "object_entity_id": normalized_object_id,
        "polarity": normalized_polarity,
        "modality_family": normalized_modality_family,
        "modality_operator": normalized_modality_operator,
        "argument_count": normalized_argument_count,
        "qualification_count": normalized_qualification_count,
        "context_count": normalized_context_count,
        "applicability_count": normalized_applicability_count,
        "invalidated_at": normalized_invalidated_at,
        "invalidated_at_available": normalized_invalidated_available,
        "system_from": normalized_system_from,
        "system_from_available": normalized_system_from_available,
        "system_to": normalized_system_to,
        "system_to_available": normalized_system_to_available,
        "valid_from": normalized_valid_from,
        "valid_from_available": normalized_valid_from_available,
        "valid_to": normalized_valid_to,
        "valid_to_available": normalized_valid_to_available,
        "predicate_canonical": normalized_predicate_canonical,
        "trust_category": normalized_trust_category,
        "trust_category_available": normalized_trust_category_available,
        "supplied_trust": normalized_trust,
        "supplied_trust_available": normalized_trust_available,
        "structured_match": normalized_structured,
        "structured_match_available": normalized_structured_available,
        "semantic_similarity": normalized_semantic,
        "semantic_similarity_available": normalized_semantic_available,
        "projection_id": projection_id,
        "vector_index_id": normalized_vector_id,
        "vector_index_id_available": normalized_vector_available,
    }
    return result


def validate_proposition_projection(value: object) -> dict:
    """Revalidate and copy one in-memory Proposition projection.

    Validation is a few microseconds per projection, so repeated revalidation on the
    evidence path needs no cache.
    """
    if not isinstance(value, Mapping):
        raise InvalidRequestError("Proposition projection must be an object")
    observed = set(value)
    if observed != PROPOSITION_PROJECTION_RECORD_FIELDS:
        raise InvalidRequestError(
            "Proposition projection has invalid fields: "
            f"missing={sorted(PROPOSITION_PROJECTION_RECORD_FIELDS - observed)}, "
            f"extra={sorted(observed - PROPOSITION_PROJECTION_RECORD_FIELDS, key=repr)}"
        )
    result = proposition_projection(**value)
    return result


def proposition_projection_from_graph_row(
    value: object, projection_id: PropositionProjectionQuery, vector_index_id: str = ""
) -> dict:
    """Decode one exact external graph row into a concrete projection."""
    if not isinstance(value, Mapping):
        raise InvalidRequestError("Proposition projection row must be an object")
    observed = set(value)
    if observed != PROPOSITION_PROJECTION_FIELDS:
        raise InvalidRequestError(
            "Proposition projection row has invalid fields: "
            f"missing={sorted(PROPOSITION_PROJECTION_FIELDS - observed)}, "
            f"extra={sorted(observed - PROPOSITION_PROJECTION_FIELDS, key=repr)}"
        )
    if not isinstance(projection_id, PropositionProjectionQuery):
        raise InvalidRequestError("Proposition projection query identifier is unsupported")
    # The exact field set is checked above, so every typed default below is unreachable. A driver null
    # in a present field is still returned as None and refused or normalized by the field validators.
    invalidated_available = require_bool(value.get("invalidated_at_available", False), "invalidated_at_available")
    system_from_available = require_bool(value.get("system_from_available", False), "system_from_available")
    system_to_available = require_bool(value.get("system_to_available", False), "system_to_available")
    valid_from_available = require_bool(value.get("valid_from_available", False), "valid_from_available")
    valid_to_available = require_bool(value.get("valid_to_available", False), "valid_to_available")
    trust_category_available = require_bool(value.get("trust_category_available", False), "trust_category_available")
    trust_available = require_bool(value.get("supplied_trust_available", False), "supplied_trust_available")
    structured_available = require_bool(value.get("structured_match_available", False), "structured_match_available")
    semantic_available = require_bool(value.get("semantic_similarity_available", False), "semantic_similarity_available")
    result = proposition_projection(
        proposition_id=value.get("proposition_id", ""),
        subject_entity_id=value.get("subject_entity_id", ""),
        predicate_id=value.get("predicate_id", ""),
        object_entity_id=value.get("object_entity_id", ""),
        polarity=value.get("polarity", ""),
        modality_family=value.get("modality_family", ""),
        modality_operator=value.get("modality_operator", ""),
        argument_count=value.get("argument_count", 0),
        qualification_count=value.get("qualification_count", 0),
        context_count=value.get("context_count", 0),
        applicability_count=value.get("applicability_count", 0),
        invalidated_at=value.get("invalidated_at", ""),
        invalidated_at_available=invalidated_available,
        system_from=value.get("system_from", ""),
        system_from_available=system_from_available,
        system_to=value.get("system_to", ""),
        system_to_available=system_to_available,
        valid_from=value.get("valid_from", ""),
        valid_from_available=valid_from_available,
        valid_to=value.get("valid_to", ""),
        valid_to_available=valid_to_available,
        predicate_canonical=value.get("predicate_canonical", False),
        trust_category=value.get("trust_category", ""),
        trust_category_available=trust_category_available,
        supplied_trust=value.get("supplied_trust", 0.0),
        supplied_trust_available=trust_available,
        structured_match=value.get("structured_match", 0.0),
        structured_match_available=structured_available,
        semantic_similarity=value.get("semantic_similarity", 0.0),
        semantic_similarity_available=semantic_available,
        projection_id=projection_id,
        vector_index_id=vector_index_id,
        vector_index_id_available=bool(vector_index_id),
    )
    return result


def proposition_projection_to_dict(value: object) -> dict[str, object]:
    """Serialize one projection to a concrete dictionary."""
    projection = validate_proposition_projection(value)
    result: dict[str, object] = dict(projection)
    # PropositionProjectionQuery is a StrEnum, so its string form is its value.
    result["projection_id"] = str(projection.get("projection_id", ""))
    return result


def decode_projection_rows(rows: object, projection_id: PropositionProjectionQuery, vector_index_id: str, limit: int) -> list[dict]:
    if not isinstance(rows, list):
        raise InvalidRequestError("Proposition projection query must return a list")
    if len(rows) > limit or len(rows) > MAX_PROPOSITION_PROJECTION_ROWS:
        raise InvalidRequestError("Proposition projection query returned more rows than requested")
    decoded: dict[str, dict] = {}
    for row in rows:
        projection = proposition_projection_from_graph_row(row, projection_id, vector_index_id)
        proposition_id = projection.get("proposition_id", "")
        if proposition_id in decoded and decoded.get(proposition_id, {}) != projection:
            raise InvalidRequestError(f"conflicting Proposition projections for Proposition ID: {proposition_id}")
        decoded[proposition_id] = projection
    if projection_id == PropositionProjectionQuery.VECTOR:
        result = sorted(
            decoded.values(),
            key=lambda item: (-item.get("semantic_similarity", 0.0), item.get("proposition_id", "")),
        )
    else:
        result = [decoded.get(proposition_id, {}) for proposition_id in sorted(decoded)]
    return result


def relation_proposition_projection_from_graph_row(value: object) -> dict:
    """Decode a one-hop row while reusing the Section 7 Proposition projection codec."""
    if not isinstance(value, Mapping) or set(value) != RELATION_ONE_HOP_RESULT_FIELDS:
        raise InvalidRequestError("relation one-hop row has invalid fields")
    # The exact field set is checked above, so every typed default below is unreachable.
    projection_row = {field: item for field, item in value.items() if field in PROPOSITION_PROJECTION_FIELDS}
    result: dict = {
        "projection": proposition_projection_from_graph_row(projection_row, PropositionProjectionQuery.RELATION_ONE_HOP),
        "object_label": require_text(
            value.get("object_label", ""), "relation object label", MAX_RELATION_LABEL_BYTES, allow_empty=False
        ),
        "object_type": projection_entity_object_type(value.get("object_type", ""), "relation object type"),
        "predicate_cardinality": projection_cardinality(value.get("predicate_cardinality", ""), "relation Predicate cardinality"),
    }
    return result


def validate_relation_proposition_projection(value: object) -> dict:
    """Validate and copy one in-memory relation result."""
    if not isinstance(value, Mapping) or set(value) != {"projection", "object_label", "object_type", "predicate_cardinality"}:
        raise InvalidRequestError("RelationPropositionProjection has invalid fields")
    # The exact field set is checked above; the type checks below refuse every typed default.
    object_type = value.get("object_type", "")
    if not isinstance(object_type, ExpectedObjectType):
        raise InvalidRequestError("relation result object_type must be an ExpectedObjectType")
    cardinality = value.get("predicate_cardinality", "")
    if not isinstance(cardinality, PredicateCardinality):
        raise InvalidRequestError("relation result predicate_cardinality must be a PredicateCardinality")
    result: dict = {
        "projection": validate_proposition_projection(value.get("projection", {})),
        "object_label": require_text(
            value.get("object_label", ""), "relation object label", MAX_RELATION_LABEL_BYTES, allow_empty=False
        ),
        "object_type": object_type,
        "predicate_cardinality": cardinality,
    }
    if result.get("projection", {}).get("projection_id", "") != PropositionProjectionQuery.RELATION_ONE_HOP:
        raise InvalidRequestError("relation result requires a relation one-hop projection")
    return result


def decode_relation_projection_rows(rows: object, limit: int) -> list[dict]:
    if not isinstance(rows, list) or len(rows) > limit:
        raise InvalidRequestError("relation one-hop query returned an invalid collection")
    decoded: dict[str, dict] = {}
    for row in rows:
        item = relation_proposition_projection_from_graph_row(row)
        proposition_id = item.get("projection", {}).get("proposition_id", "")
        if proposition_id in decoded and decoded.get(proposition_id, {}) != item:
            raise InvalidRequestError(f"conflicting relation projections for Proposition ID: {proposition_id}")
        decoded[proposition_id] = item
    result = [decoded.get(proposition_id, {}) for proposition_id in sorted(decoded)]
    return result


def nearest_passing_rows(
    connection,
    statement: str,
    parameters: dict,
    limit: int,
    *,
    max_window: int = MAX_GRAPH_VECTOR_LIMIT,
) -> list:
    """Read up to ``limit`` rows of a fixed vector statement whose filters follow the index's nearest window.

    The index answers with the window's nearest Propositions of every shape and the statement's filters drop those
    that do not pass, so the window starts at ``limit`` and doubles up to the bounded recall ceiling until ``limit``
    rows pass or fewer of the window's index rows than the window reach the similarity floor, when the index holds no
    further candidate.
    """
    reach_parameters = {
        "index_name": parameters.get("index_name", ""),
        "query_embedding": parameters.get("query_embedding", []),
        "min_similarity": parameters.get("min_similarity", 0.0),
    }
    ceiling = max(limit, min(max_window, MAX_GRAPH_READ_ROWS))
    max_steps = ceiling.bit_length() + 2
    window = limit
    reads = 0
    previous_reached = -1
    rows: list = []
    for _ in range(max_steps):
        rows = connection.execute(statement, {**parameters, "window": window, "limit": limit})
        reads += 1
        if len(rows) >= limit or window >= ceiling:
            break
        reach = connection.execute(VECTOR_INDEX_REACH_QUERY, {**reach_parameters, "window": window})
        if not isinstance(reach, list) or len(reach) != 1 or not isinstance(reach[0], Mapping) or "reached" not in reach[0]:
            raise RuntimeError("vector index reach query returned a malformed result")
        reached = reach[0].get("reached")
        if isinstance(reached, bool) or not isinstance(reached, int) or reached < 0:
            raise RuntimeError("vector index reach query returned an invalid count")
        if reached < window or reached <= previous_reached:
            break
        previous_reached = reached
        window = min(window * 2, ceiling)
    if reads > 1:
        logger.info(
            "code=graph_vector_window_widened Vector read widened its index window to %d rows "
            "over %d reads and returned %d of %d rows asked",
            window,
            reads,
            len(rows),
            limit,
        )
    result = rows
    return result


def is_write_cypher(cypher: str) -> bool:
    """Return True if the Cypher can mutate the graph.

    Detects the write clauses (CREATE / MERGE / DELETE / SET / REMOVE / ...)
    plus procedure invocation (CALL) and data import (LOAD) as whole words,
    case-insensitively. Conservative: an ambiguous query is treated as a
    write, so the recall-only path refuses it rather than risk a silent
    mutation -- this also refuses read-only procedures, which is the accepted
    cost of a blocklist that cannot inspect procedure bodies.
    """
    result = bool(WRITE_CLAUSE.search(cypher or ""))
    return result


def coerce_params(parameters):
    """Coerce values that the driver cannot send as Cypher parameters.

    The Bolt protocol has no UUID type. This is the single chokepoint where
    every query hits the driver, so coerce here defensively. Recurses into
    dicts, lists, and tuples so UUIDs nested inside batch payloads are coerced
    too.
    """
    if isinstance(parameters, UUID):
        result = str(parameters)
        return result
    if isinstance(parameters, dict):
        result = {key: coerce_params(value) for key, value in parameters.items()}
        return result
    if isinstance(parameters, list):
        result = [coerce_params(item) for item in parameters]
        return result
    if isinstance(parameters, tuple):
        result = tuple(coerce_params(item) for item in parameters)
        return result
    return parameters


def graph_is_empty(records: list) -> bool:
    """Check if a result row list has no records."""
    is_empty = not records
    return is_empty


def graph_single(records: list) -> dict:
    """Get the single (first) record from a result row list, or an empty dict."""
    record = records[0] if records else {}
    return record


class DriverSchemaConnection:
    """Read-only adapter that checks a replacement driver's catalog before publishing it."""

    def __init__(self, owner, loop, driver) -> None:
        self.owner = owner
        self.loop = loop
        self.driver = driver

    def execute(self, query: str, parameters=()) -> list:
        if is_write_cypher(query) and query not in FIXED_READ_PROCEDURE_QUERIES:
            raise ValueError("ENGRAM graph access is read-only")
        query_parameters = dict(parameters) if isinstance(parameters, Mapping) else {}
        try:
            result = self.owner.run_on(self.loop, self.driver, query, query_parameters)
            return result
        except (Neo4jError, DriverError, OSError) as err:
            raise RuntimeError(f"Query failed ({type(err).__name__})") from err


def bolt_driver_target(host: str, port: int, use_tls: bool = False, ca_certificate: str = "") -> tuple[str, dict]:
    """Build the direct Bolt URI and verified TLS options for one graph endpoint."""
    if type(use_tls) is not bool:
        raise ValueError("graph use_tls must be a boolean")
    if not isinstance(ca_certificate, str):
        raise ValueError("graph ca_certificate must be a string")
    formatted_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    pem = ca_certificate.strip()
    if not use_tls:
        if pem:
            raise ValueError("graph ca_certificate requires graph use_tls")
        plain = (f"bolt://{formatted_host}:{port}", {})
        return plain
    if pem:
        try:
            tls_context = create_default_context(cadata=pem)
        except (SSLError, ValueError) as err:
            raise ValueError("graph ca_certificate is not valid PEM") from err
        custom_tls = (f"bolt://{formatted_host}:{port}", {"ssl_context": tls_context})
        return custom_tls
    system_tls = (f"bolt+s://{formatted_host}:{port}", {})
    return system_tls


class MemGraphConnection:
    """Manages a connection to a Bolt graph database through the neo4j async driver.

    The driver runs on a private event-loop thread. A statement and the wait
    for a pooled connection have no deadline: every socket the driver opens
    gets the TCP keepalive watchdog (graph_keepalive.py), so only a dead
    database host or a broken network path fails a wait, and the driver's
    connect window bounds only a TCP connect that gets no answer at all.
    After a lost connection, reads fail immediately (``available`` is False)
    until ``reconnect_after_turn`` opens a new driver. The service calls it
    once the current turn is complete.
    """

    def __init__(
        self,
        host: str = DEFAULT_GRAPH_HOST,
        port: int = DEFAULT_GRAPH_PORT,
        username: str = "",
        password: str = "",
        *,
        use_tls: bool = False,
        ca_certificate: str = "",
    ):
        bolt_driver_target(host, port, use_tls, ca_certificate)
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.use_tls = use_tls
        self.ca_certificate = ca_certificate
        # Sockets the driver's pool has opened, how many had keepalive set, and how many were connected at the last scan.
        self.opened = 0
        self.kept_alive = 0
        self.active_sockets = 0
        self.schema_checked = False
        self.schema_report = {}
        self.driver = ()
        self.available = False
        self.reconnect_needed = False
        self.reconnect_failures = 0
        self.reconnect_future = ()
        self.on_reconnect: object = ()
        self.loop = ()
        self.loop_thread = ()
        # Guards the fields above. It is never held while waiting on the loop.
        self.internal_lock = threading_RLock()
        # Serializes connect() so concurrent callers cannot open two drivers.
        self.connect_lock = threading_Lock()

    def driver_uri(self) -> str:
        """Return the direct (non-routing) Bolt URI for the configured host."""
        uri, unused_options = bolt_driver_target(self.host, self.port, self.use_tls, self.ca_certificate)
        return uri

    def socket_opening(self, address) -> list:
        """The pool's resolver: count each socket the pool opens, so its keepalive watchdog is set."""
        with self.internal_lock:
            self.opened += 1
        return [address]

    def keep_opened_sockets_alive(self) -> None:
        """Set the keepalive watchdog on every socket the pool opened once it finishes connecting."""
        with self.internal_lock:
            opened = self.opened
            pending = opened != self.kept_alive
        if pending:
            configured = keep_graph_sockets_alive(self.host, self.port)
            with self.internal_lock:
                if configured <= 0:
                    self.active_sockets = 0
                elif configured > self.active_sockets:
                    newly_established = configured - self.active_sockets
                    self.kept_alive = min(opened, self.kept_alive + newly_established)
                    self.active_sockets = configured
                elif configured < self.active_sockets:
                    self.active_sockets = configured

    async def open_driver(self):
        """Create a driver, prove it can reach the database and set its socket's keepalive watchdog."""
        uri, tls_options = bolt_driver_target(self.host, self.port, self.use_tls, self.ca_certificate)
        driver = AsyncGraphDatabase.driver(
            uri,
            auth=(self.username, self.password),
            # Taking a pooled connection, opening it included, waits as long as it takes.
            connection_acquisition_timeout=float("inf"),
            resolver=self.socket_opening,
            **tls_options,
        )
        try:
            await driver.verify_connectivity()
            self.keep_opened_sockets_alive()
        except BaseException:
            try:
                await driver.close()
            finally:
                with self.internal_lock:
                    self.active_sockets = 0
                    self.kept_alive = self.opened
            raise
        return driver

    def start_loop(self):
        """Start the private event loop that runs every driver call; the caller holds the lock."""
        if not self.loop:
            loop = asyncio_new_event_loop()
            thread = threading_Thread(target=loop.run_forever, name="engram-graph", daemon=True)
            thread.start()
            self.loop = loop
            self.loop_thread = thread
        return self.loop

    def connect(self):
        """Connect to the database.

        Returns the driver on success, or an empty tuple when the database
        cannot be reached. Sets ``available`` so callers can distinguish
        readiness before a read.
        """
        with self.connect_lock:
            with self.internal_lock:
                if self.driver:
                    result = self.driver
                    return result
                loop = self.start_loop()
            future = asyncio_run_coroutine_threadsafe(self.open_driver(), loop)
            try:
                driver = future.result()
            except Exception as err:
                with self.internal_lock:
                    self.available = False
                    self.reconnect_needed = True
                logger.warning("Graph database unavailable at %s:%d (%s)", self.host, self.port, failure_origin(err))
                result = ()
                return result
            with self.internal_lock:
                self.driver = driver
                self.available = True
                self.reconnect_needed = False
            logger.debug("Connected to graph database at %s:%d", self.host, self.port)
            return driver

    def reconnect_after_turn(self) -> bool:
        """Start replacing a lost connection; return whether an attempt started.

        The service calls this when a turn completes. The attempt runs on the
        driver's loop, so the finished turn is not delayed. Reads keep failing
        immediately until it succeeds, and a failed attempt is retried after
        the next turn.
        """
        with self.internal_lock:
            in_progress = bool(self.reconnect_future) and not self.reconnect_future.done()
            if not self.reconnect_needed or not self.loop or in_progress:
                result = False
                return result
            lost_driver = self.driver
            self.driver = ()
            self.reconnect_future = asyncio_run_coroutine_threadsafe(self.replace_driver(lost_driver), self.loop)
            result = True
            return result

    async def replace_driver(self, lost_driver) -> bool:
        """Close the lost driver and open a new one."""
        if lost_driver:
            try:
                await lost_driver.close()
            except Exception as err:
                logger.warning("Closing the lost graph driver failed (%s)", failure_origin(err))
        with self.internal_lock:
            self.active_sockets = 0
            self.kept_alive = self.opened
        try:
            driver = await self.open_driver()
        except Exception as err:
            with self.internal_lock:
                self.reconnect_failures += 1
                first_failure = self.reconnect_failures == 1
            # Warn once per outage; the retry after every turn would flood the log.
            log = logger.warning if first_failure else logger.debug
            log("Graph database reconnect failed at %s:%d (%s)", self.host, self.port, failure_origin(err))
            result = False
            return result
        published = False
        try:
            check_loop = asyncio_get_running_loop()
            verified_report = self.schema_report
            if self.schema_checked or self.schema_report:
                try:
                    verified_report = await asyncio_to_thread(
                        verify_schema,
                        DriverSchemaConnection(self, check_loop, driver),
                        packaged_schema(),
                    )
                    if not verified_report.get("valid", False):
                        raise RuntimeError(f"graph database schema preflight failed: {verified_report}")
                except Exception as err:
                    with self.internal_lock:
                        self.schema_report = verified_report if isinstance(verified_report, dict) else {}
                        self.reconnect_failures += 1
                        first_failure = self.reconnect_failures == 1
                    log = logger.warning if first_failure else logger.debug
                    log("Graph database reconnect schema check failed at %s:%d (%s)", self.host, self.port, failure_origin(err))
                    result = False
                    return result
            with self.internal_lock:
                disconnected = self.loop is not check_loop
                if not disconnected:
                    self.schema_report = verified_report
                    self.driver = driver
                    self.available = True
                    self.reconnect_needed = False
                    self.reconnect_failures = 0
                    published = True
            if disconnected:
                result = False
                return result
        finally:
            if not published:
                try:
                    await driver.close()
                finally:
                    with self.internal_lock:
                        self.active_sockets = 0
                        self.kept_alive = self.opened
        callback = self.on_reconnect
        if callable(callback):
            try:
                await asyncio_to_thread(callback)
            except Exception as err:
                logger.warning("Post-reconnect readiness probe failed (%s)", failure_origin(err))
        logger.info("Reconnected to graph database at %s:%d", self.host, self.port)
        result = True
        return result

    def disconnect(self):
        """Close the driver and stop its event loop."""
        with self.internal_lock:
            loop, thread = self.loop, self.loop_thread
            self.loop = ()
            self.loop_thread = ()
            self.reconnect_future = ()
            self.available = False
            self.reconnect_needed = False
            if not loop or not thread:
                self.driver = ()
                self.active_sockets = 0
                self.kept_alive = self.opened
        if loop and thread:
            future = asyncio_run_coroutine_threadsafe(self.shutdown(), loop)
            # The shutdown ends when its cancelled work and the driver's close have finished; a stalled connection is
            # ended by the connection watchdog's keepalive, never by elapsed time.
            try:
                future.result()
            except Exception as err:
                logger.warning("Graph driver shutdown did not finish (%s)", failure_origin(err))
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()
            logger.info("Disconnected from graph database")

    async def shutdown(self) -> None:
        """Cancel outstanding work on the loop, then close the driver."""
        current = asyncio_current_task()
        pending = [task for task in asyncio_all_tasks() if task is not current]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio_wait(pending)
        with self.internal_lock:
            driver = self.driver
            self.driver = ()
        if driver:
            try:
                await driver.close()
            finally:
                with self.internal_lock:
                    self.active_sockets = 0
                    self.kept_alive = self.opened
        else:
            with self.internal_lock:
                self.active_sockets = 0
                self.kept_alive = self.opened

    def current_driver(self) -> tuple:
        """Return (loop, driver) for a statement, or raise when reads must fail fast."""
        with self.internal_lock:
            if not self.available or not self.driver:
                raise RuntimeError(f"graph database is unavailable at {self.host}:{self.port}")
            result = (self.loop, self.driver)
            return result

    def run_on(self, loop, driver, statement: str, parameters: dict) -> list:
        """Run one statement and return its rows.

        The wait has no deadline. A connection-level failure, the keepalive
        watchdog's among them, marks the connection lost, so later reads fail
        immediately until the after-turn reconnect.
        """
        sendable = {key: coerce_params(value) for key, value in parameters.items()}
        future = asyncio_run_coroutine_threadsafe(read_rows(driver, statement, sendable, MAX_GRAPH_READ_ROWS), loop)
        try:
            # A connection the pool opens for this statement gets its watchdog within one check while the statement waits.
            while futures_wait((future,), timeout=GRAPH_KEEPALIVE_CHECK_SECONDS).not_done:
                self.keep_opened_sockets_alive()
            result = future.result()
        except Exception as err:
            if is_connection_error(err):
                with self.internal_lock:
                    if self.driver is driver:
                        self.available = False
                        self.reconnect_needed = True
            raise
        self.keep_opened_sockets_alive()
        return result

    def execute(self, query: str, parameters=()) -> list:
        """Execute a Cypher query and return results as a list of dicts.

        Raises if the database is unavailable or a query fails so graph
        absence and service unavailability are never conflated.
        Mutating or ambiguous Cypher is rejected before reaching the database.
        """
        if is_write_cypher(query) and query not in FIXED_READ_PROCEDURE_QUERIES:
            raise ValueError("ENGRAM graph access is read-only")

        if isinstance(parameters, Mapping):
            query_parameters = dict(parameters)
        elif parameters:
            raise ValueError("graph query parameters must be an object")
        else:
            query_parameters = {}
        loop, driver = self.current_driver()
        try:
            result = self.run_on(loop, driver, query, query_parameters)
            return result
        except (Neo4jError, DriverError, OSError) as err:
            # The database's rejection of a query (a missing procedure or index included)
            # is a client error and logs at debug, as every graph-read failure does at the
            # caller; lost connections are operational and log as errors.
            if isinstance(err, ClientError):
                logger.debug("Query rejected by the graph database (%s)", failure_origin(err))
            else:
                logger.error("Query failed (%s)", failure_origin(err))
            # Only the exception type crosses this boundary.
            raise RuntimeError(f"Query failed ({type(err).__name__})") from err

    def vector_search_propositions(
        self,
        embedding: list[float],
        *,
        evaluation_time: str,
        index_name: str = PROPOSITION_VECTOR_INDEX_NAME,
        limit: int = DEFAULT_GRAPH_VECTOR_LIMIT,
        min_similarity: float = DEFAULT_VECTOR_MIN_SIMILARITY,
        allowed_workspace_scope: str = "",
    ) -> list:
        """Search active two-entity fact Propositions through the fixed ANN read, widened until ``limit`` pass.

        Generic ``CALL`` remains forbidden on :meth:`execute`. This method
        exposes no caller-supplied Cypher; only a validated vector-index
        identifier and bounded scalar parameters reach its fixed read query.
        ``evaluation_time`` is the caller's UTC instant for the valid-time filter.
        """
        if not isinstance(index_name, str) or not VECTOR_INDEX_NAME.fullmatch(index_name):
            raise ValueError("invalid vector index name")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("embedding must be a non-empty list")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_GRAPH_VECTOR_LIMIT:
            raise ValueError(f"limit must be an integer from 1 through {MAX_GRAPH_VECTOR_LIMIT}")
        if (
            not isinstance(min_similarity, (int, float))
            or isinstance(min_similarity, bool)
            or not 0.0 <= float(min_similarity) <= 1.0
        ):
            raise ValueError("min_similarity must be between 0 and 1")
        if not isinstance(allowed_workspace_scope, str):
            raise ValueError("allowed_workspace_scope must be a string")
        projection_timestamp(evaluation_time, True, "graph vector evaluation time")
        result = nearest_passing_rows(
            self,
            VECTOR_SEARCH_PROPOSITIONS_QUERY,
            {
                "index_name": index_name,
                "query_embedding": embedding,
                "min_similarity": float(min_similarity),
                "evaluation_time": evaluation_time,
                "allowed_workspace_scope": allowed_workspace_scope,
            },
            limit,
        )
        return result

    def structured_proposition_projections(
        self,
        value: str,
        *,
        projection_id: PropositionProjectionQuery,
        limit: int = 10,
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> list[dict]:
        """Run one allow-listed structured Proposition projection and strictly decode its rows."""
        term = require_text(value, "Proposition projection search value", MAX_PROPOSITION_PROJECTION_TERM_BYTES, allow_empty=False)
        if projection_id == PropositionProjectionQuery.STRUCTURED_ENTITY:
            query = STRUCTURED_ENTITY_PROPOSITION_PROJECTION_QUERY
        elif projection_id == PropositionProjectionQuery.STRUCTURED_KEYWORD:
            query = STRUCTURED_KEYWORD_PROPOSITION_PROJECTION_QUERY
        else:
            raise InvalidRequestError("structured Proposition projection query identifier is unsupported")
        row_limit = projection_int(limit, "Proposition projection limit", 1, MAX_PROPOSITION_PROJECTION_ROWS)
        rows = self.execute(query, {"value": term, "limit": row_limit, **assertion_basis_parameters(basis_window)})
        result = decode_projection_rows(rows, projection_id, "", row_limit)
        return result

    def canonical_entity_matches(self, surface: str, *, limit: int = MAX_RELATION_CANDIDATES) -> list[dict]:
        """Resolve an entity surface through one fixed, read-only query."""
        term = require_text(surface, "canonical entity surface", MAX_RELATION_LABEL_BYTES, allow_empty=False)
        row_limit = projection_int(limit, "canonical entity match limit", 1, MAX_RELATION_CANDIDATES)
        rows = self.execute(CANONICAL_ENTITY_MATCH_QUERY, {"surface": term, "limit": row_limit})
        if not isinstance(rows, list) or len(rows) > row_limit:
            raise InvalidRequestError("canonical entity query returned an invalid collection")
        decoded = [canonical_entity_match_from_graph_row(row) for row in rows]
        if len({row.get("canonical_id", "") for row in decoded}) != len(decoded):
            raise InvalidRequestError("canonical entity query returned duplicate identities")
        folded_term = term.casefold()
        result = sorted(
            decoded,
            key=lambda row: (row.get("primary_label", "").casefold() != folded_term, row.get("canonical_id", "")),
        )
        return result

    def canonical_predicate_matches(self, surface: str, *, limit: int = MAX_RELATION_CANDIDATES) -> list[dict]:
        """Resolve a Predicate surface through one fixed, read-only query."""
        term = require_text(surface, "canonical Predicate surface", MAX_RELATION_LABEL_BYTES, allow_empty=False)
        row_limit = projection_int(limit, "canonical Predicate match limit", 1, MAX_RELATION_CANDIDATES)
        rows = self.execute(CANONICAL_PREDICATE_MATCH_QUERY, {"surface": term, "limit": row_limit})
        if not isinstance(rows, list) or len(rows) > row_limit:
            raise InvalidRequestError("canonical Predicate query returned an invalid collection")
        decoded = [canonical_predicate_match_from_graph_row(row) for row in rows]
        if len({row.get("canonical_id", "") for row in decoded}) != len(decoded):
            raise InvalidRequestError("canonical Predicate query returned duplicate identities")
        folded_term = term.casefold()
        result = sorted(
            decoded,
            key=lambda row: (
                row.get("primary_label", "").casefold() != folded_term and row.get("canonical_id", "").casefold() != folded_term,
                row.get("canonical_id", ""),
            ),
        )
        return result

    def relation_one_hop_proposition_projections(
        self,
        subject_entity_id: str,
        predicate_id: str,
        *,
        limit: int = MAX_RELATION_PLAN_ROWS,
        include_historical: bool = False,
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> list[dict]:
        """Execute only the allow-listed parameterized one-hop Proposition template."""
        subject = require_identifier(
            subject_entity_id, "relation subject_entity_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        )
        predicate = require_identifier(
            predicate_id, "relation predicate_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        )
        if not isinstance(include_historical, bool):
            raise InvalidRequestError("relation include_historical must be a boolean")
        row_limit = projection_int(limit, "relation one-hop limit", 1, MAX_RELATION_PLAN_ROWS)
        rows = self.execute(
            RELATION_ONE_HOP_PROPOSITION_PROJECTION_QUERY,
            {
                "subject_entity_id": subject,
                "predicate_id": predicate,
                "include_historical": include_historical,
                "limit": row_limit,
                **assertion_basis_parameters(basis_window),
            },
        )
        result = decode_relation_projection_rows(rows, row_limit)
        return result

    def vector_search_proposition_projections(
        self,
        embedding: list[float],
        *,
        index_name: str = PROPOSITION_VECTOR_INDEX_NAME,
        limit: int = DEFAULT_GRAPH_VECTOR_LIMIT,
        min_similarity: float = DEFAULT_VECTOR_MIN_SIMILARITY,
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> list[dict]:
        """Run the fixed ANN Proposition projection without returning graph prose or arbitrary properties.

        Only Propositions with an active Assertion inside the request's basis
        window are returned, each projected from its lowest-ID such basis.
        """
        if not isinstance(index_name, str) or not VECTOR_INDEX_NAME.fullmatch(index_name):
            raise InvalidRequestError("invalid Proposition projection vector index name")
        if not isinstance(embedding, list) or not embedding:
            raise InvalidRequestError("Proposition projection embedding must be a non-empty list")
        if len(embedding) > MAX_PROPOSITION_PROJECTION_EMBEDDING_DIMENSIONS:
            raise InvalidRequestError(
                "Proposition projection embedding exceeds the limit of "
                f"{MAX_PROPOSITION_PROJECTION_EMBEDDING_DIMENSIONS} dimensions"
            )
        for component in embedding:
            if isinstance(component, bool) or not isinstance(component, (int, float)) or not math_isfinite(float(component)):
                raise InvalidRequestError("Proposition projection embedding must contain finite numeric values")
        row_limit = projection_int(limit, "Proposition projection vector limit", 1, MAX_PROPOSITION_PROJECTION_ROWS)
        similarity = projection_score(min_similarity, True, "Proposition projection min_similarity")
        rows = nearest_passing_rows(
            self,
            VECTOR_PROPOSITION_PROJECTION_QUERY,
            {
                "index_name": index_name,
                "query_embedding": embedding,
                "min_similarity": similarity,
                **assertion_basis_parameters(basis_window),
            },
            row_limit,
        )
        result = decode_projection_rows(rows, PropositionProjectionQuery.VECTOR, index_name, row_limit)
        return result

    def proposition_projection_by_id(self, proposition_id: str, basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS) -> list[dict]:
        """Re-read one Proposition through the fixed canonical projection for publication revalidation.

        The request's basis window selects the same Assertion basis discovery used.
        """
        identifier = require_identifier(
            proposition_id,
            "Proposition projection revalidation proposition_id",
            maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES,
        )
        rows = self.execute(
            PROPOSITION_PROJECTION_BY_ID_QUERY, {"proposition_id": identifier, **assertion_basis_parameters(basis_window)}
        )
        result = decode_projection_rows(rows, PropositionProjectionQuery.BY_ID, "", 1)
        return result

    def proposition_projections_by_ids(
        self,
        proposition_ids: tuple[str, ...],
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> dict[str, list[dict]]:
        """Re-read multiple Propositions by ID in bounded Bolt batches."""
        if not isinstance(proposition_ids, tuple):
            raise InvalidRequestError("Proposition projection batch proposition_ids must be a tuple")
        unique_ids = tuple(
            dict.fromkeys(
                require_identifier(
                    value,
                    "Proposition projection revalidation proposition_id",
                    maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES,
                )
                for value in proposition_ids
            )
        )
        if not unique_ids:
            result: dict[str, list[dict]] = {}
            return result
        basis_params = assertion_basis_parameters(basis_window)
        chunk_size = max(1, MAX_PROPOSITION_PROJECTION_ROWS // 2)
        by_id: dict[str, list[dict]] = {identifier: [] for identifier in unique_ids}
        for start in range(0, len(unique_ids), chunk_size):
            chunk = list(unique_ids[start : start + chunk_size])
            row_limit = min(MAX_PROPOSITION_PROJECTION_ROWS, max(2, len(chunk) * 2))
            rows = self.execute(
                PROPOSITION_PROJECTIONS_BY_IDS_QUERY,
                {"proposition_ids": chunk, "limit": row_limit, **basis_params},
            )
            decoded = decode_projection_rows(rows, PropositionProjectionQuery.BY_ID, "", len(chunk))
            for item in decoded:
                prop_id = item.get("proposition_id", "")
                if prop_id in by_id:
                    by_id[prop_id] = [item]
        result = by_id
        return result

    def canonical_predicate_matches_batch(
        self,
        surfaces: tuple[str, ...],
        *,
        limit: int = MAX_RELATION_CANDIDATES,
    ) -> dict[str, list[dict]]:
        """Resolve multiple Predicate surfaces in one read-only Bolt query."""
        if not isinstance(surfaces, tuple):
            raise InvalidRequestError("canonical Predicate batch surfaces must be a tuple")
        row_limit = projection_int(limit, "canonical Predicate match limit", 1, MAX_RELATION_CANDIDATES)
        terms = tuple(
            dict.fromkeys(
                require_text(surface, "canonical Predicate surface", MAX_RELATION_LABEL_BYTES, allow_empty=False)
                for surface in surfaces
            )
        )
        if not terms:
            result: dict[str, list[dict]] = {}
            return result
        grouped: dict[str, list[dict]] = {term: [] for term in terms}
        seen_ids: dict[str, set[str]] = {term: set() for term in terms}
        expected_fields = CANONICAL_PREDICATE_MATCH_FIELDS | {"surface"}
        chunk_size = max(1, MAX_GRAPH_READ_ROWS // row_limit)
        for offset in range(0, len(terms), chunk_size):
            chunk = terms[offset : offset + chunk_size]
            batch_limit = len(chunk) * row_limit
            rows = self.execute(
                CANONICAL_PREDICATE_MATCH_BATCH_QUERY,
                {"surfaces": list(chunk), "per_input_limit": row_limit, "limit": batch_limit},
            )
            if not isinstance(rows, list) or len(rows) > batch_limit:
                raise InvalidRequestError("canonical Predicate batch query returned an invalid collection")
            for row in rows:
                if not isinstance(row, Mapping) or set(row) != expected_fields:
                    raise InvalidRequestError("canonical Predicate batch row has invalid fields")
                surface_value = require_text(row.get("surface", ""), "canonical Predicate surface", MAX_RELATION_LABEL_BYTES)
                if surface_value not in grouped:
                    continue
                predicate_row = {field: item for field, item in row.items() if field in CANONICAL_PREDICATE_MATCH_FIELDS}
                decoded_row = canonical_predicate_match_from_graph_row(predicate_row)
                canonical_id = decoded_row.get("canonical_id", "")
                surface_seen = seen_ids.get(surface_value, set())
                if canonical_id in surface_seen:
                    raise InvalidRequestError("canonical Predicate query returned duplicate identities")
                surface_seen.add(canonical_id)
                bucket = grouped.get(surface_value, [])
                if len(bucket) < row_limit:
                    bucket.append(decoded_row)
        result = {}
        for term in terms:
            folded_term = term.casefold()
            result[term] = sorted(
                grouped.get(term, []),
                key=lambda item, folded=folded_term: (
                    item.get("primary_label", "").casefold() != folded and item.get("canonical_id", "").casefold() != folded,
                    item.get("canonical_id", ""),
                ),
            )
        return result

    def relation_one_hop_proposition_projections_batch(
        self,
        subject_entity_ids: tuple[str, ...],
        predicate_id: str,
        *,
        limit: int = MAX_RELATION_PLAN_ROWS,
        include_historical: bool = False,
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> dict[str, list[dict]]:
        """Execute one batched parameterized one-hop query across frontier subjects."""
        if not isinstance(subject_entity_ids, tuple):
            raise InvalidRequestError("relation batch subject_entity_ids must be a tuple")
        predicate = require_identifier(
            predicate_id, "relation predicate_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        )
        if not isinstance(include_historical, bool):
            raise InvalidRequestError("relation include_historical must be a boolean")
        row_limit = projection_int(limit, "relation one-hop limit", 1, MAX_RELATION_PLAN_ROWS)
        subjects = tuple(
            dict.fromkeys(
                require_identifier(value, "relation subject_entity_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES)
                for value in subject_entity_ids
            )
        )
        if not subjects:
            result: dict[str, list[dict]] = {}
            return result
        grouped: dict[str, list[dict]] = {subject: [] for subject in subjects}
        basis_params = assertion_basis_parameters(basis_window)
        chunk_size = max(1, MAX_GRAPH_READ_ROWS // row_limit)
        for offset in range(0, len(subjects), chunk_size):
            chunk = subjects[offset : offset + chunk_size]
            batch_limit = len(chunk) * row_limit
            rows = self.execute(
                RELATION_ONE_HOP_BATCH_QUERY,
                {
                    "subject_entity_ids": list(chunk),
                    "predicate_id": predicate,
                    "include_historical": include_historical,
                    "per_input_limit": row_limit,
                    "limit": batch_limit,
                    **basis_params,
                },
            )
            decoded = decode_relation_projection_rows(rows, batch_limit)
            for item in decoded:
                subject_id = item.get("projection", {}).get("subject_entity_id", "")
                if subject_id in grouped and len(grouped.get(subject_id, [])) < row_limit:
                    grouped.get(subject_id, []).append(item)
        result = grouped
        return result

    def revalidated_relation_one_hop(
        self,
        subject_entity_id: str,
        predicate_id: str,
        *,
        limit: int = MAX_RELATION_PLAN_ROWS,
        include_historical: bool = False,
        basis_window: dict = UNCONSTRAINED_ASSERTION_BASIS,
    ) -> dict:
        """Read one-hop Propositions alongside canonical subject and Predicate labels in one query."""
        subject = require_identifier(
            subject_entity_id, "relation subject_entity_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        )
        predicate = require_identifier(
            predicate_id, "relation predicate_id", maximum_bytes=MAX_PROPOSITION_PROJECTION_IDENTIFIER_BYTES
        )
        if not isinstance(include_historical, bool):
            raise InvalidRequestError("relation include_historical must be a boolean")
        row_limit = projection_int(limit, "relation one-hop limit", 1, MAX_RELATION_PLAN_ROWS)
        rows = self.execute(
            REVALIDATED_RELATION_ONE_HOP_QUERY,
            {
                "subject_entity_id": subject,
                "predicate_id": predicate,
                "include_historical": include_historical,
                "limit": row_limit,
                **assertion_basis_parameters(basis_window),
            },
        )
        if not isinstance(rows, list) or len(rows) > row_limit:
            raise InvalidRequestError("relation one-hop query returned an invalid collection")
        subject_label = ""
        predicate_label = ""
        stripped_rows: list[dict] = []
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != REVALIDATED_RELATION_ONE_HOP_FIELDS:
                raise InvalidRequestError("relation revalidation row has invalid fields")
            subject_label = require_text(
                row.get("subject_label", ""), "canonical entity primary label", MAX_RELATION_LABEL_BYTES, allow_empty=False
            )
            predicate_label = require_text(
                row.get("predicate_label", ""), "canonical Predicate primary label", MAX_RELATION_LABEL_BYTES, allow_empty=False
            )
            stripped_rows.append({field: item for field, item in row.items() if field in RELATION_ONE_HOP_RESULT_FIELDS})
        decoded = decode_relation_projection_rows(stripped_rows, row_limit)
        result = {"rows": decoded, "subject_label": subject_label, "predicate_label": predicate_label}
        return result


def connect_graph(
    host: str = DEFAULT_GRAPH_HOST,
    port: int = DEFAULT_GRAPH_PORT,
    username: str = "",
    password: str = "",
    *,
    use_tls: bool = False,
    ca_certificate: str = "",
) -> MemGraphConnection:
    """Connect to the graph database and check that its schema is compatible.

    The connection and schema check are attempted immediately. An
    unreachable or incompatible graph fails startup rather than presenting
    an empty query result as graph readiness.
    """
    client = MemGraphConnection(
        host=host,
        port=port,
        username=username,
        password=password,
        use_tls=use_tls,
        ca_certificate=ca_certificate,
    )
    client.schema_checked = True
    # Ownership passes to the caller only after validation; every unsuccessful
    # connection or preflight outcome, including a raised catalog read, stops
    # the client's loop and driver here.
    try:
        if not client.connect():
            raise RuntimeError(f"graph database is unavailable at {host}:{port}")
        report = verify_schema(client, packaged_schema())
        if not report.get("valid", False):
            raise RuntimeError(f"graph database schema preflight failed: {report}")
    except BaseException:
        client.disconnect()
        raise
    client.schema_report = report
    return client
