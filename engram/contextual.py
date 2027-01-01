"""Bounded Section 8 query-frame retention and follow-up enrichment."""

from math import isfinite as math_isfinite

from engram.constants import EMPTY_MAPPING
from engram.constants_identity import MAX_ENUM_WIRE_BYTES, QualifierKind, QueryOperator
from engram.constants_relation import (
    COMPACT_QUERY_FRAME_FIELDS,
    MAX_CONTEXTUAL_SUBJECTS,
    MAX_CONTEXTUAL_TOPIC_BYTES,
    MAX_CONTEXTUAL_TURN,
    MAX_CONTEXTUAL_TURN_DISTANCE,
    MIN_CONTEXTUAL_INHERITANCE_CONFIDENCE,
    ExpectedObjectType,
    TemporalQueryOperator,
)
from engram.constants_service import MAX_CACHE_REQUEST_BYTES
from engram.errors import IdentityValidationError, InvalidRequestError
from engram.identity import (
    entity_reference_from_dict,
    entity_reference_to_dict,
    extract_operator,
    identity_qualifier_from_dict,
    identity_qualifier_to_dict,
    normalize_retrieval_key,
    query_identity,
    relation_reference_from_dict,
    relation_reference_to_dict,
    validate_entity_reference,
    validate_identity_qualifier,
    validate_relation_reference,
)
from engram.resolution_frame import inheritance_provenance, query_frame_with_changes, validate_query_frame
from engram.temporal import temporal_query, temporal_query_from_dict, temporal_query_to_dict, validate_temporal_query
from engram.validation import require_text

FOLLOW_UP_LEADS = (
    "and ",
    "also ",
    "what about ",
    "how about ",
    "then ",
    "instead ",
)
FOLLOW_UP_REFERENTS = set({"it", "its", "that", "this", "they", "them", "their", "there", "he", "she"})


def internal_turn(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_CONTEXTUAL_TURN:
        raise InvalidRequestError(f"{name} must be an integer from 1 through {MAX_CONTEXTUAL_TURN}")
    return value


def internal_confidence(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidRequestError(f"{name} must be numeric")
    result = float(value)
    if not math_isfinite(result) or not 0.0 <= result <= 1.0:
        raise InvalidRequestError(f"{name} must be finite and from 0 through 1")
    return result


def internal_mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{name} must be an object")
    return value


def compact_query_frame(
    *,
    operator: object,
    subjects: object,
    relation: object,
    expected_object_type: object,
    qualifiers: object,
    source_turn: object,
    confidence: object,
    temporal_query_value: object = (),
    topic: object = "",
) -> dict:
    """Build the only query interpretation retained in human context."""
    if not isinstance(operator, QueryOperator):
        raise InvalidRequestError("compact query frame operator must be a QueryOperator")
    if not isinstance(expected_object_type, ExpectedObjectType):
        raise InvalidRequestError("compact query frame expected_object_type must be an ExpectedObjectType")
    try:
        validated_temporal = temporal_query() if temporal_query_value == () else validate_temporal_query(temporal_query_value)
    except InvalidRequestError as err:
        raise InvalidRequestError("compact query frame temporal_query must be a TemporalQuery") from err
    if not isinstance(subjects, tuple):
        raise InvalidRequestError("compact query frame subjects must be a tuple")
    if len(subjects) > MAX_CONTEXTUAL_SUBJECTS:
        raise InvalidRequestError(f"compact query frame subjects exceed the limit of {MAX_CONTEXTUAL_SUBJECTS}")
    try:
        validated_subjects = tuple(validate_entity_reference(value) for value in subjects)
        validated_relation = validate_relation_reference(relation)
    except IdentityValidationError as err:
        raise InvalidRequestError("compact query frame identity fields are malformed") from err
    subject_keys = tuple((value.get("surface", "").casefold(), value.get("canonical_id", "")) for value in validated_subjects)
    if len(subject_keys) != len(set(subject_keys)):
        raise InvalidRequestError("compact query frame subjects must be unique")
    if not isinstance(qualifiers, tuple):
        raise InvalidRequestError("compact query frame qualifiers must be a tuple")
    try:
        validated_qualifiers = tuple(validate_identity_qualifier(value) for value in qualifiers)
    except IdentityValidationError as err:
        raise InvalidRequestError("compact query frame qualifiers are malformed") from err
    qualifier_keys = tuple((value.get("kind", ""), value.get("value", "")) for value in validated_qualifiers)
    if len(qualifier_keys) != len(set(qualifier_keys)):
        raise InvalidRequestError("compact query frame qualifiers must be unique")
    result: dict = {
        "operator": operator,
        "subjects": validated_subjects,
        "relation": validated_relation,
        "expected_object_type": expected_object_type,
        "temporal_query": validated_temporal,
        "qualifiers": validated_qualifiers,
        "source_turn": internal_turn(source_turn, "compact query frame source_turn"),
        "confidence": internal_confidence(confidence, "compact query frame confidence"),
        "topic": require_text(topic, "compact query frame topic", MAX_CONTEXTUAL_TOPIC_BYTES, allow_empty=True),
    }
    return result


def validate_compact_query_frame(value: object) -> dict:
    data = internal_mapping(value, "CompactQueryFrame")
    observed = set(data)
    if observed != COMPACT_QUERY_FRAME_FIELDS:
        raise InvalidRequestError(
            "CompactQueryFrame has invalid fields: "
            f"missing={sorted(COMPACT_QUERY_FRAME_FIELDS - observed)}, "
            f"extra={sorted(observed - COMPACT_QUERY_FRAME_FIELDS)}"
        )
    # The exact field set is checked above, so every typed default below is unreachable.
    result = compact_query_frame(
        operator=data.get("operator", QueryOperator.UNKNOWN),
        subjects=data.get("subjects", ()),
        relation=data.get("relation", {}),
        expected_object_type=data.get("expected_object_type", ExpectedObjectType.UNKNOWN),
        temporal_query_value=data.get("temporal_query", {}),
        qualifiers=data.get("qualifiers", ()),
        source_turn=data.get("source_turn", 0),
        confidence=data.get("confidence", 0.0),
        topic=data.get("topic", ""),
    )
    return result


def compact_query_frame_to_dict(value: object) -> dict:
    frame = validate_compact_query_frame(value)
    result = {
        "operator": frame.get("operator", QueryOperator.UNKNOWN).value,
        "subjects": [entity_reference_to_dict(subject) for subject in frame.get("subjects", ())],
        "relation": relation_reference_to_dict(frame.get("relation", {})),
        "expected_object_type": frame.get("expected_object_type", ExpectedObjectType.UNKNOWN).value,
        "temporal_query": temporal_query_to_dict(frame.get("temporal_query", {})),
        "qualifiers": [identity_qualifier_to_dict(qualifier) for qualifier in frame.get("qualifiers", ())],
        "source_turn": frame.get("source_turn", 0),
        "confidence": frame.get("confidence", 0.0),
        "topic": frame.get("topic", ""),
    }
    return result


def compact_query_frame_from_dict(value: object) -> dict:
    data = internal_mapping(value, "CompactQueryFrame")
    observed = set(data)
    if observed != COMPACT_QUERY_FRAME_FIELDS:
        raise InvalidRequestError(
            "CompactQueryFrame has invalid fields: "
            f"missing={sorted(COMPACT_QUERY_FRAME_FIELDS - observed)}, "
            f"extra={sorted(observed - COMPACT_QUERY_FRAME_FIELDS)}"
        )
    # The exact field set is checked above, so every typed default below is unreachable.
    raw_subjects = data.get("subjects", [])
    raw_qualifiers = data.get("qualifiers", [])
    if not isinstance(raw_subjects, list) or not isinstance(raw_qualifiers, list):
        raise InvalidRequestError("serialized compact query frame collections must be lists")
    try:
        operator = QueryOperator(require_text(data.get("operator", ""), "compact operator", MAX_ENUM_WIRE_BYTES, allow_empty=False))
        expected = ExpectedObjectType(
            require_text(
                data.get("expected_object_type", ""), "compact expected_object_type", MAX_ENUM_WIRE_BYTES, allow_empty=False
            )
        )
    except ValueError as err:
        raise InvalidRequestError("serialized compact query frame enum is unsupported") from err
    result = compact_query_frame(
        operator=operator,
        subjects=tuple(entity_reference_from_dict(internal_mapping(item, "compact subject")) for item in raw_subjects),
        relation=relation_reference_from_dict(internal_mapping(data.get("relation", {}), "compact relation")),
        expected_object_type=expected,
        temporal_query_value=temporal_query_from_dict(internal_mapping(data.get("temporal_query", {}), "compact temporal query")),
        qualifiers=tuple(identity_qualifier_from_dict(internal_mapping(item, "compact qualifier")) for item in raw_qualifiers),
        source_turn=data.get("source_turn", 0),
        confidence=data.get("confidence", 0.0),
        topic=data.get("topic", ""),
    )
    return result


def infer_expected_object_type(operator: object) -> ExpectedObjectType:
    """Infer only the closed Section 4 object-type vocabulary."""
    if not isinstance(operator, QueryOperator):
        raise InvalidRequestError("expected object type inference requires a QueryOperator")
    values = {
        QueryOperator.WHO: ExpectedObjectType.PERSON,
        QueryOperator.WHERE: ExpectedObjectType.PLACE,
        QueryOperator.WHEN: ExpectedObjectType.DATE,
        QueryOperator.HOW_MANY: ExpectedObjectType.NUMBER,
        QueryOperator.COUNT: ExpectedObjectType.NUMBER,
        QueryOperator.EXISTS: ExpectedObjectType.BOOLEAN,
        QueryOperator.WHAT: ExpectedObjectType.ENTITY,
        QueryOperator.WHICH: ExpectedObjectType.ENTITY,
        QueryOperator.LOOKUP: ExpectedObjectType.ENTITY,
    }
    result = values.get(operator, ExpectedObjectType.UNKNOWN)
    return result


def is_elliptical_follow_up(request: object) -> bool:
    """Recognize bounded surface evidence for a context-dependent follow-up."""
    text = require_text(request, "follow-up request", MAX_CACHE_REQUEST_BYTES, allow_empty=False)
    normalized = normalize_retrieval_key(text)
    tokens = normalized.split()
    if not tokens:
        return False
    if normalized.startswith(FOLLOW_UP_LEADS):
        return True
    if any(token in FOLLOW_UP_REFERENTS for token in tokens):
        return True
    result = len(tokens) <= 4 and tokens[0] in {
        "who",
        "what",
        "where",
        "when",
        "which",
        "why",
        "how",
        "count",
    }
    return result


def classify_query_frame_operator(request: object, previous: object = EMPTY_MAPPING) -> dict:
    """Classify or conservatively inherit the existing QueryOperator vocabulary."""
    text = require_text(request, "operator request", MAX_CACHE_REQUEST_BYTES, allow_empty=False)
    normalized = normalize_retrieval_key(text)
    contextual_text = normalized
    for lead in FOLLOW_UP_LEADS:
        if normalized.startswith(lead):
            contextual_text = normalized[len(lead) :]
            break
    current = extract_operator(contextual_text)
    if current != QueryOperator.UNKNOWN:
        result: dict = {
            "operator": current,
            "confidence": 0.98,
            "inherited": False,
            "source_turn": 0,
        }
        return result
    if previous and is_elliptical_follow_up(text):
        prior = validate_compact_query_frame(previous)
        prior_confidence = prior.get("confidence", 0.0)
        if prior_confidence >= MIN_CONTEXTUAL_INHERITANCE_CONFIDENCE:
            result = {
                "operator": prior.get("operator", QueryOperator.UNKNOWN),
                "confidence": max(0.0, prior_confidence - 0.1),
                "inherited": True,
                "source_turn": prior.get("source_turn", 0),
            }
            return result
    result = {
        "operator": QueryOperator.UNKNOWN,
        "confidence": 0.0,
        "inherited": False,
        "source_turn": 0,
    }
    return result


def topic_continues(previous: dict, topic: str, follow_up: bool) -> bool:
    """Return whether the current turn stays on the prior frame's topic.

    Two named topics must match after retrieval normalization; a newly named topic
    breaks continuity; with no current topic, continuity follows the follow-up flag.
    """
    prior_topic = normalize_retrieval_key(previous.get("topic", "")) if previous.get("topic", "") else ""
    current_topic = normalize_retrieval_key(topic) if topic else ""
    if prior_topic and current_topic:
        result = prior_topic == current_topic
        return result
    if current_topic and not prior_topic:
        return False
    return follow_up


def frame_confidence(frame: dict, inherited_confidence: float = 0.0) -> float:
    """Return the weakest of the fixed observations the frame supports, or 0.0 with none.

    Each present field contributes one fixed confidence (operator, entities, relation,
    expected type, and any inherited confidence), so one weak field caps the frame.
    """
    # Callers pass a frame already accepted by validate_query_frame, so identity and relation are exact mappings.
    identity = frame.get("identity", {})
    entities = identity.get("entities", ())
    relation = identity.get("relation", {})
    observations = []
    if identity.get("operator", QueryOperator.UNKNOWN) != QueryOperator.UNKNOWN:
        observations.append(0.98)
    if entities:
        observations.append(0.95 if all(value.get("canonical_id", "") for value in entities) else 0.75)
    if relation.get("surface", ""):
        observations.append(0.95 if relation.get("canonical_id", "") else 0.7)
    if frame.get("expected_object_type", ExpectedObjectType.UNKNOWN) != ExpectedObjectType.UNKNOWN:
        observations.append(0.9)
    if inherited_confidence:
        observations.append(inherited_confidence)
    result = min(observations) if observations else 0.0
    return result


def enrich_query_frame(
    value: object,
    *,
    previous: object = EMPTY_MAPPING,
    current_turn: object,
    topic: object = "",
) -> dict:
    """Populate expected type and inherit only missing fields from nearby context."""
    frame = validate_query_frame(value)
    turn = internal_turn(current_turn, "current query frame turn")
    current_topic = require_text(topic, "current query frame topic", MAX_CONTEXTUAL_TOPIC_BYTES, allow_empty=True)
    # validate_query_frame enforces the exact frame and identity field sets, so the typed defaults are unreachable.
    identity = frame.get("identity", {})
    operator = identity.get("operator", QueryOperator.UNKNOWN)
    # The live request keeps every entity it named. Only the compact frame
    # carried to the next turn is limited to MAX_CONTEXTUAL_SUBJECTS.
    subjects = identity.get("entities", ())
    relation = identity.get("relation", {})
    qualifiers = identity.get("qualifiers", ())
    expected = frame.get("expected_object_type", ExpectedObjectType.UNKNOWN)
    expected_inferred = expected == ExpectedObjectType.UNKNOWN
    temporal = frame.get("temporal_query", {})
    original_text = frame.get("original_text", "")
    if expected_inferred:
        expected = infer_expected_object_type(operator)
    provenance = list(frame.get("inheritance", ()))
    normalized_request = normalize_retrieval_key(original_text)
    explicit_follow_up = normalized_request.startswith(FOLLOW_UP_LEADS) or any(
        token in FOLLOW_UP_REFERENTS for token in normalized_request.split()
    )
    temporal_operator = temporal.get("operator", TemporalQueryOperator.UNSPECIFIED)
    temporal_follow_up = not subjects and temporal_operator != TemporalQueryOperator.UNSPECIFIED
    follow_up = explicit_follow_up or temporal_follow_up or (not subjects and is_elliptical_follow_up(original_text))
    self_contained = bool(subjects) and not follow_up
    eligible_previous: object = {}
    if previous:
        prior = validate_compact_query_frame(previous)
        distance = turn - prior.get("source_turn", 0)
        if (
            not self_contained
            and 1 <= distance <= MAX_CONTEXTUAL_TURN_DISTANCE
            and prior.get("confidence", 0.0) >= MIN_CONTEXTUAL_INHERITANCE_CONFIDENCE
            and topic_continues(prior, current_topic, follow_up)
        ):
            eligible_previous = prior
    classification = classify_query_frame_operator(original_text, eligible_previous)
    classified_operator = classification.get("operator", QueryOperator.UNKNOWN)
    lead_follow_up = normalized_request.startswith(("what about ", "how about "))
    if (operator == QueryOperator.UNKNOWN or lead_follow_up) and classified_operator != QueryOperator.UNKNOWN:
        operator = classified_operator
        if classification.get("inherited", False):
            provenance.append(inheritance_provenance("operator", classification.get("source_turn", 0)))
        if expected_inferred or expected == ExpectedObjectType.UNKNOWN:
            expected = infer_expected_object_type(operator)

    if eligible_previous:
        prior = validate_compact_query_frame(eligible_previous)
        prior_turn = prior.get("source_turn", 0)
        if not self_contained:
            prior_operator = prior.get("operator", QueryOperator.UNKNOWN)
            if operator == QueryOperator.UNKNOWN and prior_operator != QueryOperator.UNKNOWN:
                operator = prior_operator
                provenance.append(inheritance_provenance("operator", prior_turn))
            prior_subjects = prior.get("subjects", ())
            if not subjects and prior_subjects:
                subjects = prior_subjects
                provenance.append(inheritance_provenance("subjects", prior_turn))
            prior_relation = prior.get("relation", {})
            if not relation.get("surface", "") and prior_relation.get("surface", ""):
                relation = prior_relation
                provenance.append(inheritance_provenance("relation", prior_turn))
            prior_expected = prior.get("expected_object_type", ExpectedObjectType.UNKNOWN)
            if expected == ExpectedObjectType.UNKNOWN and prior_expected != ExpectedObjectType.UNKNOWN:
                expected = prior_expected
                provenance.append(inheritance_provenance("expected_object_type", prior_turn))
            present_kinds = {qualifier.get("kind", "") for qualifier in qualifiers}
            if temporal.get("operator", TemporalQueryOperator.UNSPECIFIED) != TemporalQueryOperator.UNSPECIFIED:
                present_kinds.update({QualifierKind.CURRENT, QualifierKind.HISTORICAL, QualifierKind.TEMPORAL})
            inherited_qualifiers = tuple(
                qualifier for qualifier in prior.get("qualifiers", ()) if qualifier.get("kind", "") not in present_kinds
            )
            if inherited_qualifiers:
                qualifiers = (*qualifiers, *inherited_qualifiers)
                provenance.append(inheritance_provenance("qualifiers", prior_turn))
            if temporal.get("operator", TemporalQueryOperator.UNSPECIFIED) == TemporalQueryOperator.UNSPECIFIED:
                temporal = prior.get("temporal_query", {})
                if temporal.get("operator", TemporalQueryOperator.UNSPECIFIED) != TemporalQueryOperator.UNSPECIFIED:
                    provenance.append(inheritance_provenance("temporal_query", prior_turn))

    if expected == ExpectedObjectType.UNKNOWN:
        expected = infer_expected_object_type(operator)
    updated_identity: dict = query_identity(
        canonical_form=identity.get("canonical_form", ""),
        operator=operator,
        entities=subjects,
        relation=relation,
        qualifiers=qualifiers,
        lexical_terms=identity.get("lexical_terms", ()),
        scope=identity.get("scope", {}),
    )
    result = query_frame_with_changes(
        frame,
        {
            "identity": updated_identity,
            "expected_object_type": expected,
            "temporal_query": temporal,
            "inheritance": tuple(provenance),
        },
    )
    return result


def compact_query_frame_from_frame(
    value: object,
    *,
    source_turn: object,
    topic: object = "",
    previous: object = EMPTY_MAPPING,
) -> dict:
    """Project one enriched runtime frame into bounded context."""
    frame = validate_query_frame(value)
    current_turn = internal_turn(source_turn, "compact query frame source_turn")
    identity = frame.get("identity", {})
    inheritance = frame.get("inheritance", ())
    effective_turn = min([current_turn, *(item.get("source_turn", current_turn) for item in inheritance)])
    if inheritance and previous:
        prior = validate_compact_query_frame(previous)
        inherited_confidence = max(0.0, prior.get("confidence", 0.0) - 0.1)
        confidence = frame_confidence(frame, inherited_confidence=inherited_confidence) if inherited_confidence else 0.0
    elif inheritance:
        decayed = max(0.0, frame_confidence(frame) - 0.1 * max(1, current_turn - effective_turn))
        confidence = frame_confidence(frame, inherited_confidence=decayed) if decayed else 0.0
    else:
        confidence = frame_confidence(frame)
    result = compact_query_frame(
        operator=identity.get("operator", QueryOperator.UNKNOWN),
        subjects=identity.get("entities", ())[:MAX_CONTEXTUAL_SUBJECTS],
        relation=identity.get("relation", {}),
        expected_object_type=frame.get("expected_object_type", ExpectedObjectType.UNKNOWN),
        temporal_query_value=frame.get("temporal_query", {}),
        qualifiers=identity.get("qualifiers", ()),
        source_turn=effective_turn,
        confidence=confidence,
        topic=topic,
    )
    return result
