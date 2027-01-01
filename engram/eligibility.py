"""Request-scoped time, availability, and cache eligibility contracts."""

from datetime import datetime, timedelta

from engram.artifacts import lifecycle_base_eligibility, validate_cached_response_artifact
from engram.constants_artifacts import LifecycleDecisionReason, LifecycleState
from engram.constants_evidence import LIFECYCLE_EXCLUSION_REASONS, EligibilityExclusionReason
from engram.constants_identity import (
    ELIGIBILITY_CONTEXT_FIELDS,
    ELIGIBILITY_DECISION_FIELDS,
    EXACT_LOOKUP_RESULT_FIELDS,
    MAX_ELIGIBILITY_CONTEXT_SIGNATURE_BYTES,
    MAX_ELIGIBILITY_STATEMENT_ID_BYTES,
    MAX_EXACT_LOOKUP_OWNERS,
    MAX_EXACT_LOOKUP_PROVENANCE_BYTES,
    MAX_EXACT_LOOKUP_REPRESENTATION_BYTES,
    MAX_EXACT_LOOKUP_STATEMENT_ID_BYTES,
    MAX_NAMESPACE_BYTES,
    ExactLookupOutcome,
    RetrievalOrigin,
)
from engram.errors import IdentityValidationError, InvalidRequestError
from engram.identity import retrieval_representation_bindings, scope_key, validate_scope_key, validate_scoped_retrieval_key
from engram.validation import Characters, require_available_utc_timestamp, require_bool, require_text, utc_datetime


def require_exact_mapping(value: object, name: str, keys: set[str]) -> dict:
    """Require one mapping with exactly the declared keys."""
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{name} must be an object")
    actual = set(value)
    if actual != keys:
        missing = sorted(keys - actual)
        extra = sorted(actual - keys)
        raise InvalidRequestError(f"{name} has invalid fields: missing={missing}, extra={extra}")
    return value


def require_namespace(value: object) -> str:
    """Validate one scope namespace."""
    namespace = require_text(value, "eligibility namespace", MAX_NAMESPACE_BYTES, allow_empty=True)
    scope_key(namespace=namespace)
    return namespace


def datetime_to_timestamp(value: object) -> str:
    """Convert a timezone-aware UTC datetime to canonical contract text."""
    if not isinstance(value, datetime):
        raise InvalidRequestError("eligibility clock must return a datetime")
    if not value.tzinfo or value.utcoffset() != timedelta(0):
        raise InvalidRequestError("eligibility clock must return a timezone-aware UTC datetime")
    text = value.isoformat().replace("+00:00", "Z")
    require_available_utc_timestamp(text, True, "eligibility evaluation_time")
    return text


def eligibility_context(
    evaluation_time: object,
    evaluation_time_available: object,
    namespace: object,
    artifact_repository_available: object,
) -> dict:
    """Validate the fields of one request-scoped cache-eligibility context."""
    result: dict = {
        "evaluation_time": "",
        "evaluation_time_available": False,
        "namespace": require_namespace(namespace),
        "artifact_repository_available": require_bool(
            artifact_repository_available,
            "artifact_repository_available",
        ),
    }
    timestamp, available = require_available_utc_timestamp(
        evaluation_time,
        evaluation_time_available,
        "eligibility evaluation_time",
    )
    result["evaluation_time"] = timestamp
    result["evaluation_time_available"] = available
    return result


def validate_eligibility_context(value: object) -> dict:
    """Validate and copy one eligibility context."""
    data = require_exact_mapping(value, "EligibilityContext", ELIGIBILITY_CONTEXT_FIELDS)
    result = eligibility_context(
        data.get("evaluation_time", ""),
        data.get("evaluation_time_available", False),
        data.get("namespace", ""),
        data.get("artifact_repository_available", False),
    )
    return result


def eligibility_context_to_dict(value: object) -> dict:
    """Return the external dictionary for one eligibility context."""
    result = dict(validate_eligibility_context(value))
    return result


def eligibility_context_from_dict(value: object) -> dict:
    """Decode one external eligibility-context dictionary."""
    result = validate_eligibility_context(value)
    return result


def eligibility_decision(
    statement_id: object,
    generation: object,
    lifecycle_base_eligible: object,
    direct_answer_eligible: object,
    exclusion_reason: object,
    evaluation_time: object,
    evaluation_time_available: object,
    namespace: object,
    artifact_repository_available: object,
) -> dict:
    """Validate the fields of one complete cache-eligibility decision."""
    normalized_statement_id = require_text(
        statement_id,
        "eligibility statement_id",
        MAX_ELIGIBILITY_STATEMENT_ID_BYTES,
        allow_empty=False,
    )
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise InvalidRequestError("eligibility generation must be a positive integer")
    base_eligible = require_bool(lifecycle_base_eligible, "lifecycle_base_eligible")
    answer_eligible = require_bool(direct_answer_eligible, "direct_answer_eligible")
    if not isinstance(exclusion_reason, EligibilityExclusionReason):
        raise InvalidRequestError("exclusion_reason must be an EligibilityExclusionReason")
    if answer_eligible != (exclusion_reason == EligibilityExclusionReason.ELIGIBLE):
        raise InvalidRequestError("direct_answer_eligible must agree with exclusion_reason")
    timestamp, available = require_available_utc_timestamp(
        evaluation_time,
        evaluation_time_available,
        "eligibility evaluation_time",
    )
    repo_available = require_bool(
        artifact_repository_available,
        "artifact_repository_available",
    )
    if answer_eligible and not (base_eligible and available and repo_available):
        raise InvalidRequestError(
            "direct_answer_eligible requires lifecycle_base_eligible, evaluation_time_available, and artifact_repository_available"
        )
    result = {
        "statement_id": normalized_statement_id,
        "generation": generation,
        "lifecycle_base_eligible": base_eligible,
        "direct_answer_eligible": answer_eligible,
        "exclusion_reason": exclusion_reason,
        "evaluation_time": timestamp,
        "evaluation_time_available": available,
        "namespace": require_namespace(namespace),
        "artifact_repository_available": repo_available,
    }
    return result


def validate_eligibility_decision(value: object) -> dict:
    """Validate and copy one eligibility decision."""
    data = require_exact_mapping(value, "EligibilityDecision", ELIGIBILITY_DECISION_FIELDS)
    result = eligibility_decision(
        data.get("statement_id", ""),
        data.get("generation", 0),
        data.get("lifecycle_base_eligible", False),
        data.get("direct_answer_eligible", False),
        data.get("exclusion_reason", EligibilityExclusionReason.LIFECYCLE_RETIRED),
        data.get("evaluation_time", ""),
        data.get("evaluation_time_available", False),
        data.get("namespace", ""),
        data.get("artifact_repository_available", False),
    )
    return result


def eligibility_context_signature(values: tuple[object, ...]) -> str:
    """Encode context values as printable, unambiguous length-prefixed text."""
    if not isinstance(values, tuple):
        raise InvalidRequestError("eligibility context signature values must be a tuple")
    parts = []
    for value in values:
        text = str(value)
        parts.append(f"{len(text.encode('utf-8'))}:{text}")
    result = "|".join(parts)
    require_text(
        result,
        "eligibility context signature",
        MAX_ELIGIBILITY_CONTEXT_SIGNATURE_BYTES,
        allow_empty=False,
    )
    return result


def eligibility_decision_context_signature(value: object) -> str:
    """Return a stable request-context signature without internal JSON."""
    decision = validate_eligibility_decision(value)
    result = eligibility_context_signature(
        (
            str(decision.get("evaluation_time", "")),
            str(decision.get("evaluation_time_available", False)),
            str(decision.get("namespace", "")),
            str(decision.get("artifact_repository_available", False)),
        )
    )
    return result


def validity_exclusion_reason(artifact: dict, evaluation_timestamp: str) -> EligibilityExclusionReason:
    """Return the validity-interval outcome of one validated artifact at the evaluation time."""
    evaluation_time = utc_datetime(evaluation_timestamp)
    valid_from_available = artifact.get("valid_from_available", False)
    valid_until_available = artifact.get("valid_until_available", False)
    valid_from = utc_datetime(artifact.get("valid_from", "")) if valid_from_available else evaluation_time
    valid_until = utc_datetime(artifact.get("valid_until", "")) if valid_until_available else evaluation_time
    if valid_from_available and valid_until_available and valid_from >= valid_until:
        reason = EligibilityExclusionReason.VALIDITY_INTERVAL_INVALID
    elif valid_from_available and evaluation_time < valid_from:
        reason = EligibilityExclusionReason.NOT_YET_VALID
    elif valid_until_available and evaluation_time >= valid_until:
        reason = EligibilityExclusionReason.EXPIRED
    else:
        reason = EligibilityExclusionReason.ELIGIBLE
    return reason


def evaluate_artifact_eligibility(
    artifact: dict,
    context: dict,
) -> dict:
    """Evaluate one cache artifact without I/O, mutation, or inference."""
    try:
        current_artifact = validate_cached_response_artifact(artifact)
    except InvalidRequestError as err:
        raise InvalidRequestError("artifact must be a CachedResponseArtifact") from err
    try:
        current_context = validate_eligibility_context(context)
    except InvalidRequestError as err:
        raise InvalidRequestError("context must be an EligibilityContext") from err
    lifecycle = lifecycle_base_eligibility(current_artifact.get("lifecycle", LifecycleState.RETIRED))
    lifecycle_eligible = lifecycle.get("direct_answer_eligible", False)
    if not current_context.get("artifact_repository_available", False):
        reason = EligibilityExclusionReason.ARTIFACT_REPOSITORY_UNAVAILABLE
    elif not current_context.get("evaluation_time_available", False):
        reason = EligibilityExclusionReason.EVALUATION_TIME_UNAVAILABLE
    elif current_artifact.get("scope", {}).get("namespace", "") != current_context.get("namespace", ""):
        reason = EligibilityExclusionReason.SCOPE_NAMESPACE_MISMATCH
    elif not lifecycle_eligible:
        reason = LIFECYCLE_EXCLUSION_REASONS.get(
            lifecycle.get("reason", LifecycleDecisionReason.RETIRED),
            EligibilityExclusionReason.LIFECYCLE_RETIRED,
        )
    else:
        reason = validity_exclusion_reason(current_artifact, current_context.get("evaluation_time", ""))
    # Every branch reports the artifact's own lifecycle eligibility; request
    # conditions only change the exclusion reason.
    result = eligibility_decision(
        current_artifact.get("statement_id", ""),
        current_artifact.get("generation", 0),
        lifecycle_eligible,
        reason == EligibilityExclusionReason.ELIGIBLE,
        reason,
        current_context.get("evaluation_time", ""),
        current_context.get("evaluation_time_available", False),
        current_context.get("namespace", ""),
        current_context.get("artifact_repository_available", False),
    )
    return result


def exact_lookup_result(
    outcome: object,
    key: object,
    statement_id: object,
    generation: object,
    provenance: object,
    representation: object,
    owner_statement_ids: object,
    truncated: object,
) -> dict:
    """Validate one direct artifact lookup result without an implicit collision winner."""
    if not isinstance(outcome, ExactLookupOutcome):
        raise InvalidRequestError("exact lookup outcome must be an ExactLookupOutcome")
    try:
        normalized_key = validate_scoped_retrieval_key(key)
    except IdentityValidationError as err:
        raise InvalidRequestError("exact lookup key must be a ScopedRetrievalKey") from err
    selected = outcome == ExactLookupOutcome.FOUND
    normalized_statement_id = require_text(
        statement_id,
        "exact lookup statement_id",
        MAX_EXACT_LOOKUP_STATEMENT_ID_BYTES,
        allow_empty=not selected,
    )
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < (1 if selected else 0):
        raise InvalidRequestError("exact lookup generation is invalid")
    if not selected and (generation or normalized_statement_id):
        raise InvalidRequestError("non-found exact lookup must not select an artifact")
    normalized_provenance = require_text(
        provenance,
        "exact lookup provenance",
        MAX_EXACT_LOOKUP_PROVENANCE_BYTES,
        allow_empty=not selected,
    )
    # The matched representation is a raw request, which may span lines.
    normalized_representation = require_text(
        representation,
        "exact lookup representation",
        MAX_EXACT_LOOKUP_REPRESENTATION_BYTES,
        allow_empty=not selected,
        characters=Characters.LINES,
    )
    if selected:
        try:
            RetrievalOrigin(normalized_provenance)
        except ValueError as err:
            raise InvalidRequestError("exact lookup provenance must be a RetrievalOrigin value") from err
    elif normalized_provenance or normalized_representation:
        raise InvalidRequestError("non-found exact lookup selected fields must be empty")
    if not isinstance(owner_statement_ids, tuple):
        raise InvalidRequestError("exact lookup owner_statement_ids must be a tuple")
    if len(owner_statement_ids) > MAX_EXACT_LOOKUP_OWNERS:
        raise InvalidRequestError("exact lookup owner count exceeds the request bound")
    owners = tuple(
        require_text(owner, "exact lookup owner", MAX_EXACT_LOOKUP_STATEMENT_ID_BYTES, allow_empty=False)
        for owner in owner_statement_ids
    )
    if len(set(owners)) != len(owners):
        raise InvalidRequestError("exact lookup owner_statement_ids must be unique")
    if not isinstance(truncated, bool):
        raise InvalidRequestError("exact lookup truncated must be a boolean")
    if selected and not truncated and normalized_statement_id not in owners:
        raise InvalidRequestError("found exact lookup owners must include the selected artifact")
    result = {
        "outcome": outcome,
        "key": normalized_key,
        "statement_id": normalized_statement_id,
        "generation": generation,
        "provenance": normalized_provenance,
        "representation": normalized_representation,
        "owner_statement_ids": owners,
        "truncated": truncated,
    }
    return result


def validate_exact_lookup_result(value: object) -> dict:
    """Validate and copy one direct artifact lookup result."""
    data = require_exact_mapping(value, "ExactLookupResult", EXACT_LOOKUP_RESULT_FIELDS)
    result = exact_lookup_result(
        data.get("outcome", ExactLookupOutcome.MISS),
        data.get("key", {}),
        data.get("statement_id", ""),
        data.get("generation", 0),
        data.get("provenance", ""),
        data.get("representation", ""),
        data.get("owner_statement_ids", ()),
        data.get("truncated", False),
    )
    return result


def contextual_exact_lookup_result(
    lookup: object,
    decisions: object,
    context_signature: object,
) -> dict:
    """Validate one context-revalidated exact lookup result."""
    try:
        normalized_lookup = validate_exact_lookup_result(lookup)
    except InvalidRequestError as err:
        raise InvalidRequestError("contextual exact lookup must be an ExactLookupResult") from err
    if not isinstance(decisions, tuple):
        raise InvalidRequestError("contextual exact decisions must be a tuple")
    normalized_decisions = tuple(validate_eligibility_decision(decision) for decision in decisions)
    normalized_signature = require_text(
        context_signature,
        "contextual exact context_signature",
        MAX_ELIGIBILITY_CONTEXT_SIGNATURE_BYTES,
        allow_empty=False,
    )
    result = {
        "lookup": normalized_lookup,
        "decisions": normalized_decisions,
        "context_signature": normalized_signature,
    }
    return result


def contextual_exact_lookup(
    artifacts: dict[str, dict],
    key: dict,
    context: dict,
    trusted_artifacts: bool = False,
) -> dict:
    """Find the one directly eligible artifact that carries ``key`` in this snapshot.

    Every artifact with a binding equal to ``key`` is an owner and is evaluated against
    ``context``. Exactly one eligible owner is FOUND, more than one is a COLLISION, and
    none is a MISS. Owners and their decisions are kept in statement-ID order up to
    ``MAX_EXACT_LOOKUP_OWNERS``, with ``truncated`` set when more exist. The context
    signature comes from the first owner's decision, or from ``context`` when there is
    no owner. ``trusted_artifacts`` skips revalidating artifacts the caller read from
    live repository state; the mapping is only read during this call.
    """
    if not isinstance(artifacts, dict):
        raise InvalidRequestError("contextual exact artifacts must be an object")
    if not isinstance(trusted_artifacts, bool):
        raise InvalidRequestError("trusted_artifacts must be a boolean")
    try:
        current_key = validate_scoped_retrieval_key(key)
    except IdentityValidationError as err:
        raise InvalidRequestError("contextual exact key must be a ScopedRetrievalKey") from err
    current_context = validate_eligibility_context(context)
    candidates = artifacts
    if not trusted_artifacts:
        candidates = {}
        for statement_id, artifact in artifacts.items():
            if not isinstance(statement_id, str) or not statement_id:
                raise InvalidRequestError("contextual exact artifact keys must be non-empty strings")
            validated_artifact = validate_cached_response_artifact(artifact)
            if validated_artifact.get("statement_id", "") != statement_id:
                raise InvalidRequestError("contextual exact artifact key must match its statement_id")
            candidates[statement_id] = validated_artifact
    owners = []
    decisions = []
    owner_count = 0
    eligible_count = 0
    eligible_artifact = {}
    eligible_binding = {}
    for statement_id in sorted(candidates):
        artifact = candidates.get(statement_id, {})
        matched_binding = {}
        for binding in retrieval_representation_bindings(artifact.get("retrieval", {}), artifact.get("scope", {})):
            if binding.get("key", {}) == current_key:
                matched_binding = binding
                break
        if not matched_binding:
            continue
        decision = evaluate_artifact_eligibility(artifact, current_context)
        owner_count += 1
        if owner_count <= MAX_EXACT_LOOKUP_OWNERS:
            decisions.append(decision)
            owners.append(statement_id)
        if decision.get("direct_answer_eligible", False):
            eligible_count += 1
            if eligible_count == 1:
                eligible_artifact = artifact
                eligible_binding = matched_binding
    bounded_owners = tuple(owners)
    truncated = owner_count > len(bounded_owners)
    if eligible_count == 1:
        lookup = exact_lookup_result(
            ExactLookupOutcome.FOUND,
            current_key,
            eligible_artifact.get("statement_id", ""),
            eligible_artifact.get("generation", 0),
            eligible_binding.get("origin", RetrievalOrigin.CANONICAL).value,
            eligible_binding.get("representation", ""),
            bounded_owners,
            truncated,
        )
    else:
        outcome = ExactLookupOutcome.COLLISION if eligible_count > 1 else ExactLookupOutcome.MISS
        lookup = exact_lookup_result(outcome, current_key, "", 0, "", "", bounded_owners, truncated)
    signature = (
        eligibility_decision_context_signature(decisions[0])
        if decisions
        else eligibility_context_signature(
            (
                current_context.get("evaluation_time", ""),
                current_context.get("evaluation_time_available", False),
                current_context.get("namespace", ""),
                current_context.get("artifact_repository_available", False),
            )
        )
    )
    result = contextual_exact_lookup_result(lookup, tuple(decisions), signature)
    return result


def capture_standalone_eligibility_context(clock: object, scope: dict, artifact_repository_available: bool) -> dict:
    """Capture one request's eligibility context from exactly one read of ``clock``.

    ``clock`` must be callable and return a ``datetime``; the scope's namespace and the
    repository availability are validated with it.
    """
    if not callable(clock):
        raise InvalidRequestError("eligibility clock must be callable")
    try:
        current_scope = validate_scope_key(scope)
    except IdentityValidationError as err:
        raise InvalidRequestError("eligibility scope must be a ScopeKey") from err
    repository_available = require_bool(artifact_repository_available, "artifact_repository_available")
    moment = clock()
    if not isinstance(moment, datetime):
        raise InvalidRequestError("eligibility clock must return a datetime")
    result = eligibility_context(
        datetime_to_timestamp(moment),
        True,
        current_scope.get("namespace", ""),
        repository_available,
    )
    return result
