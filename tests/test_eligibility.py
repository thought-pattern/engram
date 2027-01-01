"""Process-memory accepted-response eligibility tests."""

from datetime import UTC, datetime

from pytest import mark as pytest_mark, raises as pytest_raises

from engram.artifacts import validate_cached_response_artifact
from engram.constants_artifacts import LifecycleState
from engram.constants_evidence import EligibilityExclusionReason
from engram.constants_identity import ExactLookupOutcome
from engram.eligibility import (
    capture_standalone_eligibility_context,
    contextual_exact_lookup,
    eligibility_context,
    eligibility_decision_context_signature,
    evaluate_artifact_eligibility,
    validate_eligibility_context,
    validate_eligibility_decision,
)
from engram.errors import InvalidRequestError
from engram.identity import retrieval_representation_bindings, scope_key
from tests.support_fixtures import ACCEPTED_ARTIFACT_FIELDS

NOW = "2026-08-12T16:00:00Z"
CONTEXT_VALUES = {
    "evaluation_time": NOW,
    "evaluation_time_available": True,
    "namespace": "tenant-a",
    "artifact_repository_available": True,
}


def test_factory_captures_one_utc_process_snapshot() -> None:
    calls = []

    def clock() -> datetime:
        calls.append(True)
        result = datetime(2026, 8, 12, 16, 0, tzinfo=UTC)
        return result

    captured = capture_standalone_eligibility_context(
        clock,
        scope_key(namespace="tenant-a"),
        True,
    )

    assert captured == eligibility_context(**CONTEXT_VALUES)
    assert len(calls) == 1


@pytest_mark.parametrize(
    ("changes", "reason"),
    [
        ({"artifact_repository_available": False}, EligibilityExclusionReason.ARTIFACT_REPOSITORY_UNAVAILABLE),
        (
            {"evaluation_time": "", "evaluation_time_available": False},
            EligibilityExclusionReason.EVALUATION_TIME_UNAVAILABLE,
        ),
        ({"namespace": "tenant-b"}, EligibilityExclusionReason.SCOPE_NAMESPACE_MISMATCH),
    ],
)
def test_request_context_exclusions_are_explicit(changes, reason) -> None:
    decision = evaluate_artifact_eligibility(
        validate_cached_response_artifact(ACCEPTED_ARTIFACT_FIELDS),
        eligibility_context(**{**CONTEXT_VALUES, **changes}),
    )

    assert "direct_answer_eligible" in decision
    assert decision.get("direct_answer_eligible", False) is False
    assert decision.get("exclusion_reason", EligibilityExclusionReason.ELIGIBLE) == reason


@pytest_mark.parametrize(
    ("lifecycle", "reason"),
    [
        (LifecycleState.SUPERSEDED, EligibilityExclusionReason.LIFECYCLE_SUPERSEDED),
        (LifecycleState.INVALIDATED, EligibilityExclusionReason.LIFECYCLE_INVALIDATED),
        (LifecycleState.RETIRED, EligibilityExclusionReason.LIFECYCLE_RETIRED),
    ],
)
def test_terminal_lifecycle_states_are_never_direct_answers(lifecycle, reason) -> None:
    replacement = "stmt-next" if lifecycle == LifecycleState.SUPERSEDED else ""
    decision = evaluate_artifact_eligibility(
        validate_cached_response_artifact({**ACCEPTED_ARTIFACT_FIELDS, "lifecycle": lifecycle, "superseded_by": replacement}),
        eligibility_context(**CONTEXT_VALUES),
    )

    assert "direct_answer_eligible" in decision
    assert decision.get("direct_answer_eligible", False) is False
    assert decision.get("exclusion_reason", EligibilityExclusionReason.ELIGIBLE) == reason


@pytest_mark.parametrize(
    ("artifact_changes", "evaluation_time", "eligible", "reason"),
    [
        (
            {
                "valid_from": NOW,
                "valid_from_available": True,
                "valid_until": "2026-08-12T17:00:00Z",
                "valid_until_available": True,
            },
            NOW,
            True,
            EligibilityExclusionReason.ELIGIBLE,
        ),
        (
            {"valid_from": "2026-08-12T17:00:00Z", "valid_from_available": True},
            NOW,
            False,
            EligibilityExclusionReason.NOT_YET_VALID,
        ),
        (
            {"valid_until": NOW, "valid_until_available": True},
            NOW,
            False,
            EligibilityExclusionReason.EXPIRED,
        ),
        (
            {
                "valid_from": "2026-08-13T00:00:00Z",
                "valid_from_available": True,
                "valid_until": "2026-08-12T00:00:00Z",
                "valid_until_available": True,
            },
            NOW,
            False,
            EligibilityExclusionReason.VALIDITY_INTERVAL_INVALID,
        ),
    ],
)
def test_validity_interval_is_half_open_and_evaluated_at_request_time(
    artifact_changes,
    evaluation_time,
    eligible,
    reason,
) -> None:
    decision = evaluate_artifact_eligibility(
        validate_cached_response_artifact({**ACCEPTED_ARTIFACT_FIELDS, **artifact_changes}),
        eligibility_context(**{**CONTEXT_VALUES, "evaluation_time": evaluation_time}),
    )

    assert "direct_answer_eligible" in decision
    assert decision.get("direct_answer_eligible", not eligible) is eligible
    assert decision.get("exclusion_reason", "") == reason


def test_active_current_artifact_is_eligible() -> None:
    decision = evaluate_artifact_eligibility(
        validate_cached_response_artifact(ACCEPTED_ARTIFACT_FIELDS),
        eligibility_context(**CONTEXT_VALUES),
    )

    assert decision.get("direct_answer_eligible", False) is True
    assert "exclusion_reason" in decision
    assert decision.get("exclusion_reason", EligibilityExclusionReason.ELIGIBLE) == "eligible"
    assert eligibility_decision_context_signature(decision) == ("20:2026-08-12T16:00:00Z|4:True|8:tenant-a|4:True")
    assert validate_eligibility_decision(decision) == decision


def test_contextual_exact_lookup_scans_current_artifacts_without_secondary_state() -> None:
    artifact = validate_cached_response_artifact(ACCEPTED_ARTIFACT_FIELDS)
    current_context = eligibility_context(**CONTEXT_VALUES)
    key = retrieval_representation_bindings(
        artifact.get("retrieval", {}),
        artifact.get("scope", {}),
    )[
        0
    ].get("key", {})
    artifacts = {artifact.get("statement_id", ""): artifact}

    eligible = contextual_exact_lookup(artifacts, key, current_context)
    unavailable = contextual_exact_lookup(
        artifacts,
        key,
        eligibility_context(**{**CONTEXT_VALUES, "artifact_repository_available": False}),
    )

    eligible_lookup = eligible.get("lookup", {})
    unavailable_lookup = unavailable.get("lookup", {})
    statement_id = artifact.get("statement_id", "")
    assert statement_id
    assert eligible_lookup.get("outcome", ExactLookupOutcome.MISS) == ExactLookupOutcome.FOUND
    assert eligible_lookup.get("statement_id", "") == statement_id
    assert "outcome" in unavailable_lookup
    assert unavailable_lookup.get("outcome", ExactLookupOutcome.MISS) == ExactLookupOutcome.MISS
    assert "statement_id" in unavailable_lookup
    assert unavailable_lookup.get("statement_id", "") == ""
    assert set(unavailable) == {"lookup", "decisions", "context_signature"}


@pytest_mark.parametrize(
    ("value", "message"),
    [
        ({}, "invalid fields"),
        (
            {
                "evaluation_time": "2026-08-12T12:00:00-04:00",
                "evaluation_time_available": True,
                "namespace": "tenant-a",
                "artifact_repository_available": True,
            },
            "ending in Z",
        ),
    ],
)
def test_context_validation_rejects_malformed_external_values(value, message) -> None:
    with pytest_raises(InvalidRequestError, match=message):
        validate_eligibility_context(value)


def test_eligibility_rejects_non_contract_inputs() -> None:
    with pytest_raises(InvalidRequestError, match="CachedResponseArtifact"):
        evaluate_artifact_eligibility({}, eligibility_context(**CONTEXT_VALUES))
    with pytest_raises(InvalidRequestError, match="EligibilityContext"):
        evaluate_artifact_eligibility(validate_cached_response_artifact(ACCEPTED_ARTIFACT_FIELDS), {})
