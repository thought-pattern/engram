"""Candidate normalization, fusion, eligibility, and ambiguity policy."""

from hashlib import sha256 as hashlib_sha256
from logging import getLogger as logging_getLogger
from math import isfinite as math_isfinite

from engram.artifacts import metadata_values_equal
from engram.composition import (
    composition_plan_from_dict,
    execute_composition_plan,
    phrase_composition_result,
)
from engram.constants import EARLIEST_UTC
from engram.constants_artifacts import LifecycleState
from engram.constants_fusion import (
    CANDIDATE_ELIGIBILITY_FIELDS,
    DEFAULT_FUSION_WEIGHTS,
    FUSION_AMBIGUITY_MARGIN,
    FUSION_ANSWER_THRESHOLD,
    FUSION_CONSERVATIVE_MINIMUM,
    FUSION_EVIDENCE_THRESHOLD,
    FUSION_MINIMUM_INDEPENDENT_SOURCES,
    FUSION_POLICY_FIELDS,
    FUSION_REQUIRE_SUPPORT_FOR_NON_EXACT,
    FUSION_SOURCE_FAMILY,
    FUSION_SOURCE_ORDER,
    MAX_FUSION_CONTRIBUTIONS,
    MAX_FUSION_INDEPENDENT_SOURCES,
    MAX_FUSION_REPORT_BYTES,
    MAX_FUSION_REPORT_CANDIDATES,
    MAX_FUSION_REPORT_CONTRIBUTIONS,
    MIN_FUSION_INDEPENDENT_SOURCES,
    RERANKER_BASE_SCORE_FEATURE,
    RERANKER_FEATURES,
    FusionFeature,
    FusionPolicyReason,
)
from engram.constants_graph import PropositionProjectionQuery
from engram.constants_relation import (
    COMPOSITION_CANDIDATE_PROVENANCE_FIELDS,
    GRAPH_COMPOSITION_PRODUCER,
    MAX_COMPOSITION_BRANCHES,
    MAX_COMPOSITION_HOPS,
    MAX_COMPOSITION_ROWS,
    MAX_RELATION_PLAN_ROWS,
    RELATION_CANDIDATE_PROVENANCE_FIELDS,
    RELATION_ONE_HOP_PRODUCER,
    ExpectedObjectType,
    GraphCompositionOperator,
    PredicateCardinality,
    RelationSelectionReason,
    TemporalQueryOperator,
)
from engram.constants_resolution import UTILITY_RESOLVER_PRODUCER, CandidateSource, EvidenceKind, ResolutionOutcome
from engram.eligibility import evaluate_artifact_eligibility
from engram.errors import InvalidRequestError, failure_origin
from engram.evidence import PropositionEligibilityEvaluator, assertion_basis_window
from engram.feedback_store import FeedbackStore
from engram.feedback_values import (
    canonical_fingerprint,
    constraint_fingerprint,
    internal_fingerprint,
)
from engram.graph import validate_proposition_projection
from engram.graph_recall import (
    current_proposition_projection,
    current_proposition_projections,
    relation_one_hop_proposition_projections,
    strict_current_proposition_projection,
    strict_relation_one_hop_projections,
    unpatched_memgraph_client,
)
from engram.relation import phrase_relation_result, select_relation_propositions
from engram.reranking import TransparentLogisticReranker
from engram.resolution import (
    empty_candidate,
    trusted_candidate,
    trusted_candidate_to_dict,
    trusted_candidate_with_changes,
    trusted_evidence_reference_to_dict,
    validate_candidate,
    validate_evidence_reference,
)
from engram.resolution_evidence import feature_set
from engram.resolution_frame import validate_query_frame
from engram.resolution_sizing import encoded_size
from engram.utilities import evaluate_named_utility, utility_statement_id
from engram.validation import require_bool

logger = logging_getLogger(__name__)

EMPTY_FEATURE_VALUES = {}


def bounded_unit(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math_isfinite(float(value)):
        raise InvalidRequestError("fusion feature values must be finite numbers")
    result = min(1.0, max(0.0, float(value)))
    return result


def policy_unit(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math_isfinite(float(value)):
        raise InvalidRequestError(f"{name} must be a finite number")
    selected = float(value)
    if not 0.0 <= selected <= 1.0:
        raise InvalidRequestError(f"{name} must be between 0 and 1")
    return selected


def exact_mapping(value: object, name: str, fields: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != fields or not all(isinstance(key, str) for key in value):
        raise InvalidRequestError(f"{name} has invalid fields")
    return value


def contains_none(value: object) -> bool:
    if value is None:
        result = True
        return result
    if isinstance(value, dict):
        result = any(contains_none(key) or contains_none(item) for key, item in value.items())
        return result
    if isinstance(value, (list, tuple)):
        result = any(contains_none(item) for item in value)
        return result
    result = False
    return result


def internal_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRequestError(f"{name} must be an integer")
    return value


def internal_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math_isfinite(float(value)):
        raise InvalidRequestError(f"{name} must be a finite number")
    result = float(value)
    return result


def trusted_normalized_feature_set_to_dict(current: dict) -> dict:
    """Serialize an engine-owned normalized feature set."""
    values = current.get("values", {})
    result = {
        "values": {feature.value: values.get(feature, 0.0) for feature in FusionFeature},
        "available": [feature.value for feature in current.get("available", ())],
    }
    return result


def fusion_policy(
    weights: object = DEFAULT_FUSION_WEIGHTS,
    answer_threshold: object = FUSION_ANSWER_THRESHOLD,
    evidence_threshold: object = FUSION_EVIDENCE_THRESHOLD,
    ambiguity_margin: object = FUSION_AMBIGUITY_MARGIN,
    minimum_independent_sources: object = FUSION_MINIMUM_INDEPENDENT_SOURCES,
    require_support_for_non_exact: object = FUSION_REQUIRE_SUPPORT_FOR_NON_EXACT,
    max_report_candidates: object = MAX_FUSION_REPORT_CANDIDATES,
) -> dict:
    """Validate and normalize the configurable first-generation linear fusion policy."""
    if not isinstance(weights, dict) or set(weights) != set(FusionFeature):
        raise InvalidRequestError("fusion weights must contain every canonical feature")
    normalized_weights = {}
    for feature in FusionFeature:
        value = weights.get(feature, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math_isfinite(float(value)) or value < 0:
            raise InvalidRequestError("fusion weights must be finite nonnegative numbers")
        normalized_weights[feature] = float(value)
    if normalized_weights.get(FusionFeature.MARGIN, 0.0) != 0.0:
        raise InvalidRequestError("margin is a decision feature and must have zero scoring weight")
    if not any(weight for feature, weight in normalized_weights.items() if feature != FusionFeature.MARGIN):
        raise InvalidRequestError("fusion policy must have a positive scoring weight")
    answer = policy_unit(answer_threshold, "fusion answer_threshold")
    evidence = policy_unit(evidence_threshold, "fusion evidence_threshold")
    margin = policy_unit(ambiguity_margin, "fusion ambiguity_margin")
    if evidence > answer:
        raise InvalidRequestError("fusion evidence_threshold cannot exceed answer_threshold")
    independent_sources = internal_integer(minimum_independent_sources, "minimum_independent_sources")
    if not MIN_FUSION_INDEPENDENT_SOURCES <= independent_sources <= MAX_FUSION_INDEPENDENT_SOURCES:
        raise InvalidRequestError(
            f"minimum_independent_sources must be from {MIN_FUSION_INDEPENDENT_SOURCES} through {MAX_FUSION_INDEPENDENT_SOURCES}"
        )
    support_required = require_bool(require_support_for_non_exact, "require_support_for_non_exact")
    report_candidates = internal_integer(max_report_candidates, "max_report_candidates")
    if not 1 <= report_candidates <= MAX_FUSION_REPORT_CANDIDATES:
        raise InvalidRequestError(f"max_report_candidates must be from 1 through {MAX_FUSION_REPORT_CANDIDATES}")
    result: dict = {
        "weights": dict(normalized_weights),
        "answer_threshold": answer,
        "evidence_threshold": evidence,
        "ambiguity_margin": margin,
        "minimum_independent_sources": independent_sources,
        "require_support_for_non_exact": support_required,
        "max_report_candidates": report_candidates,
    }
    return result


def validate_fusion_policy(value: object) -> dict:
    data = exact_mapping(value, "FusionPolicy", FUSION_POLICY_FIELDS)
    result = fusion_policy(
        data.get("weights", {}),
        data.get("answer_threshold", 0.0),
        data.get("evidence_threshold", 0.0),
        data.get("ambiguity_margin", 0.0),
        data.get("minimum_independent_sources", 0),
        data.get("require_support_for_non_exact", False),
        data.get("max_report_candidates", 0),
    )
    return result


def fusion_policy_to_dict(value: object) -> dict:
    current = validate_fusion_policy(value)
    weights = current.get("weights", {})
    result = {
        "weights": {feature.value: weights.get(feature, 0.0) for feature in FusionFeature},
        "answer_threshold": current.get("answer_threshold", 0.0),
        "evidence_threshold": current.get("evidence_threshold", 0.0),
        "ambiguity_margin": current.get("ambiguity_margin", 0.0),
        "minimum_independent_sources": current.get("minimum_independent_sources", 0),
        "require_support_for_non_exact": current.get("require_support_for_non_exact", False),
        "max_report_candidates": current.get("max_report_candidates", 0),
    }
    return result


def fusion_policy_from_dict(value: object) -> dict:
    data = exact_mapping(value, "FusionPolicy", FUSION_POLICY_FIELDS)
    raw_weights = data.get("weights", {})
    if not isinstance(raw_weights, dict) or set(raw_weights) != {feature.value for feature in FusionFeature}:
        raise InvalidRequestError("FusionPolicy weights have invalid fields")
    weights = {
        feature: internal_number(raw_weights.get(feature.value, 0.0), f"FusionPolicy {feature.value} weight")
        for feature in FusionFeature
    }
    result = fusion_policy(
        weights=weights,
        answer_threshold=internal_number(data.get("answer_threshold", 0.0), "FusionPolicy answer_threshold"),
        evidence_threshold=internal_number(data.get("evidence_threshold", 0.0), "FusionPolicy evidence_threshold"),
        ambiguity_margin=internal_number(data.get("ambiguity_margin", 0.0), "FusionPolicy ambiguity_margin"),
        minimum_independent_sources=internal_integer(
            data.get("minimum_independent_sources", 0), "FusionPolicy minimum_independent_sources"
        ),
        require_support_for_non_exact=require_bool(
            data.get("require_support_for_non_exact", False), "FusionPolicy require_support_for_non_exact"
        ),
        max_report_candidates=internal_integer(data.get("max_report_candidates", 0), "FusionPolicy max_report_candidates"),
    )
    return result


def candidate_eligibility(
    score_eligible: object = True,
    evidence_eligible: object = True,
    answer_eligible: object = True,
    reason_codes: object = (),
    feature_values: object = EMPTY_FEATURE_VALUES,
    feature_available: object = (),
) -> dict:
    """Validate separate score, evidence, and direct-answer eligibility."""
    if not isinstance(score_eligible, bool) or not isinstance(evidence_eligible, bool) or not isinstance(answer_eligible, bool):
        raise InvalidRequestError("candidate eligibility flags must be booleans")
    if answer_eligible and not score_eligible:
        raise InvalidRequestError("an answer-eligible candidate must be score eligible")
    if not isinstance(reason_codes, tuple):
        raise InvalidRequestError("candidate eligibility reasons must use FusionPolicyReason")
    validated_reasons = []
    for reason in reason_codes:
        if not isinstance(reason, FusionPolicyReason):
            raise InvalidRequestError("candidate eligibility reasons must use FusionPolicyReason")
        validated_reasons.append(reason)
    normalized_reasons = tuple(validated_reasons)
    if tuple(dict.fromkeys(normalized_reasons)) != normalized_reasons:
        raise InvalidRequestError("candidate eligibility reasons must be unique and ordered")
    if not isinstance(feature_values, dict):
        raise InvalidRequestError("eligibility feature values must be an object")
    values = {}
    for feature, value in feature_values.items():
        if not isinstance(feature, FusionFeature):
            raise InvalidRequestError("eligibility feature keys must be FusionFeature values")
        values[feature] = bounded_unit(value)
    if not isinstance(feature_available, tuple):
        raise InvalidRequestError("eligibility feature availability must use FusionFeature")
    validated_available = []
    for feature in feature_available:
        if not isinstance(feature, FusionFeature):
            raise InvalidRequestError("eligibility feature availability must use FusionFeature")
        validated_available.append(feature)
    normalized_available = tuple(validated_available)
    if any(feature not in values for feature in normalized_available):
        raise InvalidRequestError("available eligibility features must have values")
    ordered = tuple(feature for feature in FusionFeature if feature in set(normalized_available))
    if ordered != normalized_available:
        raise InvalidRequestError("eligibility feature availability must be unique and canonical-order sorted")
    result: dict = {
        "score_eligible": score_eligible,
        "evidence_eligible": evidence_eligible,
        "answer_eligible": answer_eligible,
        "reason_codes": normalized_reasons,
        "feature_values": dict(values),
        "feature_available": ordered,
    }
    return result


def validate_candidate_eligibility(value: object) -> dict:
    data = exact_mapping(value, "CandidateEligibility", CANDIDATE_ELIGIBILITY_FIELDS)
    result = candidate_eligibility(
        data.get("score_eligible", False),
        data.get("evidence_eligible", False),
        data.get("answer_eligible", False),
        data.get("reason_codes", ()),
        data.get("feature_values", {}),
        data.get("feature_available", ()),
    )
    return result


def trusted_candidate_eligibility_to_dict(current: dict) -> dict:
    """Serialize engine-owned candidate eligibility."""
    result = {
        "score_eligible": current.get("score_eligible", False),
        "evidence_eligible": current.get("evidence_eligible", False),
        "answer_eligible": current.get("answer_eligible", False),
        "reason_codes": [reason.value for reason in current.get("reason_codes", ())],
        "feature_values": {feature.value: value for feature, value in current.get("feature_values", {}).items()},
        "feature_available": [feature.value for feature in current.get("feature_available", ())],
    }
    return result


def abstaining_candidate_authority(candidate: dict, frame: dict) -> dict:
    """Return the safe default when no current-state authority was supplied."""
    del candidate, frame
    result = candidate_eligibility(
        False,
        False,
        False,
        (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,),
    )
    return result


def candidate_visibility_allowed(metadata: dict, scope: dict) -> bool:
    """Return whether candidate metadata permits disclosure in the exact scope."""
    visibility = metadata.get("visibility", "")
    if visibility in ("", "public", "scope"):
        result = True
        return result
    if visibility == "context":
        owner = metadata.get("owner_context_fingerprint", "")
        result = isinstance(owner, str) and bool(owner) and owner == scope.get("context_fingerprint", "")
        return result
    result = False
    return result


class EngramCandidateAuthority:
    """Revalidate response artifacts and deterministic candidates against their owners."""

    def __init__(self, engram, feedback_store: object = (), policy_fingerprint_value: str = "") -> None:
        self.internal_engram = engram
        if feedback_store != () and not isinstance(feedback_store, FeedbackStore):
            raise InvalidRequestError("candidate feedback_store must be FeedbackStore")
        if feedback_store != ():
            internal_fingerprint(policy_fingerprint_value, "candidate feedback policy fingerprint")
        self.internal_feedback_store = feedback_store
        self.internal_policy_fingerprint = policy_fingerprint_value
        self.internal_cache_active = False
        self.internal_projection_cache: dict[tuple, dict[str, tuple[dict, ...]]] = {}
        self.internal_relation_cache: dict[tuple, dict] = {}

    def open_turn_cache(self) -> bool:
        """Enable turn-scoped Proposition and one-hop relation caching."""
        if self.internal_cache_active:
            return False
        self.internal_cache_active = True
        self.internal_projection_cache = {}
        self.internal_relation_cache = {}
        return True

    def close_turn_cache(self, opened: bool) -> None:
        """Clear turn-scoped caches when the owning turn finishes."""
        if opened:
            self.internal_cache_active = False
            self.internal_projection_cache = {}
            self.internal_relation_cache = {}

    def current_projections_by_id(self, proposition_ids: tuple[str, ...], window: dict) -> dict[str, tuple[dict, ...]]:
        """Read current Proposition projections in a single batched lookup when supported."""
        unique_ids = tuple(dict.fromkeys(value for value in proposition_ids if isinstance(value, str) and value))
        if not unique_ids:
            result: dict[str, tuple[dict, ...]] = {}
            return result
        window_key = tuple(
            window.get(k, False)
            for k in ("basis_start", "basis_start_available", "basis_end", "basis_end_available", "basis_end_inclusive")
        )
        bucket = self.internal_projection_cache.setdefault(window_key, {}) if self.internal_cache_active else {}
        missing = tuple(prop_id for prop_id in unique_ids if prop_id not in bucket)
        if missing:
            reader = self.internal_engram.current_proposition_projection
            fetched = (
                current_proposition_projections(self.internal_engram, missing, window)
                if getattr(reader, "__func__", ()) is current_proposition_projection
                else {prop_id: reader(prop_id, window) for prop_id in missing}
            )
            if not self.internal_cache_active:
                return fetched
            bucket.update(fetched)
        result = {prop_id: bucket.get(prop_id, ()) for prop_id in unique_ids}
        return result

    def __call__(self, candidate: dict, frame: dict) -> dict:
        result = self.evaluate(candidate, frame)
        return result

    def current_relation_phrase(self, candidate: dict, provenance: dict, frame: dict) -> dict:
        """Re-read a one-hop candidate's Proposition by ID and rebuild its phrase."""
        statement_id = candidate.get("statement_id", "")
        window = assertion_basis_window(frame)
        try:
            current_values = self.current_projections_by_id((statement_id,), window).get(statement_id, ())
            if not isinstance(current_values, tuple) or len(current_values) != 1:
                result = {}
                return result
            current = validate_proposition_projection(current_values[0])
            response = phrase_relation_result(
                provenance.get("subject_label", ""),
                provenance.get("predicate_label", ""),
                provenance.get("object_label", ""),
            )
            object_type = ExpectedObjectType(str(provenance.get("object_type", "")))
            PredicateCardinality(str(provenance.get("predicate_cardinality", "")))
            selection_reason = RelationSelectionReason(str(provenance.get("selection_reason", "")))
        except ValueError:
            result = {}
            return result
        identity = (current.get("subject_entity_id", ""), current.get("predicate_id", ""), current.get("object_entity_id", ""))
        expected_identity = (
            provenance.get("subject_entity_id", ""),
            provenance.get("predicate_id", ""),
            provenance.get("object_entity_id", ""),
        )
        allowed_reasons = {
            RelationSelectionReason.SELECTED_UNIQUE,
            RelationSelectionReason.SELECTED_LATEST,
            RelationSelectionReason.SELECTED_TRUST_RANKED,
        }
        unchanged = (
            current.get("projection_id", "") == PropositionProjectionQuery.BY_ID
            and identity == expected_identity
            and current.get("supplied_trust_available", False)
            and current.get("supplied_trust", 0.0) == provenance.get("supplied_trust", 0.0)
            and selection_reason in allowed_reasons
        )
        if not unchanged:
            result = {}
            return result
        subject_label = provenance.get("subject_label", "")
        predicate_label = provenance.get("predicate_label", "")
        object_label = provenance.get("object_label", "")
        client = self.internal_engram.graph_client
        if client and callable(getattr(client, "relation_one_hop_proposition_projections", ())):
            include_historical = frame.get("temporal_query", {}).get("operator", TemporalQueryOperator.UNSPECIFIED) not in {
                TemporalQueryOperator.UNSPECIFIED,
                TemporalQueryOperator.CURRENT,
                TemporalQueryOperator.NOW,
            }
            use_combined = (
                unpatched_memgraph_client(
                    self.internal_engram,
                    (
                        "relation_one_hop_proposition_projections",
                        "revalidated_relation_one_hop",
                        "canonical_entity_matches",
                        "canonical_predicate_matches",
                    ),
                )
                and getattr(self.internal_engram.relation_one_hop_proposition_projections, "__func__", ())
                is relation_one_hop_proposition_projections
                and "canonical_entity_matches" not in self.internal_engram.__dict__
                and "canonical_predicate_matches" not in self.internal_engram.__dict__
            )
            if use_combined:
                rel_key = (expected_identity[0], expected_identity[1], include_historical, *window.values())
                bundle = self.internal_relation_cache.get(rel_key, {}) if self.internal_cache_active else {}
                if not bundle:
                    try:
                        bundle = client.revalidated_relation_one_hop(
                            expected_identity[0],
                            expected_identity[1],
                            limit=MAX_RELATION_PLAN_ROWS,
                            include_historical=include_historical,
                            basis_window=window,
                        )
                    except (RuntimeError, ValueError):
                        result = {}
                        return result
                    if self.internal_cache_active:
                        self.internal_relation_cache[rel_key] = bundle
                one_hop_rows = bundle.get("rows", [])
                subject_label = bundle.get("subject_label", "") or subject_label
                predicate_label = bundle.get("predicate_label", "") or predicate_label
            else:
                try:
                    one_hop_rows = strict_relation_one_hop_projections(
                        self.internal_engram,
                        expected_identity[0],
                        expected_identity[1],
                        row_limit=MAX_RELATION_PLAN_ROWS,
                        include_historical=include_historical,
                        basis_window=window,
                    )
                except (RuntimeError, ValueError):
                    result = {}
                    return result
            evaluator = PropositionEligibilityEvaluator()
            eligible_rows = tuple(
                row for row in one_hop_rows if evaluator.evaluate(row.get("projection", {}), frame).get("eligible", False)
            )
            selection = select_relation_propositions(eligible_rows, frame.get("temporal_query", {}))
            if (
                len(one_hop_rows) >= MAX_RELATION_PLAN_ROWS
                or not selection.get("direct_answer", False)
                or selection.get("selected_proposition_id", "") != statement_id
            ):
                result = {"conflict": True}
                return result
            matched_row = next(
                (row for row in eligible_rows if row.get("projection", {}).get("proposition_id", "") == statement_id),
                {},
            )
            if not matched_row:
                result = {}
                return result
            object_label = matched_row.get("object_label", object_label)
            object_type = matched_row.get("object_type", object_type)
            if not use_combined:
                if callable(getattr(client, "canonical_entity_matches", ())) and subject_label:
                    entity_rows = self.internal_engram.canonical_entity_matches(subject_label)
                    matched_entity = next((row for row in entity_rows if row.get("canonical_id", "") == expected_identity[0]), {})
                    if matched_entity:
                        subject_label = matched_entity.get("primary_label", subject_label)
                if callable(getattr(client, "canonical_predicate_matches", ())) and predicate_label:
                    predicate_rows = self.internal_engram.canonical_predicate_matches(predicate_label)
                    matched_pred = next((row for row in predicate_rows if row.get("canonical_id", "") == expected_identity[1]), {})
                    if matched_pred:
                        predicate_label = matched_pred.get("primary_label", predicate_label)
            response = phrase_relation_result(subject_label, predicate_label, object_label)
        result = {"current": current, "response": response, "object_type": object_type, "conflict": False}
        return result

    def relation_candidate(self, candidate: dict, frame: dict) -> dict:
        """Revalidate a deterministic one-hop phrase against current Proposition state."""
        provenance = candidate.get("provenance", {})
        if set(provenance) != RELATION_CANDIDATE_PROVENANCE_FIELDS or provenance.get("producer", "") != RELATION_ONE_HOP_PRODUCER:
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,),
            )
            return result
        if candidate.get("scope", {}) != frame.get("scope", {}):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_SCOPE_MISMATCH,))
            return result
        if frame.get("required_source_label", ""):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_SOURCE_MISMATCH,))
            return result
        if frame.get("required_metadata", {}):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_METADATA_MISMATCH,))
            return result
        candidate_evidence = candidate.get("evidence", ())
        only_reference = candidate_evidence[0] if len(candidate_evidence) == 1 else {}
        if (
            len(candidate_evidence) != 1
            or only_reference.get("kind", "") != EvidenceKind.PROPOSITION
            or only_reference.get("evidence_id", "") != candidate.get("statement_id", "")
        ):
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.SUPPORT_REFERENCE_STALE,),
            )
            return result
        rebuilt = self.current_relation_phrase(candidate, provenance, frame)
        if not rebuilt:
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,),
            )
            return result
        if rebuilt.get("conflict", False):
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.EXPLICIT_CONFLICT,),
            )
            return result
        current = rebuilt.get("current", {})
        response = rebuilt.get("response", "")
        object_type = rebuilt.get("object_type", ExpectedObjectType.UNKNOWN)
        if response != candidate.get("response", ""):
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.AUTHORITATIVE_RESPONSE_MISMATCH,),
            )
            return result
        if frame.get("expected_object_type", ExpectedObjectType.UNKNOWN) != ExpectedObjectType.UNKNOWN and (
            object_type == ExpectedObjectType.UNKNOWN
            or object_type != frame.get("expected_object_type", ExpectedObjectType.UNKNOWN)
        ):
            result = candidate_eligibility(
                True,
                True,
                False,
                (FusionPolicyReason.OBJECT_TYPE_FEATURE_MISMATCH,),
            )
            return result
        decision = PropositionEligibilityEvaluator().evaluate(current, frame)
        if not decision.get("eligible", False):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.ARTIFACT_INELIGIBLE,))
            return result
        result = candidate_eligibility(True, True, True)
        return result

    def current_composition_phrase(
        self, provenance: dict, chains: tuple, frame: dict, diagnostics: dict = EMPTY_FEATURE_VALUES
    ) -> dict:
        """Revalidate every Proposition of a composition and rebuild its phrase.

        ``chains`` holds the provenance's Proposition IDs, identity chain, trust chain,
        predicate labels, terminal labels and terminal types, already checked as tuples of
        matching lengths. Returns the phrase and terminal object type, or ``{}`` when a
        Proposition is unavailable, changed or no longer eligible, or the recorded result is
        incomplete. Only validation failures (``ValueError``) count as unavailable;
        programming errors propagate.
        """
        proposition_ids, identity_chain, trust_chain, predicate_labels, terminal_labels, terminal_types = chains
        try:
            operator = GraphCompositionOperator(str(provenance.get("operator", "")))
            terminal_type = ExpectedObjectType(str(terminal_types[0])) if terminal_types else ExpectedObjectType.UNKNOWN
        except ValueError:
            result = {}
            return result
        if operator == GraphCompositionOperator.COUNT:
            object_type = ExpectedObjectType.NUMBER
        elif operator in {
            GraphCompositionOperator.EXISTS,
            GraphCompositionOperator.AND,
            GraphCompositionOperator.OR,
            GraphCompositionOperator.NOT,
        }:
            object_type = ExpectedObjectType.BOOLEAN
        else:
            object_type = terminal_type
        evaluator = PropositionEligibilityEvaluator()
        validated_chain: list[tuple[str, tuple, float]] = []
        for proposition_id, identity_value, trust in zip(proposition_ids, identity_chain, trust_chain, strict=True):
            identity = identity_value if isinstance(identity_value, tuple) else ()
            chain_valid = (
                isinstance(proposition_id, str)
                and bool(proposition_id)
                and len(identity) == 3
                and not isinstance(trust, bool)
                and isinstance(trust, (int, float))
            )
            if not chain_valid:
                result = {}
                return result
            try:
                trust_value = float(trust)
            except OverflowError:
                result = {}
                return result
            validated_chain.append((proposition_id, identity, trust_value))
        try:
            projections_by_id = self.current_projections_by_id(
                tuple(prop_id for prop_id, _, _ in validated_chain), assertion_basis_window(frame)
            )
        except ValueError:
            projections_by_id = {}
        for proposition_id, identity, trust in validated_chain:
            try:
                current_values = projections_by_id.get(proposition_id, ())
                current = (
                    validate_proposition_projection(current_values[0])
                    if isinstance(current_values, tuple) and len(current_values) == 1
                    else {}
                )
            except ValueError:
                current = {}
            current_identity = (
                current.get("subject_entity_id", ""),
                current.get("predicate_id", ""),
                current.get("object_entity_id", ""),
            )
            if (
                not current
                or current.get("projection_id", "") != PropositionProjectionQuery.BY_ID
                or current_identity != identity
                or not current.get("supplied_trust_available", False)
                or current.get("supplied_trust", 0.0) != trust
                or not evaluator.evaluate(current, frame).get("eligible", False)
            ):
                result = {}
                return result
        root_label = str(provenance.get("root_label", ""))
        chain = " → ".join(str(value) for value in predicate_labels)
        if operator == GraphCompositionOperator.LOOKUP:
            if len(terminal_labels) != 1:
                result = {}
                return result
            response = f"{root_label} — {chain}: {terminal_labels[0]}."
        elif operator in {
            GraphCompositionOperator.EXISTS,
            GraphCompositionOperator.AND,
            GraphCompositionOperator.OR,
            GraphCompositionOperator.NOT,
        }:
            truth_value = provenance.get("truth_value", False)
            if not provenance.get("truth_available", False) or not isinstance(truth_value, bool):
                result = {}
                return result
            if operator in {GraphCompositionOperator.AND, GraphCompositionOperator.OR}:
                joined = f" {operator.value.lower()} ".join(str(value) for value in predicate_labels)
                response = f"{root_label} — {joined}: {'true' if truth_value else 'false'}."
            else:
                response = f"{root_label} — {operator.value.lower()} {chain}: {'true' if truth_value else 'false'}."
        else:
            aggregate = provenance.get("aggregate_value", "")
            if not provenance.get("aggregate_value_available", False) or not isinstance(aggregate, str) or not aggregate:
                result = {}
                return result
            client = self.internal_engram.graph_client
            if not client or not callable(getattr(client, "relation_one_hop_proposition_projections", ())):
                result = {}
                return result
            try:
                plan = composition_plan_from_dict(diagnostics.get("plan", {}) if isinstance(diagnostics, dict) else {})
            except InvalidRequestError:
                result = {}
                return result
            if (
                plan.get("operator") != operator
                or plan.get("root_entity_id", "") != provenance.get("root_entity_id", "")
                or plan.get("root_label", "") != root_label
            ):
                result = {}
                return result
            include_historical = frame.get("temporal_query", {}).get("operator", TemporalQueryOperator.UNSPECIFIED) not in {
                TemporalQueryOperator.UNSPECIFIED,
                TemporalQueryOperator.CURRENT,
                TemporalQueryOperator.NOW,
            }
            window = assertion_basis_window(frame)
            try:
                execution = execute_composition_plan(
                    plan,
                    lambda subject_id, predicate_id, limit: strict_relation_one_hop_projections(
                        self.internal_engram,
                        subject_id,
                        predicate_id,
                        row_limit=limit,
                        include_historical=include_historical,
                        basis_window=window,
                    ),
                    lambda projection: evaluator.evaluate(projection, frame, trusted_frame=True),
                    lambda projection: evaluator.revalidate(
                        projection,
                        frame,
                        lambda prop_id, basis: strict_current_proposition_projection(self.internal_engram, prop_id, basis),
                        trusted_frame=True,
                    ),
                )
            except (InvalidRequestError, RuntimeError, ValueError):
                result = {}
                return result
            if not execution.get("direct_result", False) or not execution.get("aggregate_value_available", False):
                result = {}
                return result
            response = phrase_composition_result(plan, execution)
        result = {"response": response, "object_type": object_type}
        return result

    def proposition_record_current(self, record: dict, frame: dict) -> bool:
        """Revalidate one Proposition evidence record against the current by-ID graph state."""
        evaluator = PropositionEligibilityEvaluator()
        refs = record.get("canonical_references", {})
        entries = [
            (
                record.get("proposition_id", ""),
                refs.get("subject_entity_id", ""),
                refs.get("predicate_id", ""),
                refs.get("object_entity_id", ""),
            )
        ]
        for step in record.get("path", ()):
            if isinstance(step, dict):
                entries.append(
                    (
                        step.get("proposition_id", ""),
                        step.get("subject_entity_id", ""),
                        step.get("predicate_id", ""),
                        step.get("object_entity_id", ""),
                    )
                )
        unique_entries: list[tuple[str, str, str, str]] = []
        checked: set[str] = set()
        for proposition_id, subj_id, pred_id, obj_id in entries:
            if not proposition_id or proposition_id in checked:
                continue
            checked.add(proposition_id)
            unique_entries.append((proposition_id, subj_id, pred_id, obj_id))
        try:
            projections_by_id = self.current_projections_by_id(
                tuple(prop_id for prop_id, _, _, _ in unique_entries), assertion_basis_window(frame)
            )
        except ValueError:
            projections_by_id = {}
        for proposition_id, subj_id, pred_id, obj_id in unique_entries:
            try:
                current_values = projections_by_id.get(proposition_id, ())
                current = (
                    validate_proposition_projection(current_values[0])
                    if isinstance(current_values, tuple) and len(current_values) == 1
                    else {}
                )
            except ValueError:
                current = {}
            current_identity = (
                current.get("subject_entity_id", ""),
                current.get("predicate_id", ""),
                current.get("object_entity_id", ""),
            )
            if (
                not current
                or current.get("projection_id", "") != PropositionProjectionQuery.BY_ID
                or current_identity != (subj_id, pred_id, obj_id)
                or not evaluator.evaluate(current, frame).get("eligible", False)
            ):
                return False
        return True

    def composition_candidate(self, candidate: dict, frame: dict) -> dict:
        """Revalidate every Proposition and reconstruct one bounded composition phrase."""
        provenance = candidate.get("provenance", {})
        if (
            set(provenance) != COMPOSITION_CANDIDATE_PROVENANCE_FIELDS
            or provenance.get("producer", "") != GRAPH_COMPOSITION_PRODUCER
        ):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
            return result
        if candidate.get("scope", {}) != frame.get("scope", {}):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_SCOPE_MISMATCH,))
            return result
        if frame.get("required_source_label", ""):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_SOURCE_MISMATCH,))
            return result
        if frame.get("required_metadata", {}):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_METADATA_MISMATCH,))
            return result
        # The exact field-set check above guarantees every key, so the defaults are never read.
        tuple_values = (
            provenance.get("proposition_ids", ()),
            provenance.get("identity_chain", ()),
            provenance.get("trust_chain", ()),
            provenance.get("predicate_labels", ()),
            provenance.get("terminal_labels", ()),
            provenance.get("terminal_types", ()),
        )
        if not all(isinstance(value, tuple) for value in tuple_values):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
            return result
        proposition_ids = tuple_values[0]
        identity_chain = tuple_values[1]
        trust_chain = tuple_values[2]
        predicate_labels = tuple_values[3]
        max_labels = MAX_COMPOSITION_HOPS * MAX_COMPOSITION_BRANCHES
        max_propositions = MAX_COMPOSITION_ROWS * MAX_COMPOSITION_BRANCHES
        if (
            not 1 <= len(predicate_labels) <= max_labels
            or not 1 <= len(proposition_ids) <= max_propositions
            or not (len(identity_chain) == len(trust_chain) == len(proposition_ids))
        ):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
            return result
        if (
            len(candidate.get("evidence", ())) != len(proposition_ids)
            or tuple(reference.get("evidence_id", "") for reference in candidate.get("evidence", ())) != proposition_ids
        ):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.SUPPORT_REFERENCE_STALE,))
            return result
        rebuilt = self.current_composition_phrase(provenance, tuple_values, frame, candidate.get("diagnostics", {}))
        if not rebuilt:
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
            return result
        response = rebuilt.get("response", "")
        object_type = rebuilt.get("object_type", ExpectedObjectType.UNKNOWN)
        if response != candidate.get("response", ""):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_RESPONSE_MISMATCH,))
            return result
        if frame.get("expected_object_type", ExpectedObjectType.UNKNOWN) != ExpectedObjectType.UNKNOWN and (
            object_type == ExpectedObjectType.UNKNOWN
            or object_type != frame.get("expected_object_type", ExpectedObjectType.UNKNOWN)
        ):
            result = candidate_eligibility(True, True, False, (FusionPolicyReason.OBJECT_TYPE_FEATURE_MISMATCH,))
            return result
        result = candidate_eligibility(True, True, True)
        return result

    def evaluate(self, candidate: dict, frame: dict) -> dict:
        candidate_provenance = candidate.get("provenance", {})
        producer = candidate_provenance.get("producer", "")
        if candidate.get("source", CandidateSource.EXACT) == CandidateSource.UTILITY and producer == RELATION_ONE_HOP_PRODUCER:
            result = self.relation_candidate(candidate, frame)
            return result
        if candidate.get("source", CandidateSource.EXACT) == CandidateSource.UTILITY and producer == GRAPH_COMPOSITION_PRODUCER:
            result = self.composition_candidate(candidate, frame)
            return result
        if candidate.get("source", CandidateSource.EXACT) == CandidateSource.UTILITY and producer == UTILITY_RESOLVER_PRODUCER:
            if frame.get("required_source_label", ""):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_SOURCE_MISMATCH,))
                return result
            if frame.get("required_metadata", {}):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_METADATA_MISMATCH,))
                return result
            plugin_name = candidate_provenance.get("plugin_name", "")
            evaluated = evaluate_named_utility(frame.get("original_text", ""), plugin_name)
            canonical_input = evaluated.get("canonical_input", "")
            # A candidate without a recorded canonical input never matches, even an empty one.
            if (
                evaluated.get("status", "") != "resolved"
                or "canonical_input" not in candidate_provenance
                or candidate_provenance.get("canonical_input", "") != canonical_input
            ):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
                return result
            if candidate.get("statement_id", "") != utility_statement_id(plugin_name, canonical_input):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
                return result
            if candidate.get("response", "") != evaluated.get("response", ""):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_RESPONSE_MISMATCH,))
                return result
            result = candidate_eligibility(True, True, True)
            return result
        artifact = self.internal_engram.response_repository.find_artifact(candidate.get("statement_id", ""))
        if artifact:
            # A found artifact is a complete accepted record, so its field defaults are never read.
            statement_id = artifact.get("statement_id", "")
            generation = artifact.get("generation", 0)
            metadata = artifact.get("metadata", {})
            support_references = artifact.get("support_references", ())
            eligibility_context = frame.get("eligibility_context", {})
            if isinstance(self.internal_feedback_store, FeedbackStore):
                if self.internal_feedback_store.stale_excluded(statement_id, generation):
                    result = candidate_eligibility(False, False, False, (FusionPolicyReason.FEEDBACK_STALE_EXCLUDED,))
                    return result
                if self.internal_feedback_store.policy_suppressed(
                    statement_id,
                    frame.get("scope", {}).get("namespace", ""),
                    self.internal_policy_fingerprint,
                ):
                    result = candidate_eligibility(False, False, False, (FusionPolicyReason.FEEDBACK_POLICY_SUPPRESSED,))
                    return result
            decision = evaluate_artifact_eligibility(artifact, eligibility_context)
            if not decision.get("direct_answer_eligible", False):
                result = candidate_eligibility(
                    False,
                    False,
                    False,
                    (FusionPolicyReason.ARTIFACT_INELIGIBLE,),
                )
                return result
            if artifact.get("scope", {}) != frame.get("scope", {}):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_SCOPE_MISMATCH,))
                return result
            if artifact.get("response", "") != candidate.get("response", ""):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_RESPONSE_MISMATCH,))
                return result
            if "generation" in candidate_provenance:
                candidate_generation = candidate_provenance.get("generation", 0)
                content_gen = self.internal_engram.response_repository.content_generation(statement_id)
                if (
                    isinstance(candidate_generation, bool)
                    or not isinstance(candidate_generation, int)
                    or candidate_generation < max(1, content_gen)
                    or candidate_generation > generation
                ):
                    result = candidate_eligibility(
                        False,
                        False,
                        False,
                        (FusionPolicyReason.AUTHORITATIVE_GENERATION_MISMATCH,),
                    )
                    return result
            required_source_label = frame.get("required_source_label", "")
            if required_source_label and artifact.get("provenance", {}).get("source_label", "") != required_source_label:
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_SOURCE_MISMATCH,))
                return result
            # Presence is tested first, so the lookup default is never compared.
            if any(
                key not in metadata or not metadata_values_equal(metadata.get(key, ""), value)
                for key, value in frame.get("required_metadata", {}).items()
            ):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.REQUIRED_METADATA_MISMATCH,))
                return result
            if not candidate_visibility_allowed(metadata, frame.get("scope", {})):
                result = candidate_eligibility(False, False, False, (FusionPolicyReason.OWNERSHIP_VISIBILITY_MISMATCH,))
                return result
            feature_values: dict[FusionFeature, float] = {
                FusionFeature.SUPPORT: float(bool(support_references)),
            }
            feature_available = [FusionFeature.SUPPORT]
            statistics = artifact.get("statistics", {})
            query_count = statistics.get("query_count", 0)
            if query_count:
                feature_values[FusionFeature.HISTORY] = statistics.get("hit_count", 0) / query_count
                feature_available.append(FusionFeature.HISTORY)
            if isinstance(self.internal_feedback_store, FeedbackStore):
                feedback_history = self.internal_feedback_store.history(
                    frame.get("identity", {}),
                    constraint_fingerprint(
                        frame.get("expected_object_type", ExpectedObjectType.UNKNOWN).value,
                        frame.get("required_metadata", {}),
                        required_source_label,
                    ),
                    statement_id,
                    generation,
                    self.internal_policy_fingerprint,
                    eligibility_context.get("evaluation_time", EARLIEST_UTC),
                )
                if feedback_history.get("available", False):
                    feedback_value = feedback_history.get("value", 0.0)
                    if FusionFeature.HISTORY in feature_available:
                        artifact_history = feature_values.get(FusionFeature.HISTORY, 0.0)
                        feature_values[FusionFeature.HISTORY] = (artifact_history + feedback_value) / 2.0
                    else:
                        feature_values[FusionFeature.HISTORY] = feedback_value
                        feature_available.append(FusionFeature.HISTORY)
            # Authority is optional metadata: absence leaves the feature unavailable.
            if "authority" in metadata:
                authority = metadata.get("authority", 0.0)
                if isinstance(authority, (int, float)) and not isinstance(authority, bool):
                    if isinstance(authority, int):
                        if 0 <= authority <= 1:
                            feature_values[FusionFeature.AUTHORITY] = float(authority)
                            feature_available.append(FusionFeature.AUTHORITY)
                    elif math_isfinite(authority) and 0.0 <= authority <= 1.0:
                        feature_values[FusionFeature.AUTHORITY] = authority
                        feature_available.append(FusionFeature.AUTHORITY)
            support_complete = metadata.get("support_complete", True)
            answer_eligible = isinstance(support_complete, bool) and support_complete
            reasons: tuple[FusionPolicyReason, ...] = () if answer_eligible else (FusionPolicyReason.SUPPORT_INCOMPLETE,)
            retained_support = tuple(
                reference.get("evidence_id", "")
                for reference in candidate.get("evidence", ())
                if reference.get("kind", "") == EvidenceKind.SUPPORT
            )
            support_ids = {reference.get("id", "") for reference in support_references}
            if any(reference_id not in support_ids for reference_id in retained_support):
                answer_eligible = False
                reasons = tuple(dict.fromkeys((*reasons, FusionPolicyReason.SUPPORT_REFERENCE_STALE)))
            result = candidate_eligibility(
                True,
                True,
                answer_eligible,
                reasons,
                feature_values,
                tuple(feature for feature in FusionFeature if feature in feature_available),
            )
            return result
        result = candidate_eligibility(False, False, False, (FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,))
        return result


def trusted_fusion_contribution_to_dict(current: dict) -> dict:
    """Serialize one engine-owned contribution."""
    result = {
        "candidate": trusted_candidate_to_dict(current.get("candidate", {})),
        "normalized": trusted_normalized_feature_set_to_dict(current.get("normalized", {})),
        "eligibility": trusted_candidate_eligibility_to_dict(current.get("eligibility", {})),
    }
    return result


def trusted_fusion_contribution_to_report_dict(current: dict) -> dict:
    """Render an engine-owned contribution for bounded diagnostics."""
    candidate = current.get("candidate", {})
    features = candidate.get("features", {})
    result = {
        "candidate_id": candidate.get("candidate_id", ""),
        "source": candidate.get("source", CandidateSource.EXACT).value,
        "raw_features": {
            "values": dict(features.get("values", {})),
            "unavailable": list(features.get("unavailable", ())),
        },
        "normalized_features": trusted_normalized_feature_set_to_dict(current.get("normalized", {})),
        "eligibility": trusted_candidate_eligibility_to_dict(current.get("eligibility", {})),
        "diagnostic_fields": sorted(candidate.get("diagnostics", {})),
        "evidence_ids": [reference.get("evidence_id", "") for reference in candidate.get("evidence", ())],
    }
    return result


def trusted_fused_candidate_sources(current: dict) -> tuple[CandidateSource, ...]:
    """Collect active sources from an engine-owned fused candidate."""
    sources = tuple(
        dict.fromkeys(
            contribution.get("candidate", {}).get("source", CandidateSource.EXACT)
            for contribution in current.get("contributions", ())
            if contribution.get("eligibility", {}).get("score_eligible", False)
        )
    )
    return sources


def trusted_fused_candidate_to_dict(current: dict) -> dict:
    """Serialize one engine-owned fused candidate."""
    score_contributions = current.get("score_contributions", {})
    result = {
        "candidate": trusted_candidate_to_dict(current.get("candidate", {})),
        "contributions": [trusted_fusion_contribution_to_dict(contribution) for contribution in current.get("contributions", ())],
        "normalized": trusted_normalized_feature_set_to_dict(current.get("normalized", {})),
        "score": current.get("score", 0.0),
        "score_contributions": {feature.value: score_contributions.get(feature, 0.0) for feature in FusionFeature},
        "eligibility": trusted_candidate_eligibility_to_dict(current.get("eligibility", {})),
    }
    return result


def trusted_fused_candidate_to_report_dict(current: dict) -> dict:
    """Render an engine-owned fused candidate for bounded diagnostics."""
    visible = current.get("contributions", ())[:MAX_FUSION_REPORT_CONTRIBUTIONS]
    sources = trusted_fused_candidate_sources(current)
    candidate = current.get("candidate", {})
    score_contributions = current.get("score_contributions", {})
    eligibility = current.get("eligibility", {})
    result = {
        "statement_id": candidate.get("statement_id", ""),
        "candidate_id": candidate.get("candidate_id", ""),
        "sources": [source.value for source in sources],
        "score": current.get("score", 0.0),
        "normalized_features": trusted_normalized_feature_set_to_dict(current.get("normalized", {})),
        "score_contributions": {feature.value: score_contributions.get(feature, 0.0) for feature in FusionFeature},
        "eligibility": {
            "score": eligibility.get("score_eligible", False),
            "evidence": eligibility.get("evidence_eligible", False),
            "answer": eligibility.get("answer_eligible", False),
            "reason_codes": [reason.value for reason in eligibility.get("reason_codes", ())],
        },
        "contributions": [trusted_fusion_contribution_to_report_dict(contribution) for contribution in visible],
        "omitted_contribution_count": len(current.get("contributions", ())) - len(visible),
    }
    return result


def normalize_validated_candidate_features(validated_candidate: dict) -> dict:
    """Normalize a candidate already copied and validated at the engine boundary.

    Raw feature reads below follow a presence test, so their defaults are never used.
    """
    raw = validated_candidate.get("features", {}).get("values", {})
    values = dict.fromkeys(FusionFeature, 0.0)
    available: set[FusionFeature] = set()

    def assign(feature: FusionFeature, value: float) -> None:
        values[feature] = bounded_unit(value)
        available.add(feature)

    source = validated_candidate.get("source", CandidateSource.EXACT)
    if source == CandidateSource.EXACT and "exact_match" in raw:
        assign(FusionFeature.EXACT, raw.get("exact_match", 0.0))
    if (
        source == CandidateSource.UTILITY
        and validated_candidate.get("provenance", {}).get("producer", "") == UTILITY_RESOLVER_PRODUCER
        and "utility_match" in raw
    ):
        assign(FusionFeature.EXACT, raw.get("utility_match", 0.0))
    if source == CandidateSource.SPARSE and "sparse_score" in raw:
        assign(FusionFeature.LEXICAL, raw.get("sparse_score", 0.0))
    if source in (CandidateSource.SUPPORT_SEMANTIC, CandidateSource.STANDALONE_SEMANTIC) and "semantic_score" in raw:
        assign(FusionFeature.SEMANTIC, raw.get("semantic_score", 0.0))
    for raw_name, feature in (
        ("entity_match", FusionFeature.ENTITY),
        ("relation_match", FusionFeature.RELATION),
        ("object_type_match", FusionFeature.OBJECT_TYPE),
    ):
        if raw_name in raw:
            assign(feature, raw.get(raw_name, 0.0))
    if source == CandidateSource.SUPPORT_SEMANTIC and "support_coverage" in raw:
        assign(FusionFeature.SUPPORT, raw.get("support_coverage", 0.0))
    elif validated_candidate.get("evidence", ()):
        support_available = any(item.get("kind", "") == EvidenceKind.SUPPORT for item in validated_candidate.get("evidence", ()))
        assign(FusionFeature.SUPPORT, float(support_available))
    if source in (CandidateSource.SUPPORT_SEMANTIC, CandidateSource.STANDALONE_SEMANTIC) and "authority_score" in raw:
        assign(FusionFeature.AUTHORITY, raw.get("authority_score", 0.0))
    ordered_available = tuple(feature for feature in FusionFeature if feature in available)
    result = {"values": values, "available": ordered_available}
    return result


def merge_validated_candidate_eligibility(
    validated_first: dict,
    validated_second: dict,
) -> dict:
    """Merge eligibility values already owned by the fusion engine."""
    reasons = tuple(dict.fromkeys((*validated_first.get("reason_codes", ()), *validated_second.get("reason_codes", ()))))
    values = dict(validated_first.get("feature_values", {}))
    values.update(validated_second.get("feature_values", {}))
    available = tuple(
        feature
        for feature in FusionFeature
        if feature in set(validated_first.get("feature_available", ())).union(validated_second.get("feature_available", ()))
    )
    result = {
        "score_eligible": validated_first.get("score_eligible", False) and validated_second.get("score_eligible", False),
        "evidence_eligible": validated_first.get("evidence_eligible", False) and validated_second.get("evidence_eligible", False),
        "answer_eligible": validated_first.get("answer_eligible", False) and validated_second.get("answer_eligible", False),
        "reason_codes": reasons,
        "feature_values": values,
        "feature_available": available,
    }
    return result


def canonical_native_key(value: object) -> tuple:
    """Return a type-tagged, totally ordered native key for one serialized record.

    The key distinguishes exactly what the canonical JSON encoding of the
    record distinguishes (Booleans, integers, floats by their shortest repr,
    string data, sequences and key-sorted mappings), so equal keys mean equal
    external encodings without producing text. Every tag carries one payload
    type, which keeps any two keys comparable.
    """
    if isinstance(value, bool):
        key = ("bool", value)
    elif isinstance(value, int):
        key = ("int", int(value))
    elif isinstance(value, float):
        if not math_isfinite(value):
            raise InvalidRequestError("fusion record keys require finite numbers")
        key = ("float", float.__repr__(value))
    elif isinstance(value, str):
        key = ("str", str.__str__(value))
    elif isinstance(value, (list, tuple)):
        key = ("list", tuple(canonical_native_key(item) for item in value))
    elif isinstance(value, dict):
        if not all(isinstance(name, str) for name in value):
            raise InvalidRequestError("fusion record keys require string mapping keys")
        key = ("dict", tuple((str.__str__(name), canonical_native_key(item)) for name, item in sorted(value.items())))
    else:
        raise InvalidRequestError("fusion record keys contain an unsupported native value")
    return key


def dedupe_evidence(
    evidence: tuple[dict, ...],
    scope: dict,
) -> tuple[tuple[dict, ...], int]:
    """Retain unique in-scope evidence and count conflicting identifiers."""
    groups: dict[str, dict[tuple, dict]] = {}
    for reference in evidence:
        if reference.get("scope", {}) != scope:
            continue
        variant_key = canonical_native_key(trusted_evidence_reference_to_dict(reference))
        groups.setdefault(reference.get("evidence_id", ""), {})[variant_key] = reference
    retained = []
    conflict_count = 0
    for evidence_id in sorted(groups):
        variants = groups.get(evidence_id, {})
        if len(variants) != 1:
            conflict_count += 1
            continue
        retained.extend(variants.values())
    result = tuple(retained), conflict_count
    return result


def apply_validated_authoritative_features(
    normalized: dict,
    eligibility: dict,
) -> dict:
    """Overlay authority values already validated at the fusion boundary.

    Candidate eligibility guarantees a value for every available feature.
    """
    values = dict(normalized.get("values", {}))
    available = set(normalized.get("available", ()))
    feature_values = eligibility.get("feature_values", {})
    for feature in eligibility.get("feature_available", ()):
        values[feature] = feature_values.get(feature, 0.0)
        available.add(feature)
    ordered_available = tuple(feature for feature in FusionFeature if feature in available)
    result = {"values": values, "available": ordered_available}
    return result


def fusion_request_memory_limit(
    frame: dict,
    candidates: object,
    evidence: object,
    working_memory_limit: object,
    working_memory_limit_available: object,
    cooperative_check: object,
) -> int:
    """Validate fusion bounds against an already validated frame before item work."""
    # Counts, scalar limits and the control callback are checked before any
    # per-item validation, copy or serialization work begins.
    if not isinstance(candidates, tuple):
        raise InvalidRequestError("fusion candidates must be a tuple of Candidate values")
    if len(candidates) > MAX_FUSION_CONTRIBUTIONS:
        raise InvalidRequestError(f"fusion candidates exceed the limit of {MAX_FUSION_CONTRIBUTIONS}")
    if not isinstance(evidence, tuple):
        raise InvalidRequestError("fusion evidence must be a tuple of EvidenceReference values")
    if len(evidence) > MAX_FUSION_CONTRIBUTIONS:
        raise InvalidRequestError(f"fusion evidence exceeds the limit of {MAX_FUSION_CONTRIBUTIONS}")
    if not isinstance(working_memory_limit_available, bool):
        raise InvalidRequestError("fusion working_memory_limit_available must be a boolean")
    if isinstance(working_memory_limit, bool) or not isinstance(working_memory_limit, int) or working_memory_limit < 0:
        raise InvalidRequestError("fusion working_memory_limit must be a nonnegative integer")
    if not working_memory_limit_available and working_memory_limit != 0:
        raise InvalidRequestError("fusion working_memory_limit requires availability")
    frame_working_memory_limit = frame.get("budget", {}).get("max_working_memory_bytes", 0)
    if working_memory_limit_available and working_memory_limit > frame_working_memory_limit:
        raise InvalidRequestError("fusion working_memory_limit exceeds the frame budget")
    if cooperative_check != () and not callable(cooperative_check):
        raise InvalidRequestError("fusion cooperative_check must be callable")
    result = working_memory_limit if working_memory_limit_available else frame_working_memory_limit
    return result


class CandidateFusionEngine:
    """Deterministic, bounded, non-generative first-generation fusion engine."""

    def __init__(
        self,
        policy: object = {},
        authority: object = abstaining_candidate_authority,
        reranker: object = (),
    ) -> None:
        policy_value = fusion_policy() if policy == {} else policy
        try:
            validated_policy = validate_fusion_policy(policy_value)
        except InvalidRequestError as err:
            raise InvalidRequestError("fusion policy must be a FusionPolicy") from err
        if not callable(authority):
            raise InvalidRequestError("fusion authority must be callable")
        if reranker != () and not isinstance(reranker, TransparentLogisticReranker):
            raise InvalidRequestError("fusion reranker must be a TransparentLogisticReranker")
        self.policy = validated_policy
        self.policy_fingerprint = policy_fingerprint(validated_policy)
        self.internal_authority = authority
        self.internal_reranker = reranker

    def individual_eligibility(
        self,
        candidate: dict,
        frame: dict,
        normalized: dict,
        candidate_id_conflict: bool,
    ) -> dict:
        if candidate_id_conflict:
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_ID_CONFLICT,))
            return result
        if candidate.get("scope", {}) != frame.get("scope", {}):
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_SCOPE_MISMATCH,))
            return result
        if candidate.get("lifecycle", LifecycleState.RETIRED) != LifecycleState.ACTIVE:
            result = candidate_eligibility(False, False, False, (FusionPolicyReason.CANDIDATE_LIFECYCLE_INELIGIBLE,))
            return result
        if any(reference.get("scope", {}) != frame.get("scope", {}) for reference in candidate.get("evidence", ())):
            result = candidate_eligibility(
                False,
                False,
                False,
                (FusionPolicyReason.CANDIDATE_EVIDENCE_SCOPE_MISMATCH,),
            )
            return result
        reasons = []
        answer_eligible = True
        if candidate.get("features", {}).get("values", {}).get("explicit_conflict", 0.0) > 0.0:
            answer_eligible = False
            reasons.append(FusionPolicyReason.EXPLICIT_CONFLICT)
        support_value = normalized.get("values", {}).get(FusionFeature.SUPPORT, 0.0)
        if FusionFeature.SUPPORT in normalized.get("available", ()) and support_value == 0.0:
            answer_eligible = False
            reasons.append(FusionPolicyReason.SUPPORT_INCOMPLETE)
        structural = candidate_eligibility(True, True, answer_eligible, tuple(reasons))
        authority = validate_candidate_eligibility(self.internal_authority(candidate, frame))
        result = merge_validated_candidate_eligibility(structural, authority)
        return result

    def internal_score(self, normalized: dict, *, answer_eligible: bool = True) -> tuple[float, dict[FusionFeature, float]]:
        # The validated policy weights and normalized values cover every FusionFeature.
        weights = self.policy.get("weights", {})
        normalized_values = normalized.get("values", {})
        weighted = dict.fromkeys(FusionFeature, 0.0)
        available_features = [
            feature for feature in normalized.get("available", ()) if feature not in (FusionFeature.EXACT, FusionFeature.MARGIN)
        ]
        max_weight = max((weights.get(feature, 0.0) for feature in available_features), default=0.0)
        scale = max_weight if max_weight > 0.0 else 1.0
        numerator = 0.0
        denominator = 0.0
        for feature in available_features:
            weight = weights.get(feature, 0.0) / scale
            contribution = weight * normalized_values.get(feature, 0.0)
            weighted[feature] = contribution
            numerator += contribution
            denominator += weight
        base = numerator / denominator if denominator else 0.0
        exact = normalized_values.get(FusionFeature.EXACT, 0.0) if FusionFeature.EXACT in normalized.get("available", ()) else 0.0
        weighted[FusionFeature.EXACT] = exact
        score = exact + (1.0 - exact) * base if answer_eligible else max(exact * 0.5, base)
        bounded_score = bounded_unit(score)
        result = (bounded_score, dict(weighted))
        return result

    def fuse_group(
        self,
        statement_id: str,
        contributions: tuple[dict, ...],
        frame: dict,
    ) -> dict:
        # Contributions are engine-built {candidate, normalized, eligibility} records whose
        # eligibility and normalized maps are complete, so the read defaults are never used.
        active = tuple(
            contribution for contribution in contributions if contribution.get("eligibility", {}).get("score_eligible", False)
        )
        representative = (active or contributions)[0].get("candidate", {})
        if active:
            eligibility = active[0].get("eligibility", {})
            for contribution in active[1:]:
                eligibility = merge_validated_candidate_eligibility(eligibility, contribution.get("eligibility", {}))
        else:
            eligibility = contributions[0].get("eligibility", {})
            for contribution in contributions[1:]:
                eligibility = merge_validated_candidate_eligibility(eligibility, contribution.get("eligibility", {}))
        excluded_reasons = tuple(
            reason
            for contribution in contributions
            if not contribution.get("eligibility", {}).get("score_eligible", False)
            for reason in contribution.get("eligibility", {}).get("reason_codes", ())
        )
        if active and excluded_reasons:
            eligibility = {
                "score_eligible": eligibility.get("score_eligible", False),
                "evidence_eligible": eligibility.get("evidence_eligible", False),
                "answer_eligible": eligibility.get("answer_eligible", False),
                "reason_codes": tuple(dict.fromkeys((*eligibility.get("reason_codes", ()), *excluded_reasons))),
                "feature_values": dict(eligibility.get("feature_values", {})),
                "feature_available": eligibility.get("feature_available", ()),
            }
        if active and len({contribution.get("candidate", {}).get("response", "") for contribution in active}) != 1:
            eligibility = {
                "score_eligible": False,
                "evidence_eligible": False,
                "answer_eligible": False,
                "reason_codes": tuple(
                    dict.fromkeys((*eligibility.get("reason_codes", ()), FusionPolicyReason.CANDIDATE_STATEMENT_CONFLICT))
                ),
                "feature_values": dict(eligibility.get("feature_values", {})),
                "feature_available": eligibility.get("feature_available", ()),
            }
            active = ()
        values = dict.fromkeys(FusionFeature, 0.0)
        available: set[FusionFeature] = set()
        for feature in FusionFeature:
            observed = [
                contribution.get("normalized", {}).get("values", {}).get(feature, 0.0)
                for contribution in active
                if feature in contribution.get("normalized", {}).get("available", ())
            ]
            if observed:
                values[feature] = min(observed) if feature in FUSION_CONSERVATIVE_MINIMUM else max(observed)
                available.add(feature)
        sources = tuple(
            dict.fromkeys(contribution.get("candidate", {}).get("source", CandidateSource.EXACT) for contribution in active)
        )
        families = tuple(dict.fromkeys(FUSION_SOURCE_FAMILY.get(source, "") for source in sources))
        if active:
            values[FusionFeature.AGREEMENT] = min(1.0, max(0.0, (len(families) - 1) / 2.0))
            available.add(FusionFeature.AGREEMENT)
        active_evidence = tuple(
            reference
            for contribution in active
            if FusionPolicyReason.SUPPORT_REFERENCE_STALE not in contribution.get("eligibility", {}).get("reason_codes", ())
            for reference in contribution.get("candidate", {}).get("evidence", ())
        )
        retained_evidence, evidence_conflicts = dedupe_evidence(active_evidence, frame.get("scope", {}))
        support_present = any(reference.get("kind", "") == EvidenceKind.SUPPORT for reference in retained_evidence)
        if active:
            values[FusionFeature.SUPPORT] = max(values.get(FusionFeature.SUPPORT, 0.0), float(support_present))
            available.add(FusionFeature.SUPPORT)
        reasons = list(eligibility.get("reason_codes", ()))
        answer_eligible = eligibility.get("answer_eligible", False)
        exact_value = values.get(FusionFeature.EXACT, 0.0)
        exact_present = CandidateSource.EXACT in sources and exact_value == 1.0
        utility_present = (
            any(
                contribution.get("candidate", {}).get("source", CandidateSource.EXACT) == CandidateSource.UTILITY
                and contribution.get("candidate", {}).get("provenance", {}).get("producer", "") == UTILITY_RESOLVER_PRODUCER
                for contribution in active
            )
            and exact_value == 1.0
        )
        deterministic_present = exact_present or utility_present
        if evidence_conflicts:
            answer_eligible = False
            reasons.append(FusionPolicyReason.EVIDENCE_REFERENCE_CONFLICT)
        if active and not deterministic_present and len(families) < self.policy.get("minimum_independent_sources", 0):
            answer_eligible = False
            reasons.append(FusionPolicyReason.INDEPENDENT_SOURCES_MISSING)
        if active and not deterministic_present and self.policy.get("require_support_for_non_exact", False) and not support_present:
            answer_eligible = False
            reasons.append(FusionPolicyReason.SUPPORT_INCOMPLETE)
        identity_features = (FusionFeature.ENTITY, FusionFeature.RELATION)
        if any(feature in available and values.get(feature, 0.0) == 0.0 for feature in identity_features):
            answer_eligible = False
            reasons.append(FusionPolicyReason.IDENTITY_FEATURE_MISMATCH)
        if (
            active
            and not deterministic_present
            and frame.get("expected_object_type", ExpectedObjectType.UNKNOWN) != ExpectedObjectType.UNKNOWN
            and (FusionFeature.OBJECT_TYPE not in available or values.get(FusionFeature.OBJECT_TYPE, 0.0) == 0.0)
        ):
            answer_eligible = False
            reasons.append(FusionPolicyReason.OBJECT_TYPE_FEATURE_MISMATCH)
        eligibility = {
            "score_eligible": eligibility.get("score_eligible", False),
            "evidence_eligible": eligibility.get("evidence_eligible", False),
            "answer_eligible": answer_eligible,
            "reason_codes": tuple(dict.fromkeys(reasons)),
            "feature_values": dict(eligibility.get("feature_values", {})),
            "feature_available": eligibility.get("feature_available", ()),
        }
        normalized = {"values": values, "available": tuple(feature for feature in FusionFeature if feature in available)}
        score, score_contributions = self.internal_score(normalized, answer_eligible=answer_eligible)
        digest = hashlib_sha256(f"{self.policy_fingerprint}:{frame.get('diagnostic_id', '')}:{statement_id}".encode()).hexdigest()
        fused = trusted_candidate(
            candidate_id=f"fused:sha256:{digest}",
            statement_id=statement_id,
            response=representative.get("response", ""),
            source=representative.get("source", CandidateSource.EXACT),
            features={
                "values": {feature.value: values.get(feature, 0.0) for feature in normalized.get("available", ())},
                "unavailable": tuple(sorted(feature.value for feature in FusionFeature if feature not in available)),
            },
            evidence=retained_evidence,
            scope=representative.get("scope", {}),
            lifecycle=representative.get("lifecycle", LifecycleState.RETIRED),
            provenance={
                **dict(representative.get("provenance", {})),
                "resolver_sources": [source.value for source in sources],
                "resolver_families": list(families),
            },
            diagnostics={"fusion_contribution_count": len(contributions)},
        )
        result = {
            "candidate": fused,
            "contributions": contributions,
            "normalized": normalized,
            "score": score,
            "score_contributions": dict(score_contributions),
            "eligibility": eligibility,
        }
        return result

    def exhausted_decision(
        self,
        frame: dict,
        candidates: tuple[dict, ...],
        evidence: tuple[dict, ...],
        reason: FusionPolicyReason,
        working_memory_bytes: int = 0,
    ) -> dict:
        retained_evidence, evidence_conflicts = dedupe_evidence(evidence, frame.get("scope", {}))
        outcome = ResolutionOutcome.EVIDENCE if retained_evidence else ResolutionOutcome.MISS
        report = {
            "policy_fingerprint": policy_fingerprint(self.policy),
            "input_candidate_count": len(candidates),
            "candidate_count": 0,
            "omitted_candidate_count": 0,
            "top_two_margin": 0.0,
            "top_two_margin_available": False,
            "evidence_conflict_count": evidence_conflicts,
            "budget_exhausted": reason.value,
            "working_memory_bytes": working_memory_bytes,
            "candidates": [],
        }
        reasons = [reason.value]
        if retained_evidence:
            reasons.append(FusionPolicyReason.GRAPH_EVIDENCE_AVAILABLE.value)
        # An exhausted decision is EVIDENCE or MISS, so no candidate is selected.
        result = {
            "outcome": outcome,
            "selected_candidate": empty_candidate(),
            "selected_candidate_available": False,
            "response_candidates": (),
            "evidence": retained_evidence,
            "confidence": 0.0,
            "confidence_available": False,
            "reason_codes": tuple(reasons),
            "report": report,
            "working_memory_bytes": working_memory_bytes,
        }
        return result

    def rerank_fused_candidates(self, fused: tuple, cooperative_check: object = ()) -> dict:
        """Rerank validated bounded groups while retaining their calibrated release scores."""
        # The reranker only reorders its shortlist. Thresholds, the ambiguity
        # margin, and confidence stay on the calibrated fused score, so the
        # reranker cannot turn EVIDENCE into ANSWER by rescaling scores.
        reranked_scores: dict[str, float] = {}
        reranker_report: dict = {
            "applied": False,
            "reason": "not_configured",
            "elapsed_ns": 0,
            "input_bytes": 0,
            "scores": [],
        }
        if isinstance(self.internal_reranker, TransparentLogisticReranker) and self.internal_reranker.enabled:
            reranker_settings = self.internal_reranker.settings
            eligible_shortlist = sorted(
                (value for value in fused if value.get("eligibility", {}).get("score_eligible", False)),
                key=lambda value: (-value.get("score", 0.0), value.get("candidate", {}).get("statement_id", "")),
            )[: reranker_settings.get("shortlist_size", 0)]
            shortlist = tuple(
                {
                    "statement_id": item.get("candidate", {}).get("statement_id", ""),
                    "base_score": item.get("score", 0.0),
                    "features": {
                        str(name): (
                            item.get("score", 0.0)
                            if name == RERANKER_BASE_SCORE_FEATURE
                            else item.get("normalized", {}).get("values", {}).get(FusionFeature(name), 0.0)
                        )
                        for name in RERANKER_FEATURES
                    },
                }
                for item in eligible_shortlist
            )
            # A model, input or numeric failure falls back to the baseline order; cancellation
            # and programming errors propagate.
            try:
                reranker_report = self.internal_reranker.rerank(shortlist, cooperative_check)
            except (RuntimeError, ValueError, ArithmeticError) as err:
                logger.warning("Reranker failed; using the baseline order (%s)", failure_origin(err))
                self.internal_reranker.record_fallback("reranker_exception")
                reranker_report = {
                    "applied": False,
                    "reason": "reranker_exception",
                    "exception_type": type(err).__name__,
                    "elapsed_ns": 0,
                    "input_bytes": 0,
                    "scores": [],
                }
            if reranker_report.get("applied", False):
                score_values = reranker_report.get("scores", [])
                if not isinstance(score_values, list):
                    raise InvalidRequestError("reranker scores must be a list")
                for value in score_values:
                    if not isinstance(value, dict):
                        raise InvalidRequestError("reranker scores must contain mappings")
                    statement_id = value.get("statement_id", "")
                    if not isinstance(statement_id, str) or not statement_id:
                        raise InvalidRequestError("reranker score statement_id must be a non-empty string")
                    reranked_scores[statement_id] = bounded_unit(value.get("score", 0.0))
                updated_fused = []
                for item in fused:
                    item_candidate = item.get("candidate", {})
                    statement_id = item_candidate.get("statement_id", "")
                    if statement_id not in reranked_scores:
                        updated_fused.append(item)
                        continue
                    rerank_score = reranked_scores.get(statement_id, 0.0)
                    updated_candidate = trusted_candidate_with_changes(
                        item_candidate,
                        {
                            "provenance": {
                                **dict(item_candidate.get("provenance", {})),
                                "reranker_implementation": reranker_settings.get("implementation", ""),
                            },
                            "diagnostics": {
                                **dict(item_candidate.get("diagnostics", {})),
                                "fusion_base_score": item.get("score", 0.0),
                                "reranker_score": rerank_score,
                            },
                        },
                    )
                    updated_item = dict(item)
                    updated_item["candidate"] = updated_candidate
                    updated_item["score_contributions"] = dict(item.get("score_contributions", {}))
                    updated_fused.append(updated_item)
                fused = tuple(updated_fused)
        result = {"fused": fused, "reranked_scores": reranked_scores, "reranker_report": reranker_report}
        return result

    def checked_graph_propositions(self, contribution_groups: dict) -> dict[str, bool]:
        checked: dict[str, bool] = {}
        stale_reasons = {
            FusionPolicyReason.AUTHORITATIVE_STATEMENT_MISSING,
            FusionPolicyReason.AUTHORITATIVE_RESPONSE_MISMATCH,
            FusionPolicyReason.ARTIFACT_INELIGIBLE,
            FusionPolicyReason.SUPPORT_REFERENCE_STALE,
        }
        for group_items in contribution_groups.values():
            for contribution_item in group_items:
                cand_item = contribution_item.get("candidate", {})
                cand_prov = cand_item.get("provenance", {})
                cand_producer = cand_prov.get("producer", "")
                if cand_item.get("source", CandidateSource.EXACT) != CandidateSource.UTILITY:
                    continue
                cand_elig = contribution_item.get("eligibility", {})
                cand_reasons = set(cand_elig.get("reason_codes", ()))
                if cand_producer == RELATION_ONE_HOP_PRODUCER:
                    prop_id = cand_item.get("statement_id", "")
                    if prop_id:
                        if cand_elig.get("evidence_eligible", False):
                            checked[prop_id] = True
                        elif cand_reasons & stale_reasons:
                            checked[prop_id] = False
                elif cand_producer == GRAPH_COMPOSITION_PRODUCER:
                    prop_ids = cand_prov.get("proposition_ids", ())
                    if isinstance(prop_ids, tuple):
                        if cand_elig.get("evidence_eligible", False):
                            for prop_id in prop_ids:
                                if isinstance(prop_id, str) and prop_id:
                                    checked[prop_id] = True
                        elif cand_reasons & stale_reasons:
                            for prop_id in prop_ids:
                                if isinstance(prop_id, str) and prop_id:
                                    checked.setdefault(prop_id, False)
        return checked

    def prefetch_candidate_projections(self, ordered: tuple[dict, ...], frame: dict, conflicting_candidate_ids: set[str]) -> None:
        """Pre-load Proposition projections for graph candidates that pass pre-authority structural bounds."""
        authority = self.internal_authority
        if not isinstance(authority, EngramCandidateAuthority):
            return
        if frame.get("required_source_label", "") or frame.get("required_metadata", {}):
            return
        frame_scope = frame.get("scope", {})
        max_labels = MAX_COMPOSITION_HOPS * MAX_COMPOSITION_BRANCHES
        max_propositions = MAX_COMPOSITION_ROWS * MAX_COMPOSITION_BRANCHES
        prefetch_ids: list[str] = []
        for candidate in ordered:
            if (
                candidate.get("source", "") != CandidateSource.UTILITY
                or candidate.get("candidate_id", "") in conflicting_candidate_ids
                or candidate.get("scope", {}) != frame_scope
                or candidate.get("lifecycle", LifecycleState.RETIRED) != LifecycleState.ACTIVE
                or any(reference.get("scope", {}) != frame_scope for reference in candidate.get("evidence", ()))
            ):
                continue
            cand_prov = candidate.get("provenance", {})
            cand_producer = cand_prov.get("producer", "")
            cand_evidence = candidate.get("evidence", ())
            if cand_producer == RELATION_ONE_HOP_PRODUCER:
                statement_id = candidate.get("statement_id", "")
                if (
                    statement_id
                    and set(cand_prov) == RELATION_CANDIDATE_PROVENANCE_FIELDS
                    and len(cand_evidence) == 1
                    and cand_evidence[0].get("kind", "") == EvidenceKind.PROPOSITION
                    and cand_evidence[0].get("evidence_id", "") == statement_id
                ):
                    prefetch_ids.append(statement_id)
            elif cand_producer == GRAPH_COMPOSITION_PRODUCER and set(cand_prov) == COMPOSITION_CANDIDATE_PROVENANCE_FIELDS:
                tuple_values = (
                    cand_prov.get("proposition_ids", ()),
                    cand_prov.get("identity_chain", ()),
                    cand_prov.get("trust_chain", ()),
                    cand_prov.get("predicate_labels", ()),
                    cand_prov.get("terminal_labels", ()),
                    cand_prov.get("terminal_types", ()),
                )
                if not all(isinstance(value, tuple) for value in tuple_values):
                    continue
                proposition_ids, identity_chain, trust_chain, predicate_labels = tuple_values[:4]
                if (
                    not 1 <= len(predicate_labels) <= max_labels
                    or not 1 <= len(proposition_ids) <= max_propositions
                    or not (len(identity_chain) == len(trust_chain) == len(proposition_ids))
                    or len(cand_evidence) != len(proposition_ids)
                    or tuple(reference.get("evidence_id", "") for reference in cand_evidence) != proposition_ids
                ):
                    continue
                if all(
                    isinstance(prop_id, str)
                    and bool(prop_id)
                    and isinstance(identity, tuple)
                    and len(identity) == 3
                    and not isinstance(trust, bool)
                    and isinstance(trust, (int, float))
                    for prop_id, identity, trust in zip(proposition_ids, identity_chain, trust_chain, strict=True)
                ):
                    prefetch_ids.extend(proposition_ids)
        if prefetch_ids:
            authority.current_projections_by_id(tuple(prefetch_ids), assertion_basis_window(frame))

    def decide(
        self,
        frame: dict,
        candidates: tuple[dict, ...],
        evidence: tuple[dict, ...] = (),
        *,
        working_memory_limit: int = 0,
        working_memory_limit_available: bool = False,
        cooperative_check: object = (),
    ) -> dict:
        frame = validate_query_frame(frame)
        memory_limit = fusion_request_memory_limit(
            frame, candidates, evidence, working_memory_limit, working_memory_limit_available, cooperative_check
        )
        control_check = cooperative_check if callable(cooperative_check) else (lambda: False)
        control_check()
        # Evidence is retained even by an exhausted decision, so all of it is
        # validated (the count is already bounded); candidates are copied one at
        # a time against the working-memory allowance. Working memory is counted
        # in the encoded size of each retained value, the unit of the request's
        # budget and of the diagnostic report bound, computed from the native
        # value; equality and ordering use native keys.
        validated_evidence = []
        working_bytes = 0
        for value in evidence:
            control_check()
            reference = validate_evidence_reference(value)
            validated_evidence.append(reference)
            working_bytes += encoded_size(trusted_evidence_reference_to_dict(reference))
        evidence = tuple(validated_evidence)
        keyed_values = []
        for value in candidates:
            control_check()
            if working_bytes > memory_limit:
                break
            candidate = validate_candidate(value)
            payload = trusted_candidate_to_dict(candidate)
            keyed_values.append((candidate, canonical_native_key(payload)))
            working_bytes += encoded_size(payload)
        if working_bytes > memory_limit:
            result = self.exhausted_decision(
                frame,
                candidates,
                evidence,
                FusionPolicyReason.FUSION_MEMORY_EXHAUSTED,
                memory_limit,
            )
            return result
        keyed_candidates = tuple(keyed_values)
        candidates = tuple(candidate for candidate, _ in keyed_candidates)
        candidate_variants: dict[str, set[tuple]] = {}
        for candidate_value, candidate_key in keyed_candidates:
            candidate_variants.setdefault(candidate_value.get("candidate_id", ""), set()).add(candidate_key)
        conflicting_candidate_ids = {candidate_id for candidate_id, variants in candidate_variants.items() if len(variants) > 1}
        # Canonical order: source rank, candidate ID, then the full native record key.
        ordered_keys = sorted(
            keyed_candidates,
            key=lambda item: (
                FUSION_SOURCE_ORDER.get(item[0].get("source", CandidateSource.EXACT), len(FUSION_SOURCE_ORDER)),
                item[0].get("candidate_id", ""),
                item[1],
            ),
        )
        ordered = tuple(candidate for candidate, _ in ordered_keys)
        contribution_groups: dict[str, list[dict]] = {}
        authority = self.internal_authority
        cache_opened = authority.open_turn_cache() if isinstance(authority, EngramCandidateAuthority) else False
        try:
            self.prefetch_candidate_projections(ordered, frame, conflicting_candidate_ids)
            for candidate in ordered:
                control_check()
                normalized = normalize_validated_candidate_features(candidate)
                eligibility = self.individual_eligibility(
                    candidate,
                    frame,
                    normalized,
                    candidate.get("candidate_id", "") in conflicting_candidate_ids,
                )
                normalized = apply_validated_authoritative_features(normalized, eligibility)
                contribution = {"candidate": candidate, "normalized": normalized, "eligibility": eligibility}
                contribution_groups.setdefault(candidate.get("statement_id", ""), []).append(contribution)
                working_bytes += encoded_size(trusted_fusion_contribution_to_dict(contribution))
                if working_bytes > memory_limit:
                    result = self.exhausted_decision(
                        frame,
                        candidates,
                        evidence,
                        FusionPolicyReason.FUSION_MEMORY_EXHAUSTED,
                        memory_limit,
                    )
                    return result
        finally:
            if isinstance(authority, EngramCandidateAuthority):
                authority.close_turn_cache(cache_opened)
        fused_values = []
        for statement_id in sorted(contribution_groups):
            control_check()
            fused_value = self.fuse_group(statement_id, tuple(contribution_groups.get(statement_id, [])), frame)
            fused_values.append(fused_value)
            working_bytes += encoded_size(trusted_fused_candidate_to_dict(fused_value))
            if working_bytes > memory_limit:
                result = self.exhausted_decision(
                    frame,
                    candidates,
                    evidence,
                    FusionPolicyReason.FUSION_MEMORY_EXHAUSTED,
                    memory_limit,
                )
                return result
        fused = tuple(fused_values)
        reranking = self.rerank_fused_candidates(fused, cooperative_check)
        fused = reranking.get("fused", ())
        reranked_scores = reranking.get("reranked_scores", {})
        reranker_report = reranking.get("reranker_report", {})
        ranked = tuple(
            sorted(
                (candidate for candidate in fused if candidate.get("eligibility", {}).get("score_eligible", False)),
                key=lambda item: (
                    item.get("candidate", {}).get("statement_id", "") not in reranked_scores,
                    -reranked_scores.get(item.get("candidate", {}).get("statement_id", ""), 0.0),
                    -item.get("score", 0.0),
                    item.get("candidate", {}).get("statement_id", ""),
                ),
            )
        )
        if ranked:
            margin_available = len(ranked) > 1
            # Compare the leader against its strongest eligible competitor so reranking
            # cannot manufacture a wider margin by placing a weaker fused score second.
            strongest_competitor = max(item.get("score", 0.0) for item in ranked[1:]) if margin_available else 0.0
            margin = max(0.0, ranked[0].get("score", 0.0) - strongest_competitor) if margin_available else 1.0
            top = ranked[0]
            values = dict(top.get("normalized", {}).get("values", {}))
            values[FusionFeature.MARGIN] = margin if margin_available else 0.0
            available = set(top.get("normalized", {}).get("available", ()))
            if margin_available:
                available.add(FusionFeature.MARGIN)
            top_normalized = {"values": values, "available": tuple(feature for feature in FusionFeature if feature in available)}
            top_candidate = trusted_candidate_with_changes(
                top.get("candidate", {}),
                {
                    "features": feature_set(
                        values={feature.value: values.get(feature, 0.0) for feature in available},
                        unavailable=tuple(sorted(feature.value for feature in FusionFeature if feature not in available)),
                    )
                },
            )
            top = {
                "candidate": top_candidate,
                "contributions": top.get("contributions", ()),
                "normalized": top_normalized,
                "score": top.get("score", 0.0),
                "score_contributions": dict(top.get("score_contributions", {})),
                "eligibility": top.get("eligibility", {}),
            }
            ranked = (top, *ranked[1:])
        else:
            margin_available = False
            margin = 0.0
        evidence_threshold = self.policy.get("evidence_threshold", 0.0)
        evidence_candidates = tuple(
            item
            for item in ranked
            if item.get("eligibility", {}).get("evidence_eligible", False) and item.get("score", 0.0) >= evidence_threshold
        )
        reasons: list[str] = []
        selected = empty_candidate()
        confidence = 0.0
        confidence_available = False
        response_candidates: tuple[dict, ...] = ()
        retained_evidence, top_level_evidence_conflicts = dedupe_evidence(evidence, frame.get("scope", {}))
        leader = ranked[0] if ranked else {}
        if (
            leader
            and leader.get("eligibility", {}).get("answer_eligible", False)
            and leader.get("score", 0.0) >= self.policy.get("answer_threshold", 0.0)
        ):
            top = leader
            if margin_available and margin < self.policy.get("ambiguity_margin", 0.0):
                outcome = ResolutionOutcome.EVIDENCE
                response_candidates = tuple(item.get("candidate", {}) for item in evidence_candidates)
                reasons.extend(
                    (
                        FusionPolicyReason.AMBIGUOUS_TOP_CANDIDATES.value,
                        FusionPolicyReason.EVIDENCE_THRESHOLD_MET.value,
                    )
                )
            else:
                outcome = ResolutionOutcome.ANSWER
                selected = top.get("candidate", {})
                response_candidates = (selected,)
                retained_evidence = ()
                confidence = top.get("score", 0.0)
                confidence_available = True
                reasons.append(
                    FusionPolicyReason.ANSWER_EXACT_ELIGIBLE.value
                    if selected.get("source", CandidateSource.UTILITY) == CandidateSource.EXACT
                    else FusionPolicyReason.ANSWER_FUSION_THRESHOLD.value
                )
                reasons.append(
                    FusionPolicyReason.ANSWER_MARGIN_CLEAR.value
                    if margin_available
                    else FusionPolicyReason.ANSWER_NO_RUNNER_UP.value
                )
        elif evidence_candidates or retained_evidence:
            outcome = ResolutionOutcome.EVIDENCE
            response_candidates = tuple(item.get("candidate", {}) for item in evidence_candidates)
            if ranked:
                top = ranked[0]
                reasons.append(
                    FusionPolicyReason.ANSWER_ELIGIBILITY_PREVENTED.value
                    if not top.get("eligibility", {}).get("answer_eligible", False)
                    else FusionPolicyReason.ANSWER_THRESHOLD_NOT_MET.value
                )
            if evidence_candidates:
                reasons.append(FusionPolicyReason.EVIDENCE_THRESHOLD_MET.value)
            if retained_evidence:
                reasons.append(FusionPolicyReason.GRAPH_EVIDENCE_AVAILABLE.value)
        else:
            outcome = ResolutionOutcome.MISS
            reasons.append(
                FusionPolicyReason.NO_ELIGIBLE_CANDIDATES.value
                if not ranked
                else FusionPolicyReason.EVIDENCE_THRESHOLD_NOT_MET.value
            )
        control_check()
        ranked_ids = {candidate.get("candidate", {}).get("statement_id", "") for candidate in ranked}
        report_values = (
            *ranked,
            *(candidate for candidate in fused if candidate.get("candidate", {}).get("statement_id", "") not in ranked_ids),
        )
        visible_report_values = report_values[: self.policy.get("max_report_candidates", 0)]
        candidate_reports = [trusted_fused_candidate_to_report_dict(candidate) for candidate in visible_report_values]

        report = {
            "policy": fusion_policy_to_dict(self.policy),
            "policy_fingerprint": policy_fingerprint(self.policy),
            "input_candidate_count": len(candidates),
            "candidate_count": len(fused),
            "omitted_candidate_count": len(report_values) - len(candidate_reports),
            "top_two_margin": margin,
            "top_two_margin_available": margin_available,
            "evidence_conflict_count": top_level_evidence_conflicts,
            "budget_exhausted": "",
            "reranker": reranker_report,
            "candidates": candidate_reports,
        }
        report_limit = min(MAX_FUSION_REPORT_BYTES, max(512, frame.get("budget", {}).get("max_diagnostic_bytes", 0)))
        while candidate_reports and encoded_size(report) > report_limit:
            candidate_reports.pop()
            report["omitted_candidate_count"] = len(report_values) - len(candidate_reports)
        if encoded_size(report) > report_limit:
            report = {
                "policy_fingerprint": policy_fingerprint(self.policy),
                "input_candidate_count": len(candidates),
                "candidate_count": len(fused),
                "omitted_candidate_count": len(report_values),
                "top_two_margin": margin,
                "top_two_margin_available": margin_available,
                "evidence_conflict_count": top_level_evidence_conflicts,
                "budget_exhausted": "",
                "reranker": {
                    "applied": reranker_report.get("applied", False),
                    "reason": reranker_report.get("reason", ""),
                },
                "candidates": [],
            }
        working_bytes += encoded_size(report)
        if working_bytes > memory_limit:
            result = self.exhausted_decision(
                frame,
                candidates,
                evidence,
                FusionPolicyReason.FUSION_MEMORY_EXHAUSTED,
                memory_limit,
            )
            return result
        checked_propositions = self.checked_graph_propositions(contribution_groups)
        # The decision carries isolated copies of the engine-owned candidates it returns.
        result = {
            "outcome": outcome,
            "selected_candidate": trusted_candidate_with_changes(selected, {}),
            "selected_candidate_available": outcome == ResolutionOutcome.ANSWER,
            "response_candidates": tuple(trusted_candidate_with_changes(candidate, {}) for candidate in response_candidates),
            "evidence": retained_evidence,
            "confidence": confidence,
            "confidence_available": confidence_available,
            "reason_codes": tuple(dict.fromkeys(reasons)),
            "report": report,
            "working_memory_bytes": working_bytes,
            "checked_propositions": checked_propositions,
        }
        return result


def policy_fingerprint(policy: dict) -> str:
    """Return the current policy identity for reports and feedback suppression."""
    data = fusion_policy_to_dict(policy)
    result = canonical_fingerprint(data)
    return result
