"""Small policy-driven rollout controls for unified resolution."""

from collections import Counter

from engram.config import rollout_config
from engram.constants import EMPTY_METADATA, RolloutMode
from engram.constants_evidence import EvidencePackageTruncationReason
from engram.constants_resolution import ResolutionOutcome
from engram.errors import InvalidRequestError
from engram.resolution import (
    empty_candidate,
    resolution_result_with_changes,
    trusted_candidate_to_dict,
    trusted_evidence_reference_to_dict,
    trusted_resolution_result_to_dict,
    trusted_resolver_result_to_dict,
    validate_resolution_result,
)
from engram.resolution_budget import (
    budget_consumption_to_dict,
    budget_consumption_with_changes,
    resolution_budget,
    validate_resolution_budget,
)
from engram.resolution_evidence import trusted_proposition_evidence_record_to_dict
from engram.resolution_package import empty_evidence_package, evidence_package_payload
from engram.resolution_sizing import encoded_size


def select_rollout(config: dict, namespace: str) -> dict:
    """Select the exact namespace override or the configured default."""
    policy = config.get("rollout", {}) or rollout_config()
    if not isinstance(policy, dict):
        raise InvalidRequestError("rollout policy must be an object")
    namespaces = policy.get("namespaces", {})
    if not isinstance(namespaces, dict):
        raise InvalidRequestError("rollout namespaces must be an object")
    result = {
        "mode": namespaces.get(namespace, policy.get("default_mode", RolloutMode.DISABLED)),
        "namespace_override": namespace in namespaces,
    }
    return result


def rollout_status(config: dict) -> dict:
    """Return fixed-cardinality rollout state without namespace labels."""
    policy = config.get("rollout", {}) or rollout_config()
    if not isinstance(policy, dict):
        raise InvalidRequestError("rollout policy must be an object")
    namespaces = policy.get("namespaces", {})
    default_mode = policy.get("default_mode", RolloutMode.DISABLED)
    if not isinstance(namespaces, dict) or not isinstance(default_mode, RolloutMode):
        raise InvalidRequestError("rollout policy fields are invalid")
    counts = Counter(namespaces.values())
    result = {
        "default_mode": default_mode.value,
        "namespace_override_count": len(namespaces),
        "namespace_modes": {mode.value: counts.get(mode, 0) for mode in RolloutMode},
    }
    return result


def prefix_sums(values: list[int]) -> list[int]:
    """Return leading cumulative sums ``[0, v0, v0+v1, ...]`` for O(1) slice totals."""
    sums = [0]
    running = 0
    for value in values:
        running += value
        sums.append(running)
    return sums


def settle_budget_projection(
    base_budget: dict,
    limits: dict,
    *,
    shell_bytes: int,
    resolver_diag_bytes: int,
    frame_diag_bytes: int,
    evidence_count: int,
    raw_ref_bytes: int,
    package_bytes: int,
    output_truncated: bool,
    diagnostic_exhausted: bool,
) -> tuple[dict, int]:
    """Settle only the 12-field budget mapping in O(1) without re-validating collections."""
    max_diagnostic_bytes = limits.get("max_diagnostic_bytes", 0)
    max_working_memory_bytes = limits.get("max_working_memory_bytes", 0)
    max_evidence_bytes = limits.get("max_evidence_bytes", 0)
    budget = base_budget
    total_diag = resolver_diag_bytes + frame_diag_bytes
    for _ in range(8):
        size = shell_bytes + package_bytes + encoded_size(budget_consumption_to_dict(budget))
        exhausted = set(budget.get("exhausted_dimensions", ()))
        if output_truncated:
            exhausted.add("output_bytes")
        if diagnostic_exhausted or total_diag > max_diagnostic_bytes:
            exhausted.add("diagnostic_bytes")
        if size > max_working_memory_bytes:
            exhausted.add("working_memory_bytes")
        consumption = budget_consumption_with_changes(
            budget,
            {
                "evidence": evidence_count,
                "evidence_bytes": (
                    min(max_evidence_bytes, budget.get("evidence_bytes", 0), raw_ref_bytes + package_bytes)
                    if output_truncated
                    else budget.get("evidence_bytes", 0)
                ),
                "output_bytes": size,
                "diagnostic_bytes": min(max_diagnostic_bytes, total_diag),
                "working_memory_bytes": min(max_working_memory_bytes, max(budget.get("working_memory_bytes", 0), size)),
                "exhausted_dimensions": tuple(sorted(exhausted)),
            },
        )
        if consumption == budget:
            result = (budget, size)
            return result
        budget = consumption
    raise InvalidRequestError("rollout budget accounting did not converge")


def settle_rollout_budget(
    updated: dict,
    limits: dict,
    *,
    output_truncated: bool,
    diagnostic_exhausted: bool,
) -> dict:
    """Converge output, diagnostic, working-memory, and evidence consumption after rollout edits."""
    package = updated.get("evidence_package", {})
    package_available = updated.get("evidence_package_available", False)
    package_payload = evidence_package_payload(package)
    package_full_bytes = encoded_size(package_payload)
    package_measured_bytes = package_full_bytes if package_available else 0
    frame_diag = updated.get("frame_diagnostics", {})
    frame_diag_bytes = encoded_size(frame_diag) if frame_diag else 0
    resolver_diag_bytes = sum(
        item.get("consumption", {}).get("diagnostic_bytes", 0) for item in updated.get("resolver_results", ())
    )
    raw_ref_bytes = sum(encoded_size(ref) for ref in updated.get("evidence", ()))
    evidence_count = len(updated.get("evidence", ())) + (package.get("retained_count", 0) if package_available else 0)
    wire = trusted_resolution_result_to_dict(updated)
    wire["budget"] = {}
    wire["evidence_package"] = {}
    shell_bytes = encoded_size(wire) - 4 + (0 if package_available else package_full_bytes)
    settled_budget, _ = settle_budget_projection(
        updated.get("budget", {}),
        limits,
        shell_bytes=shell_bytes,
        resolver_diag_bytes=resolver_diag_bytes,
        frame_diag_bytes=frame_diag_bytes,
        evidence_count=evidence_count,
        raw_ref_bytes=raw_ref_bytes,
        package_bytes=package_measured_bytes,
        output_truncated=output_truncated,
        diagnostic_exhausted=diagnostic_exhausted,
    )
    if settled_budget == updated.get("budget", {}):
        return updated
    result = resolution_result_with_changes(updated, {"budget": settled_budget})
    return result


def fit_rollout_output(updated: dict, limits: dict, *, diagnostic_exhausted: bool) -> dict:
    """Trim a rollout-adjusted ResolutionResult in O(N) item sizing and O(log N) budget probes."""
    max_output_bytes = limits.get("max_output_bytes", 0)
    settled = settle_rollout_budget(updated, limits, output_truncated=False, diagnostic_exhausted=diagnostic_exhausted)
    if encoded_size(trusted_resolution_result_to_dict(settled)) <= max_output_bytes:
        return settled

    reasons = tuple(dict.fromkeys((*settled.get("reason_codes", ()), "output_truncated")))
    frame_diag = dict(settled.get("frame_diagnostics", {}))
    frame_diag.pop("rollout", ())
    if frame_diag:
        compact_diag: dict = {"output_truncated": True}
        if "diagnostic_id" in frame_diag:
            compact_diag["diagnostic_id"] = frame_diag.get("diagnostic_id", "")
        max_diag = limits.get("max_diagnostic_bytes", 0)
        frame_diag = compact_diag if encoded_size(compact_diag) <= max_diag else {}

    resolver_items = settled.get("resolver_results", ())
    pkg = settled.get("evidence_package", {})
    pkg_available = settled.get("evidence_package_available", False)
    pkg_records = pkg.get("records", ())
    evidence_items = settled.get("evidence", ())
    candidate_items = settled.get("response_candidates", ())

    resolver_sizes = [encoded_size(trusted_resolver_result_to_dict(item)) for item in resolver_items]
    resolver_prefix = prefix_sums(resolver_sizes)
    resolver_diag_prefix = prefix_sums([item.get("consumption", {}).get("diagnostic_bytes", 0) for item in resolver_items])
    record_sizes = [encoded_size(trusted_proposition_evidence_record_to_dict(item)) for item in pkg_records]
    record_prefix = prefix_sums(record_sizes)
    wire_ref_sizes = [encoded_size(trusted_evidence_reference_to_dict(item)) for item in evidence_items]
    wire_ref_prefix = prefix_sums(wire_ref_sizes)
    raw_ref_sizes = [encoded_size(item) for item in evidence_items]
    raw_ref_prefix = prefix_sums(raw_ref_sizes)
    cand_sizes = [encoded_size(trusted_candidate_to_dict(item)) for item in candidate_items]
    cand_prefix = prefix_sums(cand_sizes)

    base_wire = trusted_resolution_result_to_dict(settled)
    base_wire["reason_codes"] = list(reasons)
    base_wire["frame_diagnostics"] = frame_diag
    base_wire["resolver_results"] = []
    base_wire["evidence"] = []
    base_wire["response_candidates"] = []
    base_wire["budget"] = {}
    base_wire["evidence_package"] = {}
    empty_shell_bytes = encoded_size(base_wire) - 4
    frame_diag_bytes = encoded_size(frame_diag) if frame_diag else 0
    base_budget = settled.get("budget", {})
    truncated_pkg_reasons = tuple(
        sorted(
            {*pkg.get("truncation_reasons", ()), EvidencePackageTruncationReason.SERIALIZED_SIZE_LIMIT},
            key=lambda item: item.value,
        )
    )
    empty_pkg_bytes = encoded_size(evidence_package_payload(empty_evidence_package()))

    def probe_state(r_keep: int, p_keep: int, e_keep: int, c_keep: int) -> tuple[dict, int]:
        r_extra = (resolver_prefix[r_keep] + r_keep - 1) if r_keep else 0
        e_extra = (wire_ref_prefix[e_keep] + e_keep - 1) if e_keep else 0
        c_extra = (cand_prefix[c_keep] + c_keep - 1) if c_keep else 0
        if not pkg_available:
            pkg_wire_bytes = empty_pkg_bytes
            pkg_measured_bytes = 0
            retained_pkg_count = 0
        elif p_keep == len(pkg_records):
            pkg_meta = {
                "records": [],
                "retained_count": pkg.get("retained_count", 0),
                "omitted_count": pkg.get("omitted_count", 0),
                "truncated": pkg.get("truncated", False),
                "truncation_reasons": [reason.value for reason in pkg.get("truncation_reasons", ())],
            }
            p_extra = (record_prefix[p_keep] + p_keep - 1) if p_keep else 0
            pkg_wire_bytes = encoded_size(pkg_meta) + p_extra
            pkg_measured_bytes = pkg_wire_bytes
            retained_pkg_count = pkg.get("retained_count", 0)
        else:
            omitted = pkg.get("omitted_count", 0) + (len(pkg_records) - p_keep)
            pkg_meta = {
                "records": [],
                "retained_count": p_keep,
                "omitted_count": omitted,
                "truncated": True,
                "truncation_reasons": [reason.value for reason in truncated_pkg_reasons],
            }
            p_extra = (record_prefix[p_keep] + p_keep - 1) if p_keep else 0
            pkg_wire_bytes = encoded_size(pkg_meta) + p_extra
            pkg_measured_bytes = pkg_wire_bytes
            retained_pkg_count = p_keep
        shell_bytes = empty_shell_bytes + r_extra + e_extra + c_extra + (0 if pkg_available else pkg_wire_bytes)
        settled_pair = settle_budget_projection(
            base_budget,
            limits,
            shell_bytes=shell_bytes,
            resolver_diag_bytes=resolver_diag_prefix[r_keep],
            frame_diag_bytes=frame_diag_bytes,
            evidence_count=e_keep + retained_pkg_count,
            raw_ref_bytes=raw_ref_prefix[e_keep],
            package_bytes=pkg_measured_bytes,
            output_truncated=True,
            diagnostic_exhausted=diagnostic_exhausted,
        )
        return settled_pair

    def search_keep(count: int, measure_at) -> int:
        _, full_size = measure_at(count)
        if full_size <= max_output_bytes or count == 0:
            return count
        _, zero_size = measure_at(0)
        if zero_size > max_output_bytes:
            return 0
        low = 0
        high = count - 1
        best = 0
        while low <= high:
            mid = (low + high) // 2
            _, mid_size = measure_at(mid)
            if mid_size <= max_output_bytes:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best

    r_keep = len(resolver_items)
    p_keep = len(pkg_records)
    e_keep = len(evidence_items)
    c_keep = len(candidate_items)
    r_keep = search_keep(r_keep, lambda keep: probe_state(keep, p_keep, e_keep, c_keep))
    p_keep = search_keep(p_keep, lambda keep: probe_state(r_keep, keep, e_keep, c_keep))
    e_keep = search_keep(e_keep, lambda keep: probe_state(r_keep, p_keep, keep, c_keep))
    c_keep = search_keep(c_keep, lambda keep: probe_state(r_keep, p_keep, e_keep, keep))

    next_pkg = pkg
    if p_keep < len(pkg_records):
        next_records = pkg_records[:p_keep]
        next_pkg = {
            "records": next_records,
            "retained_count": len(next_records),
            "omitted_count": pkg.get("omitted_count", 0) + (len(pkg_records) - p_keep),
            "truncated": True,
            "truncation_reasons": truncated_pkg_reasons,
        }
    final_outcome = settled.get("outcome", ResolutionOutcome.MISS)
    final_reasons = reasons
    if final_outcome == ResolutionOutcome.EVIDENCE and not (c_keep or e_keep or p_keep):
        final_outcome = ResolutionOutcome.MISS
        final_reasons = tuple(dict.fromkeys((*reasons, "no_usable_output_after_truncation")))
    final_budget, _ = probe_state(r_keep, p_keep, e_keep, c_keep)
    trimmed = resolution_result_with_changes(
        settled,
        {
            "outcome": final_outcome,
            "reason_codes": final_reasons,
            "frame_diagnostics": frame_diag,
            "resolver_results": resolver_items[:r_keep],
            "evidence_package": next_pkg,
            "evidence": evidence_items[:e_keep],
            "response_candidates": candidate_items[:c_keep],
            "budget": final_budget,
        },
    )
    result = settle_rollout_budget(trimmed, limits, output_truncated=True, diagnostic_exhausted=diagnostic_exhausted)
    if encoded_size(trusted_resolution_result_to_dict(result)) <= max_output_bytes:
        return result
    if result.get("frame_diagnostics", {}):
        trimmed = resolution_result_with_changes(result, {"frame_diagnostics": {}})
        result = settle_rollout_budget(trimmed, limits, output_truncated=True, diagnostic_exhausted=diagnostic_exhausted)
        if encoded_size(trusted_resolution_result_to_dict(result)) <= max_output_bytes:
            return result
    current_reasons = list(result.get("reason_codes", ()))
    mandatory_reasons = [
        code
        for code in current_reasons
        if code.startswith("rollout_") or code in {"output_truncated", "no_usable_output_after_truncation"}
    ]
    optional_reasons = [code for code in current_reasons if code not in mandatory_reasons]
    low = 0
    high = len(optional_reasons)
    best_result = result
    while low <= high:
        mid = (low + high) // 2
        candidate_reasons = tuple(dict.fromkeys((*optional_reasons[:mid], *mandatory_reasons)))
        candidate_trimmed = resolution_result_with_changes(result, {"reason_codes": candidate_reasons})
        candidate_settled = settle_rollout_budget(
            candidate_trimmed,
            limits,
            output_truncated=True,
            diagnostic_exhausted=diagnostic_exhausted,
        )
        if encoded_size(trusted_resolution_result_to_dict(candidate_settled)) <= max_output_bytes:
            best_result = candidate_settled
            low = mid + 1
        else:
            high = mid - 1
    if encoded_size(trusted_resolution_result_to_dict(best_result)) <= max_output_bytes:
        return best_result
    fallback_reasons = ("output_truncated",)
    candidate_trimmed = resolution_result_with_changes(result, {"reason_codes": fallback_reasons})
    result = settle_rollout_budget(
        candidate_trimmed,
        limits,
        output_truncated=True,
        diagnostic_exhausted=diagnostic_exhausted,
    )
    return result


def apply_rollout(result: dict, selection: dict, budget_limits: dict = EMPTY_METADATA) -> dict:
    """Apply output visibility for a selected rollout mode within the caller's budget."""
    current = validate_resolution_result(result)
    limits = validate_resolution_budget(budget_limits) if budget_limits else resolution_budget()
    mode = selection.get("mode", RolloutMode.DISABLED)
    if not isinstance(mode, RolloutMode):
        raise InvalidRequestError("rollout selection mode is invalid")
    if mode == RolloutMode.REGULATED_DIRECT_ANSWER:
        return current

    reason = f"rollout_{mode.value}"
    diagnostics: dict[str, object] = {
        "mode": mode.value,
        "namespace_override": selection.get("namespace_override", False),
    }
    reasons = tuple(dict.fromkeys((*current.get("reason_codes", ()), reason)))
    changes: dict = {
        "reason_codes": reasons,
    }
    if mode in {RolloutMode.DISABLED, RolloutMode.SHADOW}:
        observed_outcome = current.get("outcome", ResolutionOutcome.MISS).value
        observed_candidate_count = len(current.get("response_candidates", ()))
        diagnostics["observed_outcome"] = observed_outcome
        diagnostics["observed_candidate_count"] = observed_candidate_count
        if mode == RolloutMode.SHADOW:
            diagnostics["shadow_outcome"] = observed_outcome
            diagnostics["shadow_candidate_count"] = observed_candidate_count
        changes.update(
            {
                "outcome": ResolutionOutcome.MISS,
                "selected_candidate": empty_candidate(),
                "selected_candidate_available": False,
                "response_candidates": (),
                "evidence": (),
                "confidence": 0.0,
                "confidence_available": False,
                "resolver_results": (),
                "evidence_package_available": False,
                "evidence_package": empty_evidence_package(),
            }
        )
    elif current.get("outcome", ResolutionOutcome.MISS) == ResolutionOutcome.ANSWER:
        changes.update(
            {
                "outcome": ResolutionOutcome.EVIDENCE,
                "selected_candidate": empty_candidate(),
                "selected_candidate_available": False,
                "response_candidates": (current.get("selected_candidate", empty_candidate()),),
                "confidence": 0.0,
                "confidence_available": False,
            }
        )

    retained_resolvers = changes.get("resolver_results", current.get("resolver_results", ()))
    resolver_diag_bytes = sum(item.get("consumption", {}).get("diagnostic_bytes", 0) for item in retained_resolvers)
    candidate_frame_diag = {**current.get("frame_diagnostics", {}), "rollout": diagnostics}
    diagnostic_exhausted = resolver_diag_bytes + encoded_size(candidate_frame_diag) > limits.get("max_diagnostic_bytes", 0)
    if not diagnostic_exhausted:
        changes["frame_diagnostics"] = candidate_frame_diag

    updated = resolution_result_with_changes(current, changes)
    fitted = fit_rollout_output(updated, limits, diagnostic_exhausted=diagnostic_exhausted)
    return fitted
