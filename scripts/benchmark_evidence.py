"""Reproducible Section 7 evidence codec, package, normalization, and orchestration benchmark."""

from argparse import ArgumentParser as argparse_ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256 as hashlib_sha256
from json import dumps as json_dumps
from pathlib import Path
from platform import machine as platform_machine
from statistics import median as statistics_median
from time import perf_counter_ns as time_perf_counter_ns

from engram.constants_resolution import CostClass, ResolutionOutcome, ResolverState
from engram.coordination import AtomicMutationCoordinator
from engram.core import Engram
from engram.evidence import (
    canonicalize_proposition_evidence,
    evaluate_evidence_usefulness,
    evidence_usefulness_policy,
    evidence_usefulness_policy_to_dict,
)
from engram.identity import scope_key
from engram.repository import tier_admission_policy
from engram.resolution import resolution_result_to_dict, resolver_result
from engram.resolution_accounting import ResolutionAccountingFinalizer
from engram.resolution_budget import budget_consumption_to_dict, capture_resolution_budget, resolution_budget
from engram.resolution_evidence import (
    canonical_proposition_references,
    feature_set,
    proposition_evidence_record,
    proposition_evidence_record_from_dict,
    proposition_evidence_record_to_dict,
    proposition_trust_inputs,
    proposition_validity_inputs,
)
from engram.resolution_frame import QueryFrameBuilder
from engram.resolution_orchestrator import ResolutionOrchestrator
from engram.resolution_package import build_evidence_package, evidence_package_from_dict, evidence_package_to_dict
from engram.resolution_sizing import encoded_size
from engram.resolver_execution import ResolverExecutor
from engram.resolver_plan import ResolverRegistry
from engram.responses import AcceptedResponseService
from scripts.benchmark_metadata import TracedMemoryScope, benchmark_source_state, recorded_at

DEFAULT_OUTPUT = Path("eval/results/evidence/benchmark.json")
START_NS = 1_000_000_000
NOW = datetime(2026, 8, 16, 16, 0, tzinfo=UTC)
SCOPE = scope_key(namespace="section7-benchmark")


def percentile(values: list[float], fraction: float) -> float:
    """Return a deterministic nearest-rank percentile."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * fraction + 0.999999) - 1))
    result = ordered[index]
    return result


def measure(operation, samples: int) -> dict[str, float]:
    """Measure one warmed operation in milliseconds."""
    operation()
    values = []
    for _ in range(samples):
        started = time_perf_counter_ns()
        operation()
        values.append((time_perf_counter_ns() - started) / 1_000_000)
    result = {
        "p50_ms": statistics_median(values),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "max_ms": max(values),
    }
    return result


# Benchmark double of the resolver protocol: it accepts the frame and budget every resolver receives and uses neither.
class SyntheticResolver:
    """Bounded synthetic resolver used only by the offline benchmark."""

    cost_class = next(iter(resolution_budget().get("allowed_cost_classes", tuple(CostClass))))

    def __init__(self, name: str, result: dict, *, fail: bool = False) -> None:
        self.name = name
        self.internal_result = result
        self.internal_fail = fail

    def available(self, unused_frame: dict) -> bool:
        result = True
        return result

    def resolve(self, unused_frame: dict, unused_budget: dict, cooperative_check=()) -> dict:
        if cooperative_check:
            cooperative_check()
        if self.internal_fail:
            raise RuntimeError("synthetic dependency failure")
        result = self.internal_result
        return result


def measure_evidence(samples: int) -> dict:
    """Run warmed engineering benchmarks and return a bounded evidence artifact."""
    # One thousand content-neutral, currently eligible synthetic records.
    synthetic_records = []
    for index in range(1_000):
        proposition_id = f"proposition-benchmark-{index:04d}"
        synthetic_records.append(
            proposition_evidence_record(
                proposition_id=proposition_id,
                source_resolver="structured_graph",
                source_contributions=("structured_graph",),
                features=feature_set(
                    values={"canonical_completeness": 1.0, "structured_match": 1.0},
                    unavailable=("semantic_similarity", "source_agreement", "supplied_trust"),
                ),
                canonical_references=canonical_proposition_references(
                    f"entity:subject-{index:04d}",
                    "predicate:benchmark",
                    f"entity:object-{index:04d}",
                ),
                validity=proposition_validity_inputs(
                    "2026-08-16T16:00:00Z",
                    True,
                    True,
                    True,
                ),
                trust=proposition_trust_inputs(),
                scope=SCOPE,
                path=(proposition_id,),
                selection_reasons=("canonical_complete", "public", "structured_match"),
            )
        )
    records = tuple(synthetic_records)
    ten_records = records[:10]
    policy = evidence_usefulness_policy()
    encoded_record = proposition_evidence_record_to_dict(records[0])

    codec = measure(lambda: proposition_evidence_record_to_dict(proposition_evidence_record_from_dict(encoded_record)), samples)
    package = measure(
        lambda: evidence_package_from_dict(evidence_package_to_dict(build_evidence_package(ten_records))),
        samples,
    )
    normalization_samples = max(10, samples // 5)
    normalization = measure(
        lambda: canonicalize_proposition_evidence(records),
        normalization_samples,
    )
    usefulness = measure(
        lambda: tuple(evaluate_evidence_usefulness(policy, value) for value in records),
        normalization_samples,
    )

    canonical_forward = canonicalize_proposition_evidence(records)
    canonical_reverse = canonicalize_proposition_evidence(tuple(reversed(records)))
    canonical_digest = hashlib_sha256(
        json_dumps(
            [proposition_evidence_record_to_dict(value) for value in canonical_forward],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    reverse_digest = hashlib_sha256(
        json_dumps(
            [proposition_evidence_record_to_dict(value) for value in canonical_reverse],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    with TracedMemoryScope() as memory_scope:
        memory_result = canonicalize_proposition_evidence(records)
        memory_package = build_evidence_package(memory_result, max_records=10)
        _, peak_bytes = memory_scope.read()

    engine = Engram()
    budget = capture_resolution_budget(lambda: START_NS)
    frame = QueryFrameBuilder(engine, lambda: START_NS, lambda: NOW).build(
        "Which benchmark Propositions are useful?",
        SCOPE,
        diagnostic_seed="section7-evidence-benchmark",
        budget=budget,
    )
    successful = SyntheticResolver(
        "structured_graph",
        resolver_result(
            "structured_graph",
            ResolverState.COMPLETED,
            proposition_evidence=ten_records,
        ),
    )
    failed = SyntheticResolver(
        "support_semantic",
        resolver_result("support_semantic", ResolverState.COMPLETED),
        fail=True,
    )
    registry = ResolverRegistry((successful, failed))
    executor = ResolverExecutor(lambda: START_NS)
    coordinator = AtomicMutationCoordinator(engine.response_repository, engine.mutation_receipts)
    response_service = AcceptedResponseService(coordinator, tier_admission_policy(engine.config.get("capacity", 1)))
    finalizer = ResolutionAccountingFinalizer(engine, response_service, max_requests=max(1_000, samples + 2))
    orchestrator = ResolutionOrchestrator(registry, executor, finalizer)
    request_number = 0

    def resolve_partial_failure():
        nonlocal request_number
        request_number += 1
        result = orchestrator.resolve(frame, f"section7-benchmark-{request_number}")
        return result

    orchestration = measure(resolve_partial_failure, samples)
    partial_result, partial_finalization = resolve_partial_failure()
    package_value = build_evidence_package(ten_records)
    package_bytes = encoded_size(evidence_package_to_dict(package_value))
    all_included = all(evaluate_evidence_usefulness(policy, value).get("included", False) for value in records)
    gates = {
        "thousand_record_peak_under_64_mib": peak_bytes < 67_108_864,
        "package_within_64_kib": package_bytes <= 65_536,
        "package_retains_ten_records": package_value.get("retained_count", 0) == 10,
        "normalization_is_order_independent": canonical_digest == reverse_digest,
        "frozen_policy_includes_qualified_synthetic_records": all_included,
        "partial_failure_returns_evidence": partial_result.get("outcome", ResolutionOutcome.MISS) == ResolutionOutcome.EVIDENCE,
        "partial_failure_is_visible": any(
            value.get("state", ResolverState.COMPLETED) == ResolverState.FAILED
            for value in partial_result.get("resolver_results", [])
        ),
        "partial_failure_contains_full_records_only_in_package": (
            partial_result.get("evidence_package", {}).get("retained_count", 0) == 10
            and all(not value.get("proposition_evidence", ()) for value in partial_result.get("resolver_results", []))
        ),
        "proposition_only_has_no_response_accounting": (
            isinstance(partial_finalization, dict)
            and {
                "candidate_statement_ids",
                "accepted_statement_id",
                "candidacy_applied",
                "success_applied",
            }.issubset(partial_finalization)
            and partial_finalization.get("candidate_statement_ids", ("missing",)) == ()
            and partial_finalization.get("accepted_statement_id", "missing") == ""
            and partial_finalization.get("candidacy_applied", True) is False
            and partial_finalization.get("success_applied", True) is False
        ),
        "complete_output_accounting_is_exact": (
            partial_result.get("budget", {}).get("output_bytes", 0) == encoded_size(resolution_result_to_dict(partial_result))
        ),
        "working_memory_within_frame_budget": (
            partial_result.get("budget", {}).get("working_memory_bytes", 0)
            <= frame.get("budget", {}).get("max_working_memory_bytes", 0)
        ),
    }
    result = {
        "benchmark_id": "section7-evidence-benchmark",
        "recorded_at": recorded_at(),
        "source": benchmark_source_state(),
        "environment": {"machine": platform_machine()},
        "policy": evidence_usefulness_policy_to_dict(policy),
        "policy_provenance": {
            "selection": "hand_authored_conservative_unfitted",
            "unit_conformance_or_benchmark_data_used_for_parameter_selection": False,
            "empirical_calibration_owner": "release qualification",
        },
        "samples": samples,
        "normalization_samples": normalization_samples,
        "record_codec": codec,
        "ten_record_package": package,
        "thousand_record_normalization": normalization,
        "thousand_record_policy": usefulness,
        "partial_failure_orchestration": orchestration,
        "timing_assessment": "reported observations; no pass/fail threshold",
        "thousand_record_peak_bytes": peak_bytes,
        "thousand_record_normalized_count": len(memory_result),
        "ten_record_package_bytes": package_bytes,
        "ten_record_package_retained": memory_package.get("retained_count", 0),
        "ten_record_package_omitted_from_thousand": memory_package.get("omitted_count", 0),
        "canonical_digest": canonical_digest,
        "partial_failure_outcome": partial_result.get("outcome", ResolutionOutcome.MISS).value,
        "partial_failure_resolver_states": [
            value.get("state", ResolverState.COMPLETED).value for value in partial_result.get("resolver_results", [])
        ],
        "partial_failure_budget": budget_consumption_to_dict(partial_result.get("budget", {})),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    return result


def main() -> int:
    """Run the benchmark and optionally write its JSON artifact."""
    parser = argparse_ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    if args.samples < 10:
        parser.error("--samples must be at least 10")
    result = measure_evidence(args.samples)
    text = json_dumps(result, indent=2, sort_keys=True) + "\n"
    if args.stdout:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(args.output)
    result = 0 if result.get("all_gates_passed", False) else 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
