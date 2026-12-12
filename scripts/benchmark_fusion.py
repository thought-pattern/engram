"""Reproducible Section 5 fusion latency, scaling, memory, and acceptance benchmark."""

from argparse import ArgumentParser as argparse_ArgumentParser
from datetime import UTC, datetime
from json import dumps as json_dumps
from pathlib import Path
from platform import machine as platform_machine
from statistics import median as statistics_median
from time import perf_counter_ns as time_perf_counter_ns

from engram.constants_artifacts import LifecycleState
from engram.constants_resolution import CandidateSource, EvidenceKind, ResolutionOutcome
from engram.core import Engram
from engram.fusion import CandidateFusionEngine, candidate_eligibility, fusion_policy, fusion_policy_to_dict
from engram.identity import scope_key
from engram.resolution import candidate as resolution_candidate, evidence_reference
from engram.resolution_budget import capture_resolution_budget
from engram.resolution_evidence import feature_set
from engram.resolution_frame import QueryFrameBuilder
from scripts.benchmark_metadata import TracedMemoryScope, benchmark_source_state, recorded_at


def permissive_candidate_authority(candidate: dict, frame: dict) -> dict:
    """Return benchmark-local eligibility for synthetic fusion throughput measurements."""
    del candidate, frame
    result = candidate_eligibility()
    return result


DEFAULT_OUTPUT = Path("eval/results/fusion/benchmark.json")
START_NS = 1_000_000_000
NOW = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)
SCOPE = scope_key(namespace="fusion-benchmark")
BENCHMARK_RESPONSE = "Bounded benchmark response"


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


def measure_fusion(samples: int) -> dict:
    """Run warmed benchmarks and return the evidence artifact."""
    engine = Engram()
    budget = capture_resolution_budget(lambda: START_NS)
    frame = QueryFrameBuilder(engine, lambda: START_NS, lambda: NOW).build(
        "Which benchmark response is supported?",
        SCOPE,
        diagnostic_seed="fusion-benchmark",
        budget=budget,
    )
    fusion = CandidateFusionEngine(authority=permissive_candidate_authority)
    # Content-neutral candidate specifications: (statement_id, source, feature values, evidence).
    # A supported pair is an independent sparse and support-semantic contribution for one statement.
    supported_pairs = {}
    for statement_id, semantic, lexical in (("reinforced", 0.92, 0.95), ("ambiguous-a", 0.92, 0.95), ("ambiguous-b", 0.91, 0.94)):
        support = evidence_reference(f"proposition:{statement_id}", "support_semantic", EvidenceKind.SUPPORT, SCOPE)
        supported_pairs[statement_id] = (
            (statement_id, CandidateSource.SPARSE, {"sparse_score": lexical}, ()),
            (statement_id, CandidateSource.SUPPORT_SEMANTIC, {"semantic_score": semantic, "support_coverage": 1.0}, (support,)),
        )
    scenario_specifications = {
        "exact": ((("exact", CandidateSource.EXACT, {"exact_match": 1.0}, ()),), "ANSWER"),
        "reinforced": (supported_pairs.get("reinforced", ()), "ANSWER"),
        "ambiguous": ((*supported_pairs.get("ambiguous-a", ()), *supported_pairs.get("ambiguous-b", ())), "EVIDENCE"),
        "unsupported": (
            (
                ("unsupported", CandidateSource.SPARSE, {"sparse_score": 0.98}, ()),
                ("unsupported", CandidateSource.STANDALONE_SEMANTIC, {"semantic_score": 0.98}, ()),
            ),
            "EVIDENCE",
        ),
        "noise": ((("noise", CandidateSource.SPARSE, {"sparse_score": 0.2}, ()),), "MISS"),
        "empty": ((), "MISS"),
    }
    scenarios = {}
    for name, (specifications, expected) in scenario_specifications.items():
        values = tuple(
            resolution_candidate(
                candidate_id=f"candidate:{source.value}:{statement_id}",
                statement_id=statement_id,
                response=BENCHMARK_RESPONSE,
                source=source,
                features=feature_set(values=features),
                evidence=evidence,
                scope=SCOPE,
                lifecycle=LifecycleState.ACTIVE,
            )
            for statement_id, source, features, evidence in specifications
        )
        scenarios[name] = (values, expected)
    reinforced = scenarios.get("reinforced", ((), ""))[0]
    acceptance = []
    for name, (values, expected) in scenarios.items():
        acceptance.append(
            {
                "scenario": name,
                "expected": expected,
                "outcome": fusion.decide(frame, values).get("outcome", ResolutionOutcome.MISS).value,
            }
        )
    scaling = {}
    for count, selected_samples in ((1, samples), (10, samples), (100, max(20, samples // 2)), (1_000, max(10, samples // 10))):
        values = tuple(
            resolution_candidate(
                candidate_id=f"candidate:{CandidateSource.SPARSE.value}:noise-{index:04d}",
                statement_id=f"noise-{index:04d}",
                response=BENCHMARK_RESPONSE,
                source=CandidateSource.SPARSE,
                features=feature_set(values={"sparse_score": 0.1 + index % 20 / 100}),
                evidence=(),
                scope=SCOPE,
                lifecycle=LifecycleState.ACTIVE,
            )
            for index in range(count)
        )
        scaling[str(count)] = {
            "samples": selected_samples,
            **measure(lambda values=values: fusion.decide(frame, values), selected_samples),
        }
    with TracedMemoryScope() as memory_scope:
        peak_values = tuple(
            resolution_candidate(
                candidate_id=f"candidate:{CandidateSource.SPARSE.value}:memory-{index:04d}",
                statement_id=f"memory-{index:04d}",
                response=BENCHMARK_RESPONSE,
                source=CandidateSource.SPARSE,
                features=feature_set(values={"sparse_score": 0.2}),
                evidence=(),
                scope=SCOPE,
                lifecycle=LifecycleState.ACTIVE,
            )
            for index in range(1_000)
        )
        peak_decision = fusion.decide(frame, peak_values)
        _, peak_bytes = memory_scope.read()
    reinforced_latency = measure(lambda: fusion.decide(frame, reinforced), samples)
    peak_report = peak_decision.get("report", {})
    peak_completed = isinstance(peak_report, dict) and peak_report.get("budget_exhausted", "") == ""
    gates = {
        "thousand_candidates_peak_under_64_mib": peak_completed and peak_bytes < 67_108_864,
        "thousand_candidates_estimate_within_frame_budget": (
            peak_completed
            and peak_decision.get("working_memory_bytes", 0) <= frame.get("budget", {}).get("max_working_memory_bytes", 0)
        ),
        "acceptance_scenarios_correct": all(value.get("outcome", "") == value.get("expected", "") for value in acceptance),
    }
    result = {
        "benchmark_id": "fusion-benchmark",
        "recorded_at": recorded_at(),
        "source": benchmark_source_state(),
        "environment": {"machine": platform_machine()},
        "policy": fusion_policy_to_dict(fusion_policy()),
        "policy_provenance": {
            "selection": "hand_authored_conservative_unfitted",
            "unit_or_conformance_fixtures_used_for_parameter_selection": False,
            "empirical_calibration_owner": "release qualification",
            "fixture_authority": "explicit_permissive_conformance_only",
        },
        "reinforced_pair": reinforced_latency,
        "timing_assessment": "reported observations; no pass/fail threshold",
        "acceptance": acceptance,
        "scaling": scaling,
        "thousand_candidates_peak_bytes": peak_bytes,
        "thousand_candidates_fusion_estimated_bytes": peak_decision.get("working_memory_bytes", 0),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    return result


def main() -> int:
    """Run the benchmark and optionally write its JSON artifact."""
    parser = argparse_ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    if args.samples < 10:
        parser.error("--samples must be at least 10")
    result = measure_fusion(args.samples)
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
