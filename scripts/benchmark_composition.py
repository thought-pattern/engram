"""Evaluate the frozen Section 10 algebra corpus and report observed durations."""

from argparse import ArgumentParser as argparse_ArgumentParser
from datetime import UTC, datetime
from json import dumps as json_dumps, loads as json_loads
from pathlib import Path
from statistics import median as statistics_median
from time import perf_counter_ns as time_perf_counter_ns

from engram.composition import composition_plan, composition_step, execute_composition_plan
from engram.constants_graph import PropositionProjectionQuery
from engram.constants_relation import ExpectedObjectType, GraphCompositionOperator
from engram.core import Engram
from engram.evidence import PropositionEligibilityEvaluator
from engram.graph import proposition_projection, relation_proposition_projection_from_graph_row
from engram.identity import scope_key
from engram.resolution_frame import QueryFrameBuilder
from scripts.benchmark_metadata import benchmark_source_state

NOW = datetime(2026, 8, 20, 16, 0, tzinfo=UTC)
AGGREGATES = {
    GraphCompositionOperator.COUNT,
    GraphCompositionOperator.MIN,
    GraphCompositionOperator.MAX,
    GraphCompositionOperator.ORDER,
}


def positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_expected_measurement(name: str, expected_value: object, observed_value: object) -> None:
    """Require exact runtime types so Python's bool/int equality cannot mask malformed expectations."""
    if type(expected_value) is not type(observed_value):
        raise ValueError(f"composition corpus expected {name} has invalid type")
    if isinstance(expected_value, list):
        if name in {"complete_proposition_paths", "partial_proposition_paths"}:
            if not all(isinstance(path, list) and all(type(item) is str for item in path) for path in expected_value):
                raise ValueError(f"composition corpus expected {name} must be a list of string lists")
        elif not all(type(item) is str for item in expected_value):
            raise ValueError(f"composition corpus expected {name} must be a string list")


def internal_percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    result = ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction)))]
    return result


def internal_relation(raw: list[object]):
    """Build one validated relation projection from a seven-string corpus entry."""
    if len(raw) != 7 or not all(isinstance(value, str) for value in raw):
        raise ValueError("composition corpus Propositions must be seven-string lists")
    proposition_id, subject_id, predicate_id, object_id, label, object_type, cardinality = raw
    result = relation_proposition_projection_from_graph_row(
        {
            "proposition_id": proposition_id,
            "subject_entity_id": subject_id,
            "predicate_id": predicate_id,
            "object_entity_id": object_id,
            "polarity": "positive",
            "modality_family": "none",
            "modality_operator": "none",
            "argument_count": 2,
            "qualification_count": 0,
            "context_count": 0,
            "applicability_count": 0,
            "invalidated_at": "",
            "invalidated_at_available": False,
            "system_from": "2020-01-01T00:00:00Z",
            "system_from_available": True,
            "system_to": "",
            "system_to_available": False,
            "valid_from": "",
            "valid_from_available": False,
            "valid_to": "",
            "valid_to_available": False,
            "predicate_canonical": True,
            "trust_category": "source_supplied",
            "trust_category_available": True,
            "supplied_trust": 0.8,
            "supplied_trust_available": True,
            "structured_match": 1.0,
            "structured_match_available": True,
            "semantic_similarity": 0.0,
            "semantic_similarity_available": False,
            "object_label": label,
            "object_type": object_type,
            "predicate_cardinality": cardinality,
        }
    )
    return result


def internal_branches(case: dict[str, object]) -> list[list[list[str]]]:
    """Validate and normalize the branch predicate declarations for one case."""
    # Field presence selects the declaration: an absent "branches" field selects
    # the one declared "predicates" branch, and a supplied "branches" value,
    # including null or an empty list, is validated as supplied.
    if "branches" in case:
        raw = case.get("branches", [])
    elif "predicates" in case:
        raw = [case.get("predicates", [])]
    else:
        raw = []
    if not isinstance(raw, list) or not raw:
        raise ValueError("composition corpus case must declare branches or predicates")
    result = []
    for branch in raw:
        if not isinstance(branch, list) or not branch:
            raise ValueError("composition corpus branches must be non-empty lists")
        predicates = []
        for predicate in branch:
            if not isinstance(predicate, list) or len(predicate) != 3 or not all(isinstance(value, str) for value in predicate):
                raise ValueError("composition corpus predicates must be three-string lists")
            predicates.append(predicate)
        result.append(predicates)
    return result


def internal_plan(case: dict[str, object]):
    """Build one bounded composition plan from a benchmark case declaration."""
    operator = GraphCompositionOperator(str(case.get("operator", "")))
    branches = internal_branches(case)
    candidate_limit = positive_integer(case.get("max_candidates", 4), "max_candidates")
    steps = []
    for branch_index, predicates in enumerate(branches):
        prior_binding = "$root"
        for hop, (predicate_id, label, object_type) in enumerate(predicates):
            output_binding = "$result" if hop == len(predicates) - 1 else f"$b{branch_index}h{hop + 1}"
            steps.append(
                composition_step(
                    branch_index,
                    hop,
                    prior_binding,
                    "entity:root" if hop == 0 else "",
                    predicate_id,
                    label,
                    output_binding,
                    ExpectedObjectType(object_type),
                    candidate_limit,
                )
            )
            prior_binding = output_binding
    result = composition_plan(
        operator,
        "entity:root",
        "Root",
        tuple(steps),
        "$result",
        aggregation_inputs=("$result",) if operator in AGGREGATES else (),
        max_rows=positive_integer(case.get("max_rows", 64), "max_rows"),
        max_branches=len(branches),
        max_candidates_per_step=candidate_limit,
    )
    return result


def run_case(case: dict[str, object], frame, evaluator: PropositionEligibilityEvaluator) -> dict[str, object]:
    """Execute one composition benchmark case and compare observed against expected results."""
    started = time_perf_counter_ns()
    plan = internal_plan(case)
    raw_propositions = case.get("propositions", [])
    if "propositions" not in case or not isinstance(raw_propositions, list):
        raise ValueError("composition corpus propositions must be a list")
    propositions = tuple(internal_relation(value) for value in raw_propositions if isinstance(value, list))
    if len(propositions) != len(raw_propositions):
        raise ValueError("composition corpus Proposition entries must be lists")
    rows = {}
    current = {}
    for item in propositions:
        projection = item.get("projection", {})
        rows.setdefault((projection.get("subject_entity_id", ""), projection.get("predicate_id", "")), []).append(item)
        # Revalidation reads the same Proposition back as its current by-id projection.
        current_values = dict(projection)
        current_values.update(
            {
                "projection_id": PropositionProjectionQuery.BY_ID,
                "structured_match": 0.0,
                "structured_match_available": False,
                "semantic_similarity": 0.0,
                "semantic_similarity_available": False,
                "vector_index_id": "",
                "vector_index_id_available": False,
            }
        )
        current[projection.get("proposition_id", "")] = proposition_projection(**current_values)
    raw_failures = case.get("fail_queries", [])
    if not isinstance(raw_failures, list) or not all(isinstance(value, str) for value in raw_failures):
        raise ValueError("composition corpus fail_queries must be a string list")
    failures = set(raw_failures)

    def query(subject_id: str, predicate_id: str, limit: int):
        if f"{subject_id}|{predicate_id}" in failures:
            raise RuntimeError("injected dependency failure")
        result = rows.get((subject_id, predicate_id), [])[:limit]
        return result

    execution = execute_composition_plan(
        plan,
        query,
        lambda projection: evaluator.evaluate(projection, frame),
        lambda projection: evaluator.revalidate(
            projection,
            frame,
            lambda proposition_id, basis_window: (current.get(proposition_id, {}),),
        ),
    )
    elapsed_ms = (time_perf_counter_ns() - started) / 1_000_000
    complete_paths = execution.get("complete_paths", ())
    partial_paths = execution.get("partial_paths", ())
    graph_rows = execution.get("graph_rows", 0)
    observed = {
        "direct": execution.get("direct_result", False),
        "truth_available": execution.get("truth_available", False),
        "truth": execution.get("truth_value", False),
        "aggregate": execution.get("aggregate_value", ""),
        "terminal_ids": list(execution.get("terminal_entity_ids", ())),
        "complete_paths": len(complete_paths),
        "partial_paths": len(partial_paths),
        "truncated": execution.get("truncated", False),
        "reasons": [reason.value for reason in execution.get("reasons", ())],
        "graph_rows": graph_rows,
        "complete_proposition_paths": [
            [entry.get("proposition", {}).get("projection", {}).get("proposition_id", "") for entry in path]
            for path in complete_paths
        ],
        "partial_proposition_paths": [
            [entry.get("proposition", {}).get("projection", {}).get("proposition_id", "") for entry in path]
            for path in partial_paths
        ],
    }
    raw_expected = case.get("expected", {})
    if not isinstance(raw_expected, dict) or not all(isinstance(name, str) for name in raw_expected):
        raise ValueError("composition corpus expected value must be a string-keyed object")
    expected = raw_expected
    expected_reasons = expected.get("reasons", [])
    if (
        "reasons" not in expected
        or not isinstance(expected_reasons, list)
        or not all(isinstance(reason, str) for reason in expected_reasons)
    ):
        raise ValueError("composition corpus expected reasons must be a string list")
    unknown_expected = sorted(name for name in expected if name != "reasons" and name not in observed)
    if unknown_expected:
        raise ValueError(f"composition corpus expected unknown measurement(s): {', '.join(unknown_expected)}")
    for name, value in expected.items():
        if name != "reasons":
            validate_expected_measurement(name, value, observed.get(name, False))
    comparable = {name: observed.get(name, False) for name in expected if name != "reasons"}
    reasons_match = set(expected_reasons).issubset(observed.get("reasons", []))
    passed = comparable == {name: value for name, value in expected.items() if name != "reasons"} and reasons_match
    max_rows = plan.get("max_rows", 0)
    bounded = (
        1 <= plan.get("max_hops", 0) <= 2
        and 1 <= max_rows <= 64
        and 1 <= plan.get("max_branches", 0) <= 4
        and 1 <= plan.get("max_candidates_per_step", 0) <= 8
        and 1 <= plan.get("max_path_propositions", 0) <= 2
        and graph_rows <= max_rows
    )
    useful_evidence = execution.get("direct_result", False) or bool(complete_paths or partial_paths)
    result = {
        "id": case.get("id", ""),
        "passed": passed,
        "bounded": bounded,
        "useful_evidence": useful_evidence,
        "elapsed_ms": elapsed_ms,
        "expected": expected,
        "observed": observed,
    }
    return result


def run(corpus_path: Path) -> dict[str, object]:
    """Run all development and held-out cases in the composition benchmark corpus."""
    corpus = json_loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(corpus, dict) or "name" not in corpus:
        raise ValueError("composition corpus must be an object with a name")
    frame = QueryFrameBuilder(Engram(), lambda: 1, lambda: NOW).build(
        "What is connected to the root?",
        scope_key(namespace="public"),
    )
    evaluator = PropositionEligibilityEvaluator()
    results = []
    for split in ("development", "held_out"):
        raw_cases = corpus.get(split, [])
        if split not in corpus or not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f"composition corpus {split} split must be a non-empty list")
        for raw_case in raw_cases:
            if not isinstance(raw_case, dict):
                raise ValueError("composition corpus cases must be objects")
            case = run_case(raw_case, frame, evaluator)
            case["split"] = split
            results.append(case)
    durations = [float(case.get("elapsed_ms", 0.0)) for case in results]
    held_out = [case for case in results if case.get("split", "") == "held_out"]
    abstentions = [case for case in results if not case.get("observed", {}).get("direct", False)]
    result = {
        "corpus": corpus.get("name", ""),
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source": benchmark_source_state(),
        "passed": all(case.get("passed", False) and case.get("bounded", False) for case in results),
        "case_count": len(results),
        "passed_count": sum(case.get("passed", False) for case in results),
        "held_out_accuracy": sum(case.get("passed", False) for case in held_out) / len(held_out),
        "zero_unbounded_execution": all(case.get("bounded", False) for case in results),
        "useful_evidence_on_abstention": all(case.get("useful_evidence", False) for case in abstentions),
        "duration_ms": {
            "median": statistics_median(durations),
            "p95": internal_percentile(durations, 0.95),
            "maximum": max(durations),
            "timing_gate": False,
        },
        "cases": results,
    }
    return result


def main() -> None:
    parser = argparse_ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("eval/section10-composition.json"))
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = run(arguments.corpus)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json_dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json_dumps(report, sort_keys=True))
    if not report.get("passed", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
