"""Compare Section 12 sparse engines and measure artifact-local retrieval."""

from argparse import ArgumentParser as argparse_ArgumentParser
from collections import Counter
from json import dumps as json_dumps, loads as json_loads
from math import log as math_log
from pathlib import Path
from sqlite3 import connect as sqlite3_connect
from statistics import median as statistics_median
from time import perf_counter_ns as time_perf_counter_ns

from engram.artifacts import validate_cached_response_artifact
from engram.config import sparse_config
from engram.constants_artifacts import INITIAL_ARTIFACT_STATISTICS, LifecycleState, Tier
from engram.identity import extract_standalone_identity, retrieval_representation, scope_key
from engram.sparse import SparseIndex, search_sparse_artifacts, sparse_document_from_artifact, sparse_tokens
from scripts.benchmark_metadata import TracedMemoryScope, benchmark_source_state, recorded_at

DEFAULT_OUTPUT = Path("eval/results/sparse/benchmark.json")
SCALE_DOCUMENTS = 10_000
SCALE_QUERY_SAMPLES = 200
# Every benchmark document becomes an active static accepted response with these fixed
# fields; artifact validation copies them, so the shared values stay read-only.
ACCEPTED_RESPONSE_FIELDS = {
    "generation": 1,
    "tier": Tier.STATIC,
    "lifecycle": LifecycleState.ACTIVE,
    "support_references": (),
    "valid_from": "",
    "valid_from_available": False,
    "valid_until": "",
    "valid_until_available": False,
    "superseded_by": "",
    "provenance": {"source_label": "section12:benchmark", "caller_id": "engineering", "accepted_at": "2026-08-21T00:00:00Z"},
    "statistics": INITIAL_ARTIFACT_STATISTICS,
    "metadata": {},
}
# Every corpus, query and gate field the benchmark reads; a corpus lacking one is refused.
# The scale gates are read only when the scale profile runs.
CORPUS_FIELDS = {"documents", "queries", "gates", "namespace", "evaluation_role", "provenance"}
QUERY_FIELDS = {"case_id", "family", "query", "expected_statement_id"}
RELEVANCE_GATE_FIELDS = {"minimum_positive_top1_recall", "minimum_positive_recall_at_5", "maximum_negative_candidate_rate"}
SCALE_GATE_FIELDS = {"maximum_scale_request_local_query_p95_ms", "maximum_scale_peak_memory_bytes"}


def internal_percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    result = ordered[index]
    return result


def internal_measure(operation: object, samples: int) -> dict:
    """Time ``operation``, a native sparse search, counting refused searches instead of timing them."""
    if not callable(operation):
        raise ValueError("benchmark operation must be callable")
    durations = []
    incomplete = Counter()
    for _ in range(samples):
        started = time_perf_counter_ns()
        outcome = operation()
        elapsed = (time_perf_counter_ns() - started) / 1_000_000
        if not isinstance(outcome, dict):
            raise ValueError("benchmark operation must return a sparse search mapping")
        if outcome.get("complete", False):
            durations.append(elapsed)
        else:
            incomplete[outcome.get("reason", "")] += 1
    if not durations:
        raise ValueError(f"no sparse benchmark sample completed: {dict(incomplete)}")
    result = {
        "samples": len(durations),
        "incomplete_samples": sum(incomplete.values()),
        "incomplete_reasons": dict(sorted(incomplete.items())),
        "minimum_ms": min(durations),
        "p50_ms": statistics_median(durations),
        "p95_ms": internal_percentile(durations, 0.95),
        "p99_ms": internal_percentile(durations, 0.99),
        "maximum_ms": max(durations),
    }
    return result


def internal_load(path: Path) -> dict:
    decoded = json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("sparse benchmark corpus must be an object")
    if not isinstance(decoded.get("documents", ()), list) or not isinstance(decoded.get("queries", ()), list):
        raise ValueError("sparse benchmark corpus must contain document and query arrays")
    if not isinstance(decoded.get("gates", ()), dict):
        raise ValueError("sparse benchmark corpus must contain gates")
    missing_fields = sorted(CORPUS_FIELDS - set(decoded))
    if missing_fields:
        raise ValueError(f"sparse benchmark corpus is missing fields: {', '.join(missing_fields)}")
    return decoded


def internal_unfielded_bm25(artifacts: tuple[dict, ...]) -> object:
    """Build an unfielded BM25 baseline search callable over benchmark artifacts."""
    documents = {}
    for artifact in artifacts:
        retrieval = artifact.get("retrieval", {})
        texts = (retrieval.get("canonical", ""), *retrieval.get("aliases", ()))
        documents[artifact.get("statement_id", "")] = tuple(token for text in texts for token in sparse_tokens(text))
    frequencies = {statement_id: Counter(tokens) for statement_id, tokens in documents.items()}
    document_frequencies = Counter()
    for tokens in documents.values():
        document_frequencies.update(set(tokens))
    average_length = sum(len(tokens) for tokens in documents.values()) / max(1, len(documents))

    def search(text: str, limit: int) -> dict:
        query = tuple(dict.fromkeys(sparse_tokens(text)))
        scored = []
        for statement_id, term_frequencies in frequencies.items():
            score = 0.0
            for token in query:
                frequency = term_frequencies.get(token, 0)
                if not frequency:
                    continue
                df = document_frequencies.get(token, 0)
                inverse = math_log(1.0 + (len(documents) - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.2 * (0.25 + 0.75 * len(documents.get(statement_id, ())) / average_length)
                score += inverse * frequency * 2.2 / denominator
            if score:
                scored.append((statement_id, score))
        scored.sort(key=lambda value: (-value[1], value[0]))
        result = {"complete": True, "reason": "", "ranking": scored[:limit]}
        return result

    return search


class SqliteFtsIndex:
    """SQLite FTS5 comparison engine over an in-memory index of the benchmark artifacts.

    The index owns its connection from construction until ``close``.
    """

    def __init__(self, artifacts: tuple[dict, ...]) -> None:
        self.connection = sqlite3_connect(":memory:")
        self.connection.execute("CREATE VIRTUAL TABLE sparse_documents USING fts5(statement_id UNINDEXED, content)")
        for artifact in artifacts:
            document = sparse_document_from_artifact(artifact)
            content = " ".join(text for values in document.get("fields", {}).values() for text in values)
            self.connection.execute(
                "INSERT INTO sparse_documents(statement_id, content) VALUES (?, ?)", (artifact.get("statement_id", ""), content)
            )
        self.connection.commit()
        page_size = int(self.connection.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(self.connection.execute("PRAGMA page_count").fetchone()[0])
        self.page_bytes = page_size * page_count

    def search(self, text: str, limit: int) -> dict:
        """Query the in-memory FTS5 table and return ranked statement scores."""
        tokens = tuple(dict.fromkeys(sparse_tokens(text)))
        if not tokens:
            result = {"complete": True, "reason": "", "ranking": []}
            return result
        expression = " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens)
        rows = self.connection.execute(
            "SELECT statement_id, bm25(sparse_documents) FROM sparse_documents "
            "WHERE sparse_documents MATCH ? ORDER BY bm25(sparse_documents), statement_id LIMIT ?",
            (expression, limit),
        ).fetchall()
        result = {"complete": True, "reason": "", "ranking": [(str(statement_id), -float(score)) for statement_id, score in rows]}
        return result

    def close(self) -> None:
        self.connection.close()


def sparse_ranking(artifacts: tuple[dict, ...], text: str, limit: int, scope: dict, settings: dict, index: object) -> dict:
    """Search through the selected sparse owner and return its ranking with its completion state.

    A ``SparseIndex`` measures the retained index that production requests use;
    an empty ``index`` selects the full per-request rebuild, the independent
    reference the index must agree with. The native completion state and
    refusal reason are kept, so a refused search is never scored as a miss.
    Artifacts were validated when constructed, as the repository validates
    them before production searches, so both routes search them as trusted.
    """
    native = search_sparse_artifacts(
        artifacts,
        text,
        scope,
        settings,
        limit=limit,
        max_working_memory_bytes=64 * 1024 * 1024,
        trusted_artifacts=True,
        index=index,
    )
    result = {
        "complete": native.get("complete", False),
        "reason": native.get("reason", ""),
        "ranking": [(match.get("statement_id", ""), match.get("score", 0.0)) for match in native.get("matches", ())],
    }
    return result


def internal_relevance(
    name: str,
    search: object,
    queries: list[object],
) -> dict:
    """Score one sparse engine's recall, MRR, and negative candidate rate over queries."""
    if not callable(search):
        raise ValueError("sparse benchmark search must be callable")
    positive = 0
    top_one = 0
    top_five = 0
    reciprocal_rank = 0.0
    negatives = 0
    completed_negatives = 0
    negative_candidates = 0
    incomplete = Counter()
    # Each family's tallies are a Counter, so every field starts at zero on first use.
    family = {}
    cases = []
    for raw in queries:
        if not isinstance(raw, dict) or not QUERY_FIELDS.issubset(raw):
            raise ValueError(f"sparse query cases must be objects with {', '.join(sorted(QUERY_FIELDS))}")
        expected = str(raw.get("expected_statement_id", ""))
        outcome = search(str(raw.get("query", "")), 5)
        if not isinstance(outcome, dict) or not isinstance(outcome.get("ranking", ()), list):
            raise ValueError("sparse benchmark search must return a result object with a ranking list")
        complete = outcome.get("complete", False)
        reason = outcome.get("reason", "")
        ids = [statement_id for statement_id, internal_score in outcome.get("ranking", [])]
        rank = ids.index(expected) + 1 if expected in ids else 0
        group = str(raw.get("family", ""))
        group_counts = family.setdefault(group, Counter())
        if not complete:
            incomplete[reason] += 1
            group_counts["incomplete"] += 1
        if expected:
            # A refused positive has no ranking and counts as a miss.
            positive += 1
            top_one += rank == 1
            top_five += rank > 0
            reciprocal_rank += 1.0 / rank if rank else 0.0
            group_counts["positive"] += 1
            group_counts["top_one"] += rank == 1
            group_counts["top_five"] += rank > 0
        else:
            negatives += 1
            group_counts["negative"] += 1
            # Only a completed search can show a clean negative; a refusal is
            # counted as incomplete rather than as a case without candidates.
            if complete:
                completed_negatives += 1
                negative_candidates += bool(ids)
                group_counts["negative_candidate"] += bool(ids)
        cases.append(
            {
                "case_id": raw.get("case_id", ""),
                "family": group,
                "expected_statement_id": expected,
                "complete": complete,
                "reason": reason,
                "rank": rank,
                "top_statement_ids": ids,
            }
        )
    if positive < 1 or negatives < 1:
        raise ValueError("sparse benchmark corpus requires at least one positive query and one negative control")
    result = {
        "engine": name,
        "positive_cases": positive,
        "top1_recall": top_one / positive,
        "recall_at_5": top_five / positive,
        "mean_reciprocal_rank": reciprocal_rank / positive,
        "negative_cases": negatives,
        "completed_negative_cases": completed_negatives,
        # With no completed negative case the rate takes its failing maximum.
        "negative_candidate_rate": negative_candidates / completed_negatives if completed_negatives else 1.0,
        "incomplete_cases": sum(incomplete.values()),
        "incomplete_reasons": dict(sorted(incomplete.items())),
        "families": {key: dict(value) for key, value in sorted(family.items())},
        "cases": cases,
    }
    return result


def internal_latency(
    search: object,
    queries: list[object],
    repeats: int,
) -> dict:
    """Measure one sparse engine's query latency percentiles across repeated passes."""
    if not callable(search):
        raise ValueError("sparse benchmark search must be callable")
    samples = []
    incomplete = Counter()
    for _ in range(repeats):
        for raw in queries:
            if not isinstance(raw, dict):
                continue
            started = time_perf_counter_ns()
            outcome = search(str(raw.get("query", "")), 5)
            elapsed = (time_perf_counter_ns() - started) / 1_000_000
            if not isinstance(outcome, dict):
                raise ValueError("sparse benchmark search must return a sparse search mapping")
            if outcome.get("complete", False):
                samples.append(elapsed)
            else:
                incomplete[outcome.get("reason", "")] += 1
    if not samples:
        raise ValueError(f"no sparse benchmark sample completed: {dict(incomplete)}")
    result = {
        "samples": len(samples),
        "incomplete_samples": sum(incomplete.values()),
        "incomplete_reasons": dict(sorted(incomplete.items())),
        "p50_ms": statistics_median(samples),
        "p95_ms": internal_percentile(samples, 0.95),
        "p99_ms": internal_percentile(samples, 0.99),
        "maximum_ms": max(samples),
    }
    return result


def scale_profile() -> dict:
    """Measure the retained sparse index at scale in two phases.

    The cold build is the first search on an empty index, which indexes every
    artifact; steady queries then read only their own postings. Timing and
    traced memory use separate indexes so tracing does not distort latency.
    """
    settings = sparse_config(enabled=True)
    selected_scope = scope_key(namespace="section12-scale")
    # Synthetic troubleshooting responses, each with one distinct service and error code.
    accepted = []
    for index in range(SCALE_DOCUMENTS):
        request = f"Troubleshoot service_{index:05d} ERR_SCALE_{index:05d} version v{index % 20}.4.1"
        accepted.append(
            validate_cached_response_artifact(
                {
                    **ACCEPTED_RESPONSE_FIELDS,
                    "statement_id": f"scale-{index:05d}",
                    "response": f"Scale response {index}",
                    "query_identity": extract_standalone_identity(request, selected_scope),
                    "retrieval": retrieval_representation(request, (f"service_{index:05d} scale failure",)),
                    "scope": selected_scope,
                }
            )
        )
    artifacts = tuple(accepted)
    sequence = [0]

    def query(index: SparseIndex) -> dict:
        position = sequence[0] % SCALE_DOCUMENTS
        sequence[0] += 1
        result = search_sparse_artifacts(
            artifacts,
            f"service_{position:05d} ERR_SCALE_{position:05d}",
            selected_scope,
            settings,
            limit=10,
            max_working_memory_bytes=64 * 1024 * 1024,
            trusted_artifacts=True,
            index=index,
        )
        return result

    timed_index = SparseIndex()
    cold_build = internal_measure(lambda: query(timed_index), 1)
    steady_query = internal_measure(lambda: query(timed_index), SCALE_QUERY_SAMPLES)
    traced_index = SparseIndex()
    with TracedMemoryScope() as cold_scope:
        cold_outcome = query(traced_index)
        cold_current_bytes, cold_peak_bytes = cold_scope.read()
    with TracedMemoryScope() as steady_scope:
        steady_outcome = query(traced_index)
        query_current_bytes, query_peak_bytes = steady_scope.read()
    memory_complete = cold_outcome.get("complete", False) and steady_outcome.get("complete", False)
    result = {
        "documents": SCALE_DOCUMENTS,
        "indexed_cold_build": cold_build,
        "indexed_query": steady_query,
        "memory": {
            "complete": memory_complete,
            "cold_build": {"current_bytes": cold_current_bytes, "peak_bytes": cold_peak_bytes},
            "query": {"current_bytes": query_current_bytes, "peak_bytes": query_peak_bytes},
            "peak_bytes": max(cold_peak_bytes, query_peak_bytes),
        },
        "repository_storage_bytes": 0,
    }
    return result


def benchmark(corpus_path: Path, repeats: int = 50, include_scale: bool = True) -> dict:
    """Run sparse retrieval relevance, latency, and optional scale benchmarks."""
    if repeats < 20:
        raise ValueError("sparse benchmark requires at least 20 relevance repeats")
    corpus = internal_load(corpus_path)
    documents = corpus.get("documents", [])
    queries = corpus.get("queries", [])
    gates = corpus.get("gates", {})
    if not isinstance(documents, list) or not isinstance(queries, list) or not isinstance(gates, dict):
        raise ValueError("sparse benchmark corpus fields are malformed")
    required_gates = (RELEVANCE_GATE_FIELDS | SCALE_GATE_FIELDS) if include_scale else RELEVANCE_GATE_FIELDS
    missing_gates = sorted(required_gates - set(gates))
    if missing_gates:
        raise ValueError(f"sparse benchmark corpus is missing gates: {', '.join(missing_gates)}")
    selected_scope = scope_key(namespace=str(corpus.get("namespace", "")))
    # Each corpus document becomes one accepted response in the corpus namespace.
    if not documents:
        raise ValueError("sparse benchmark corpus documents must not be empty")
    accepted = []
    for raw in documents:
        if not isinstance(raw, dict):
            raise ValueError("sparse benchmark corpus documents must be objects")
        request = str(raw.get("request", ""))
        aliases_value = raw.get("aliases", [])
        if not isinstance(aliases_value, list):
            raise ValueError("sparse document aliases must be an array")
        accepted.append(
            validate_cached_response_artifact(
                {
                    **ACCEPTED_RESPONSE_FIELDS,
                    "statement_id": str(raw.get("statement_id", "")),
                    "response": str(raw.get("response", "")),
                    "query_identity": extract_standalone_identity(request, selected_scope),
                    "retrieval": retrieval_representation(request, tuple(str(value) for value in aliases_value)),
                    "scope": selected_scope,
                }
            )
        )
    artifacts = tuple(accepted)

    build_latencies = {}
    started = time_perf_counter_ns()
    bm25 = internal_unfielded_bm25(artifacts)
    build_latencies["unfielded_bm25"] = (time_perf_counter_ns() - started) / 1_000_000
    started = time_perf_counter_ns()
    fts5 = SqliteFtsIndex(artifacts)
    build_latencies["sqlite_fts5"] = (time_perf_counter_ns() - started) / 1_000_000
    settings = sparse_config(enabled=True)
    retained_index = SparseIndex()
    # The selected engine's build is the cold first search on its empty index;
    # the rebuild reference builds every structure inside each search.
    cold_case = queries[0] if queries and isinstance(queries[0], dict) else {}
    cold_text = str(cold_case.get("query", ""))
    cold_build = internal_measure(lambda: sparse_ranking(artifacts, cold_text, 5, selected_scope, settings, retained_index), 1)
    build_latencies["fielded_bm25"] = cold_build.get("p50_ms", 0.0)
    build_latencies["fielded_bm25_rebuild"] = 0.0

    searches = {
        "unfielded_bm25": bm25,
        "sqlite_fts5": fts5.search,
        "fielded_bm25": lambda text, limit: sparse_ranking(artifacts, text, limit, selected_scope, settings, retained_index),
        "fielded_bm25_rebuild": lambda text, limit: sparse_ranking(artifacts, text, limit, selected_scope, settings, ()),
    }
    try:
        relevance = {name: internal_relevance(name, search, queries) for name, search in searches.items()}
        latency = {name: internal_latency(search, queries, repeats) for name, search in searches.items()}
    finally:
        fts5.close()
    scale = scale_profile() if include_scale else {}
    selected_relevance = relevance.get("fielded_bm25", {})
    selected_latency = latency.get("fielded_bm25", {})
    reference_cases = relevance.get("fielded_bm25_rebuild", {}).get("cases", [])
    verdicts = {
        "selected_cases_complete": selected_relevance.get("incomplete_cases", 0) == 0,
        "selected_latency_complete": (
            cold_build.get("incomplete_samples", 0) == 0
            and selected_latency.get("incomplete_samples", 0) == 0
            and selected_latency.get("samples", 0) == repeats * len(queries)
        ),
        "indexed_matches_rebuild": selected_relevance.get("cases", []) == reference_cases,
        "positive_top1_recall": selected_relevance.get("top1_recall", 0.0) >= float(gates.get("minimum_positive_top1_recall", 0.0)),
        "positive_recall_at_5": selected_relevance.get("recall_at_5", 0.0) >= float(gates.get("minimum_positive_recall_at_5", 0.0)),
        "negative_candidate_rate": selected_relevance.get("negative_candidate_rate", 1.0)
        <= float(gates.get("maximum_negative_candidate_rate", 0.0)),
    }
    if include_scale:
        scale_cold_build = scale.get("indexed_cold_build", {})
        scale_query = scale.get("indexed_query", {})
        scale_memory = scale.get("memory", {})
        verdicts.update(
            {
                "scale_queries_complete": not scale_cold_build.get("incomplete_samples", 0)
                and not scale_query.get("incomplete_samples", 0)
                and scale_memory.get("complete", False),
                "scale_request_local_query_p95": scale_query.get("p95_ms", 0.0)
                <= float(gates.get("maximum_scale_request_local_query_p95_ms", 0.0)),
                "scale_peak_memory": scale_memory.get("peak_bytes", 0) <= int(gates.get("maximum_scale_peak_memory_bytes", 0)),
            }
        )
    result = {
        "created_at": recorded_at(),
        "source_state": benchmark_source_state(),
        "corpus": {
            "path": corpus_path.as_posix(),
            "evaluation_role": corpus.get("evaluation_role", ""),
            "provenance": corpus.get("provenance", {}),
            "documents": len(artifacts),
            "queries": len(queries),
        },
        "decision": {
            "selected": "fielded_bm25",
            "rationale": "deterministic request-local CPU operation with explicit field and technical signals",
        },
        "engines": {
            "unfielded_bm25": {"license": "benchmark implementation in Engram project", "portability": "Python runtime"},
            "sqlite_fts5": {
                "license": "SQLite public domain; Python sqlite3 standard library binding",
                "portability": "requires a Python SQLite build with FTS5 enabled",
                "in_memory_page_bytes": fts5.page_bytes,
            },
            "fielded_bm25": {
                "license": "Engram project code",
                "portability": "Python runtime; no service or extension dependency",
                "measured_owner": "retained SparseIndex",
            },
            "fielded_bm25_rebuild": {
                "license": "Engram project code",
                "portability": "Python runtime; no service or extension dependency",
                "measured_owner": "full per-request rebuild; independent reference for the retained index",
            },
        },
        "build_latency_ms": build_latencies,
        "relevance": relevance,
        "latency": latency,
        "scale": scale,
        "gates": gates,
        "verdicts": verdicts,
        "passed": all(verdicts.values()),
        "release_authority": "sparse capability evidence only; release qualification remains separate",
    }
    return result


def main() -> int:
    parser = argparse_ArgumentParser(description=__doc__)
    # The tree carries no Section 12 corpus, so the input is always named explicitly.
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--skip-scale", action="store_true")
    args = parser.parse_args()
    report = benchmark(args.corpus, args.repeats, include_scale=not args.skip_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    passed = report.get("passed", False)
    print(
        json_dumps(
            {
                "passed": passed,
                "verdicts": report.get("verdicts", {}),
                "selected_relevance": report.get("relevance", {}).get("fielded_bm25", {}),
            },
            default=str,
        )
    )
    result = 0 if passed else 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
