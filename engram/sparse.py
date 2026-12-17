"""Request-local fielded sparse retrieval over accepted-response artifacts."""

from collections import Counter
from math import log as math_log
from re import IGNORECASE, UNICODE, compile as re_compile
from threading import Lock as threading_Lock
from unicodedata import normalize as unicodedata_normalize

from engram.artifacts import validate_cached_response_artifact
from engram.config import sparse_config
from engram.constants import (
    DEFAULT_STOPWORDS,
)
from engram.constants_artifacts import LifecycleState
from engram.errors import InvalidRequestError
from engram.identity import validate_scope_key
from engram.resources import estimate_working_bytes

MAX_SPARSE_FIELD_TEXTS = 65
MAX_SPARSE_TOKENS_PER_FIELD = 2_048
MAX_SPARSE_TECHNICAL_IDENTIFIERS = 256
MAX_SPARSE_TOKEN_BYTES = 256
MAX_SPARSE_RESULTS = 1_000
SPARSE_DESCRIPTOR_WORKING_BYTES = 192
SPARSE_IDENTIFIER_WORKING_BYTES = 128
SPARSE_SCORE_WORKING_BYTES = 1_024
SPARSE_MATCH_WORKING_BYTES = 768
MIN_PREFIX_LENGTH = 3
MAX_PREFIX_LENGTH = 12
CHAR_NGRAM_SIZE = 3

SPARSE_FIELD_NAMES = (
    "canonical",
    "aliases",
    "entities",
    "relation",
    "keywords",
    "technical_identifiers",
    "response_text",
)
SPARSE_FIELD_WEIGHTS: dict[str, float] = {
    "canonical": 3.0,
    "aliases": 2.5,
    "entities": 2.25,
    "relation": 2.0,
    "keywords": 1.5,
    "technical_identifiers": 3.5,
    "response_text": 0.25,
}

GENERAL_TOKEN = re_compile(r"[^\W_]+(?:['’][^\W_]+)?", UNICODE)
VERSION_TOKEN = re_compile(r"^v?\d+(?:\.\d+){1,5}(?:[-+][a-z0-9._-]+)?$", IGNORECASE)
ERROR_CODE = re_compile(r"^[A-Z][A-Z0-9_]{2,}$")
MIXED_IDENTIFIER = re_compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9._:/\\+#@%$|&*<>=-]+$")
TECHNICAL_PUNCTUATION = set("._:/\\-+#@%$|&*<>=")
BOUNDARY_PUNCTUATION = "\"'`()[]{};,!?"


def internal_validated_settings(value: dict[str, object]) -> dict:
    if not value:
        result = sparse_config()
        return result
    keys = {
        "enabled",
        "include_response_text",
        "max_query_terms",
        "max_posting_visits",
        "max_prefix_expansions",
    }
    if set(value) != keys:
        raise InvalidRequestError("sparse settings have invalid fields")
    enabled = value.get("enabled", False)
    include_response_text = value.get("include_response_text", False)
    max_query_terms = value.get("max_query_terms", 0)
    max_posting_visits = value.get("max_posting_visits", 0)
    max_prefix_expansions = value.get("max_prefix_expansions", 0)
    if not isinstance(enabled, bool) or not isinstance(include_response_text, bool):
        raise InvalidRequestError("sparse enablement settings must be booleans")
    if not isinstance(max_query_terms, int) or isinstance(max_query_terms, bool):
        raise InvalidRequestError("sparse max_query_terms must be an integer")
    if not isinstance(max_posting_visits, int) or isinstance(max_posting_visits, bool):
        raise InvalidRequestError("sparse max_posting_visits must be an integer")
    if not isinstance(max_prefix_expansions, int) or isinstance(max_prefix_expansions, bool):
        raise InvalidRequestError("sparse max_prefix_expansions must be an integer")
    try:
        result = sparse_config(
            enabled=enabled,
            include_response_text=include_response_text,
            max_query_terms=max_query_terms,
            max_posting_visits=max_posting_visits,
            max_prefix_expansions=max_prefix_expansions,
        )
    except ValueError as err:
        raise InvalidRequestError(str(err)) from err
    return result


def normalized_text(value: str) -> str:
    result = unicodedata_normalize("NFKC", value).casefold().strip()
    return result


def bounded_token(value: str) -> str:
    normalized = normalized_text(value)
    result = normalized if normalized and len(normalized.encode("utf-8")) <= MAX_SPARSE_TOKEN_BYTES else ""
    return result


def technical_identifier(value: str) -> bool:
    if not value or len(value.encode("utf-8")) > MAX_SPARSE_TOKEN_BYTES:
        return False
    if ERROR_CODE.fullmatch(value) or VERSION_TOKEN.fullmatch(value) or MIXED_IDENTIFIER.fullmatch(value):
        return True
    if any(character in TECHNICAL_PUNCTUATION for character in value):
        return True
    result = any(first.islower() and second.isupper() for first, second in zip(value, value[1:], strict=False))
    return result


def technical_identifiers(value: str) -> tuple[str, ...]:
    """Extract bounded punctuation-preserving technical identifiers."""
    if not isinstance(value, str):
        raise InvalidRequestError("sparse technical-token input must be a string")
    found = []
    seen = set()
    for raw in value.split():
        candidate = raw.strip(BOUNDARY_PUNCTUATION)
        if not technical_identifier(candidate):
            continue
        normalized = bounded_token(candidate)
        if normalized and normalized not in seen:
            seen.add(normalized)
            found.append(normalized)
        if len(found) >= MAX_SPARSE_TECHNICAL_IDENTIFIERS:
            break
    result = tuple(found)
    return result


def sparse_tokens(value: str) -> tuple[str, ...]:
    """Tokenize natural language while retaining components of technical tokens.

    Matching stops once the per-field token limit is admitted, so a long field
    is scanned and tokenized only as far as its retained tokens reach.
    """
    if not isinstance(value, str):
        raise InvalidRequestError("sparse token input must be a string")
    retained = []
    for match in GENERAL_TOKEN.finditer(normalized_text(value)):
        token = bounded_token(match.group(0))
        if not token or token in DEFAULT_STOPWORDS:
            continue
        retained.append(token)
        if len(retained) == MAX_SPARSE_TOKENS_PER_FIELD:
            break
    result = tuple(retained)
    return result


def field_texts(artifact: dict, include_response_text: bool) -> dict[str, tuple[str, ...]]:
    # The artifact is a validated CachedResponseArtifact, so every nested
    # identity and retrieval field below is present with its concrete type.
    identity = artifact.get("query_identity", {})
    retrieval = artifact.get("retrieval", {})
    relation = identity.get("relation", {})
    lexical_terms = identity.get("lexical_terms", ())
    canonical = retrieval.get("canonical", "")
    aliases = retrieval.get("aliases", ())
    entity_values = []
    for entity in identity.get("entities", ()):
        entity_values.append(entity.get("surface", ""))
        if entity.get("canonical_id", ""):
            entity_values.append(entity.get("canonical_id", ""))
    relation_values = tuple(value for value in (relation.get("surface", ""), relation.get("canonical_id", "")) if value)
    source_values = (
        canonical,
        *aliases,
        *entity_values,
        *relation_values,
        *lexical_terms,
    )
    identifiers = []
    for value in source_values:
        identifiers.extend(technical_identifiers(value))
    fields = {
        "canonical": (canonical,),
        "aliases": tuple(aliases),
        "entities": tuple(entity_values),
        "relation": relation_values,
        "keywords": tuple(lexical_terms),
        "technical_identifiers": tuple(dict.fromkeys(identifiers))[:MAX_SPARSE_TECHNICAL_IDENTIFIERS],
        "response_text": (artifact.get("response", ""),) if include_response_text else (),
    }
    result = {
        name: tuple(normalized_text(value) for value in fields.get(name, ()) if value)[:MAX_SPARSE_FIELD_TEXTS]
        for name in SPARSE_FIELD_NAMES
    }
    return result


def bounded_field_token_groups(texts: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    groups = []
    remaining = MAX_SPARSE_TOKENS_PER_FIELD
    for text in texts:
        if not remaining:
            break
        current = sparse_tokens(text)[:remaining]
        if current:
            groups.append(current)
            remaining -= len(current)
    result = tuple(groups)
    return result


def sparse_document_from_validated_artifact(
    artifact: dict,
    include_response_text: bool,
) -> dict:
    fields = field_texts(artifact, include_response_text)
    token_groups = {name: bounded_field_token_groups(fields.get(name, ())) for name in SPARSE_FIELD_NAMES}
    tokens = {name: tuple(token for group in token_groups.get(name, ()) for token in group) for name in SPARSE_FIELD_NAMES}
    result = {
        "statement_id": artifact.get("statement_id", ""),
        "scope": dict(validate_scope_key(artifact.get("scope", {}))),
        "lifecycle": artifact.get("lifecycle", LifecycleState.RETIRED),
        "fields": dict(fields),
        "tokens": dict(tokens),
        "token_groups": dict(token_groups),
        "technical_identifiers": fields.get("technical_identifiers", ()),
    }
    return result


def sparse_document_from_artifact(value: object, *, include_response_text: bool = False) -> dict:
    """Validate and project one authoritative accepted-response artifact."""
    if not isinstance(include_response_text, bool):
        raise InvalidRequestError("sparse include_response_text must be a boolean")
    artifact = validate_cached_response_artifact(value)
    result = sparse_document_from_validated_artifact(artifact, include_response_text)
    return result


def prefixes(token: str) -> tuple[str, ...]:
    upper = min(MAX_PREFIX_LENGTH, len(token) - 1)
    result = tuple(token[:length] for length in range(MIN_PREFIX_LENGTH, upper + 1)) if upper >= MIN_PREFIX_LENGTH else ()
    return result


def character_ngrams(token: str) -> tuple[str, ...]:
    compact = "".join(character for character in token if not character.isspace())
    if len(compact) < CHAR_NGRAM_SIZE:
        return ()
    result = tuple(dict.fromkeys(compact[index : index + CHAR_NGRAM_SIZE] for index in range(len(compact) - 2)))
    return result


def document_term_frequencies(document: dict) -> dict[str, Counter[str]]:
    frequencies: dict[str, Counter[str]] = {}
    token_fields = document.get("tokens", {})
    if not isinstance(token_fields, dict):
        raise InvalidRequestError("sparse document tokens must be an object")
    for field_name in SPARSE_FIELD_NAMES:
        counter: Counter[str] = Counter()
        for token in token_fields.get(field_name, ()):
            counter[f"t:{token}"] += 1
            if field_name in {"canonical", "aliases"} and len(token) >= 6:
                for prefix in prefixes(token):
                    counter[f"p:{prefix}"] += 1
        if field_name == "technical_identifiers":
            for identifier in document.get("technical_identifiers", ()):
                counter[f"x:{identifier}"] += 1
                for prefix in prefixes(identifier):
                    counter[f"p:{prefix}"] += 1
                for ngram in character_ngrams(identifier):
                    counter[f"g:{ngram}"] += 1
        frequencies[field_name] = counter
    return frequencies


# Working memory a request charges for the structures it builds. Cached
# per-artifact documents are shared, not rebuilt, so they are not charged.
SPARSE_DOCUMENT_REFERENCE_BYTES = 128
SPARSE_POSTING_REFERENCE_BYTES = 64
SPARSE_TERM_WORKING_BYTES = 128
# One entry of the request's statement_id -> artifact map used to sync the index.
SPARSE_POPULATION_REFERENCE_BYTES = 64


def sparse_document_parts(artifact: dict, include_response_text: bool, *, max_postings: int = -1) -> dict:
    """Derive the document, token counts, and per-term postings of one validated artifact."""
    document = sparse_document_from_validated_artifact(artifact, include_response_text)
    statement_id = document.get("statement_id", "")
    token_fields = document.get("tokens", {})
    if not isinstance(token_fields, dict):
        raise InvalidRequestError("sparse document tokens must be an object")
    term_fields: dict[str, dict[str, int]] = {}

    def add_term(term: str, field_name: str) -> bool:
        if term not in term_fields:
            if 0 <= max_postings <= len(term_fields):
                return False
            term_fields[term] = {field_name: 1}
            return True
        counts = term_fields[term]
        counts[field_name] = counts.get(field_name, 0) + 1
        return True

    for field_name in SPARSE_FIELD_NAMES:
        for token in token_fields.get(field_name, ()):
            if not add_term(f"t:{token}", field_name):
                return {"statement_id": statement_id, "budget_exceeded": True, "posting_count": len(term_fields) + 1}
            if field_name in {"canonical", "aliases"} and len(token) >= 6:
                for prefix in prefixes(token):
                    if not add_term(f"p:{prefix}", field_name):
                        return {"statement_id": statement_id, "budget_exceeded": True, "posting_count": len(term_fields) + 1}
        if field_name == "technical_identifiers":
            for identifier in document.get("technical_identifiers", ()):
                if not add_term(f"x:{identifier}", field_name):
                    return {"statement_id": statement_id, "budget_exceeded": True, "posting_count": len(term_fields) + 1}
                for prefix in prefixes(identifier):
                    if not add_term(f"p:{prefix}", field_name):
                        return {"statement_id": statement_id, "budget_exceeded": True, "posting_count": len(term_fields) + 1}
                for ngram in character_ngrams(identifier):
                    if not add_term(f"g:{ngram}", field_name):
                        return {"statement_id": statement_id, "budget_exceeded": True, "posting_count": len(term_fields) + 1}
    result = {
        "statement_id": statement_id,
        "document": document,
        "token_lengths": {name: len(token_fields.get(name, ())) for name in SPARSE_FIELD_NAMES},
        "postings": {term: (statement_id, tuple(sorted(fields.items()))) for term, fields in term_fields.items()},
    }
    return result


def sparse_scope_key(scope: dict) -> tuple:
    """Return a hashable key for a validated scope; equal scopes give equal keys."""
    result = tuple(sorted(scope.items()))
    return result


def sparse_content(artifact: dict, include_response_text: bool) -> tuple:
    """Return the artifact values a sparse document is derived from.

    Statistics and generation are left out: they change on every resolve and
    do not affect the document.
    """
    result = (
        artifact.get("retrieval", {}),
        artifact.get("query_identity", {}),
        artifact.get("scope", {}),
        artifact.get("lifecycle", LifecycleState.RETIRED),
        artifact.get("response", "") if include_response_text else "",
    )
    return result


class SparseIndex:
    """Persistent per-scope inverted index over active accepted-response artifacts.

    ``sync`` brings the index in line with the artifact snapshot a request is
    about to score. Artifacts are compared by identity; one whose sparse
    content changed is re-indexed, and one whose only change is statistics is
    not. Searches read postings for the query's terms only, so their cost
    follows the query instead of the store. Results match a full per-request
    build (``index_sparse_artifacts`` and ``search_sparse_working_set``).
    """

    def __init__(self) -> None:
        self.internal_lock = threading_Lock()
        # The mode the indexed documents were derived with. While the index is
        # empty there is nothing to re-derive, so the first sync in either mode
        # needs no clear.
        self.internal_include_response_text = False
        # statement_id -> {"artifact", "content", "parts", "scope_key", "active"}
        self.internal_entries: dict[str, dict] = {}
        # scope key -> {"documents": {id: document}, "postings": {term: {id: posting}}, "field_totals": {name: int}}
        self.internal_partitions: dict[tuple, dict] = {}
        self.internal_synced_artifacts_ref: object = None
        self.internal_synced_generation: int = -1

    def clear(self) -> None:
        self.internal_entries.clear()
        self.internal_partitions.clear()
        self.internal_synced_artifacts_ref = None
        self.internal_synced_generation = -1

    def add(self, statement_id: str, artifact: dict, content: tuple, include_response_text: bool) -> None:
        parts = sparse_document_parts(artifact, include_response_text)
        scope_key = sparse_scope_key(artifact.get("scope", {}))
        active = artifact.get("lifecycle", LifecycleState.RETIRED) == LifecycleState.ACTIVE
        self.internal_entries[statement_id] = {
            "artifact": artifact,
            "content": content,
            "parts": parts,
            "scope_key": scope_key,
            "active": active,
        }
        if active:
            # Partitions are created here with all three maps, so the reads below
            # always return the partition's own live maps.
            partition = self.internal_partitions.setdefault(
                scope_key,
                {"documents": {}, "postings": {}, "field_totals": dict.fromkeys(SPARSE_FIELD_NAMES, 0)},
            )
            partition.get("documents", {})[statement_id] = parts.get("document", {})
            field_totals = partition.get("field_totals", {})
            token_lengths = parts.get("token_lengths", {})
            for field_name in SPARSE_FIELD_NAMES:
                field_totals[field_name] = field_totals.get(field_name, 0) + token_lengths.get(field_name, 0)
            partition_postings = partition.get("postings", {})
            for term, posting in parts.get("postings", {}).items():
                partition_postings.setdefault(term, {})[statement_id] = posting

    def remove(self, statement_id: str) -> None:
        entry = self.internal_entries.pop(statement_id)
        if entry.get("active", False):
            scope_key = entry.get("scope_key", ())
            # An active entry always has its partition and document; if either were
            # missing, the deletion below would raise instead of skipping it.
            partition = self.internal_partitions.get(scope_key, {})
            documents = partition.get("documents", {})
            del documents[statement_id]
            parts = entry.get("parts", {})
            field_totals = partition.get("field_totals", {})
            token_lengths = parts.get("token_lengths", {})
            for field_name in SPARSE_FIELD_NAMES:
                field_totals[field_name] = field_totals.get(field_name, 0) - token_lengths.get(field_name, 0)
            partition_postings = partition.get("postings", {})
            for term in parts.get("postings", {}):
                postings = partition_postings.get(term, {})
                del postings[statement_id]
                if not postings:
                    del partition_postings[term]
            if not documents:
                del self.internal_partitions[scope_key]

    def sync(self, artifacts: dict[str, dict], include_response_text: bool, *, state_generation: int = -1) -> None:
        """Index exactly ``artifacts``; the caller holds ``internal_lock``."""
        if (
            include_response_text == self.internal_include_response_text
            and state_generation >= 0
            and state_generation == self.internal_synced_generation
            and artifacts is self.internal_synced_artifacts_ref
        ):
            return
        if include_response_text != self.internal_include_response_text:
            self.clear()
            self.internal_include_response_text = include_response_text
        for statement_id in [value for value in self.internal_entries if value not in artifacts]:
            self.remove(statement_id)
        for statement_id, artifact in artifacts.items():
            # Entries are never empty, so {} means the statement is not indexed yet.
            entry = self.internal_entries.get(statement_id, {})
            if entry and entry.get("artifact", {}) is artifact:
                continue
            content = sparse_content(artifact, include_response_text)
            if entry and entry.get("content", ()) == content:
                entry["artifact"] = artifact
                continue
            if entry:
                self.remove(statement_id)
            self.add(statement_id, artifact, content, include_response_text)
        self.internal_synced_artifacts_ref = artifacts if state_generation >= 0 else None
        self.internal_synced_generation = state_generation

    def query_state(self, scope: dict, terms: set[str]) -> dict:
        """Return a scorer state for ``terms`` that refers to the partition's live postings.

        Nothing is copied per posting: the state holds one reference per
        nominated term, which the caller reserves before this is built, and the
        scorer counts every posting it examines. The caller holds
        ``internal_lock`` until scoring is done, because the state refers to the
        partition's live documents and posting maps.
        """
        partition = self.internal_partitions.get(sparse_scope_key(scope), {})
        documents = partition.get("documents", {})
        stored = partition.get("postings", {})
        postings = {term: stored.get(term, {}) for term in terms if term in stored}
        count = len(documents)
        totals = partition.get("field_totals", dict.fromkeys(SPARSE_FIELD_NAMES, 0))
        result = {
            "documents": documents,
            "postings": postings,
            "document_frequencies": {term: len(values) for term, values in postings.items()},
            "average_field_lengths": {name: (totals.get(name, 0) / count if count else 0.0) for name in SPARSE_FIELD_NAMES},
        }
        return result


def index_sparse_artifacts(
    artifacts: tuple[dict, ...],
    *,
    scope: dict,
    settings: dict[str, object],
    max_working_memory_bytes: int,
    trusted_artifacts: bool = False,
) -> dict:
    """Index one scope's active artifacts into a complete sparse working set from scratch.

    This is the reference for ``SparseIndex``: searching this state gives the
    same matches as an index-backed search. The budget charges the maps,
    postings, and state the indexing creates.
    """
    validated_settings = internal_validated_settings(settings)
    validated_scope = validate_scope_key(scope)
    if not isinstance(max_working_memory_bytes, int) or isinstance(max_working_memory_bytes, bool) or max_working_memory_bytes < 1:
        raise InvalidRequestError("sparse working-memory budget must be a positive integer")
    if not isinstance(trusted_artifacts, bool):
        raise InvalidRequestError("sparse trusted_artifacts must be a boolean")
    include_response_text = validated_settings.get("include_response_text", False)
    documents: dict[str, dict] = {}
    # term -> {statement_id: posting}, the same shape as an index partition.
    term_postings: dict[str, dict[str, tuple]] = {}
    field_totals = dict.fromkeys(SPARSE_FIELD_NAMES, 0)
    working_memory_bytes = estimate_working_bytes((documents, term_postings, field_totals))
    if working_memory_bytes > max_working_memory_bytes:
        reported_memory = min(working_memory_bytes, max_working_memory_bytes)
        result = {
            "complete": False,
            "reason": "working_memory_budget",
            "working_memory_bytes": reported_memory,
            "state_working_memory_bytes": 0,
            "state": {},
        }
        return result
    for artifact_value in artifacts:
        artifact = artifact_value if trusted_artifacts else validate_cached_response_artifact(artifact_value)
        if artifact.get("lifecycle", LifecycleState.RETIRED) != LifecycleState.ACTIVE:
            continue
        if artifact.get("scope", {}) != validated_scope:
            continue
        statement_id = artifact.get("statement_id", "")
        if statement_id in documents:
            raise InvalidRequestError(f"duplicate sparse statement_id: {statement_id}")
        available_for_postings = max_working_memory_bytes - working_memory_bytes - SPARSE_DOCUMENT_REFERENCE_BYTES
        if available_for_postings < 0:
            reported_memory = min(working_memory_bytes + SPARSE_DOCUMENT_REFERENCE_BYTES, max_working_memory_bytes)
            result = {
                "complete": False,
                "reason": "working_memory_budget",
                "working_memory_bytes": reported_memory,
                "state_working_memory_bytes": 0,
                "state": {},
            }
            return result
        max_postings = available_for_postings // SPARSE_POSTING_REFERENCE_BYTES
        parts = sparse_document_parts(artifact, include_response_text, max_postings=max_postings)
        if parts.get("budget_exceeded", False):
            attempted = (
                working_memory_bytes
                + SPARSE_DOCUMENT_REFERENCE_BYTES
                + parts.get("posting_count", 0) * SPARSE_POSTING_REFERENCE_BYTES
            )
            reported_memory = min(attempted, max_working_memory_bytes)
            result = {
                "complete": False,
                "reason": "working_memory_budget",
                "working_memory_bytes": reported_memory,
                "state_working_memory_bytes": 0,
                "state": {},
            }
            return result
        postings = parts.get("postings", {})
        increment = SPARSE_DOCUMENT_REFERENCE_BYTES + SPARSE_POSTING_REFERENCE_BYTES * len(postings)
        working_memory_bytes += increment
        documents[statement_id] = parts.get("document", {})
        token_lengths = parts.get("token_lengths", {})
        for field_name in SPARSE_FIELD_NAMES:
            field_totals[field_name] = field_totals.get(field_name, 0) + token_lengths.get(field_name, 0)
        for term, posting in postings.items():
            term_postings.setdefault(term, {})[statement_id] = posting

    count = len(documents)
    final_increment = 512 + count * 64 + len(term_postings) * SPARSE_TERM_WORKING_BYTES
    if working_memory_bytes + final_increment > max_working_memory_bytes:
        reported_memory = min(working_memory_bytes, max_working_memory_bytes)
        result = {
            "complete": False,
            "reason": "working_memory_budget",
            "working_memory_bytes": reported_memory,
            "state_working_memory_bytes": 0,
            "state": {},
        }
        return result
    working_memory_bytes += final_increment
    averages = {name: (field_totals.get(name, 0) / count if count else 0.0) for name in SPARSE_FIELD_NAMES}
    state = {
        "documents": dict(sorted(documents.items())),
        "postings": term_postings,
        "document_frequencies": {term: len(values) for term, values in term_postings.items()},
        "average_field_lengths": averages,
    }
    result = {
        "complete": True,
        "reason": "",
        "working_memory_bytes": working_memory_bytes,
        "state_working_memory_bytes": working_memory_bytes,
        "state": state,
    }
    return result


def phrase_present(tokens: tuple[str, ...], query: tuple[str, ...]) -> bool:
    if not query or len(query) > len(tokens):
        return False
    result = any(tokens[index : index + len(query)] == query for index in range(len(tokens) - len(query) + 1))
    return result


def internal_minimum_proximity(tokens: tuple[str, ...], query: tuple[str, ...]) -> int:
    if len(query) < 2:
        return 0
    required_counts = Counter(query)
    if len(required_counts) == 1 and next(iter(required_counts.values()), 0) < 2:
        return 0
    positions = {term: [index for index, token in enumerate(tokens) if token == term] for term in required_counts}
    if any(len(values) < required_counts.get(term, 0) for term, values in positions.items()):
        return 0
    events = sorted((position, term) for term, values in positions.items() for position in values)
    counts: Counter[str] = Counter()
    satisfied = 0
    left = 0
    best = 0
    for right_position, right_term in events:
        counts[right_term] += 1
        if counts[right_term] == required_counts.get(right_term, 0):
            satisfied += 1
        while satisfied == len(required_counts):
            left_position, left_term = events[left]
            width = right_position - left_position + 1
            best = width if not best else min(best, width)
            if counts[left_term] == required_counts.get(left_term, 0):
                satisfied -= 1
            counts[left_term] -= 1
            left += 1
    return best


def query_descriptors(
    text: str,
    max_prefix_expansions: int,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, float]]:
    phrase_tokens = sparse_tokens(text)
    unique_tokens = tuple(dict.fromkeys(phrase_tokens))
    identifiers = technical_identifiers(text)
    descriptors: dict[str, float] = {}
    prefix_count = 0
    for token in unique_tokens:
        descriptors[f"t:{token}"] = 1.0
        if MIN_PREFIX_LENGTH <= len(token) <= MAX_PREFIX_LENGTH and prefix_count < max_prefix_expansions:
            descriptors[f"p:{token}"] = 0.15
            prefix_count += 1
    for identifier in identifiers:
        descriptors[f"x:{identifier}"] = 1.5
    result = (phrase_tokens, identifiers, dict(descriptors))
    return result


def field_token_groups_for_document(document: dict, field_name: str) -> tuple[tuple[str, ...], ...]:
    groups = document.get("token_groups", {}).get(field_name, ())
    if groups:
        return groups
    flat = document.get("tokens", {}).get(field_name, ())
    result = (flat,) if flat else ()
    return result


def rank_sparse_matches(
    documents: dict,
    scores: dict,
    matched_keys: dict,
    query_tokens: tuple,
    query_identifiers: tuple,
    descriptors: dict,
    posting_visits: int,
    working_memory: int,
    limit: int,
    max_working_memory_bytes: int,
) -> dict:
    """Project bounded accumulated sparse scores and retain deterministic top-K matches."""
    query_ngrams = {f"g:{ngram}" for identifier in query_identifiers for ngram in character_ngrams(identifier)}
    unique_token_count = max(1, len(set(query_tokens)))
    retained = []
    for statement_id, raw_fields in scores.items():
        document = documents.get(statement_id, {})
        raw_total = sum(raw_fields.values())
        normalization = 2.0 * unique_token_count
        base_score = raw_total / (raw_total + normalization) if raw_total else 0.0
        phrase_fields = tuple(
            name
            for name in SPARSE_FIELD_NAMES
            if any(phrase_present(group, query_tokens) for group in field_token_groups_for_document(document, name))
        )
        proximity = {
            name: min(
                (
                    value
                    for value in (
                        internal_minimum_proximity(group, query_tokens) for group in field_token_groups_for_document(document, name)
                    )
                    if value
                ),
                default=0,
            )
            for name in SPARSE_FIELD_NAMES
        }
        proximity_fields = tuple(name for name in SPARSE_FIELD_NAMES if 0 < proximity.get(name, 0) <= 8)
        minimum_proximity = min((value for value in proximity.values() if value), default=0)
        keys = matched_keys.get(statement_id, set())
        prefix_count = sum(key.startswith("p:") for key in keys)
        matched_ngrams = len(query_ngrams.intersection(keys))
        ngram_similarity = matched_ngrams / len(query_ngrams) if query_ngrams else 0.0
        technical_exact_count = sum(f"x:{identifier}" in keys for identifier in query_identifiers)
        technical_exact_ratio = technical_exact_count / len(query_identifiers) if query_identifiers else 0.0
        technical_exact = bool(technical_exact_count)
        prefix_ratio = min(1.0, prefix_count / unique_token_count)
        score = min(
            1.0,
            0.65 * base_score
            + (0.10 if phrase_fields else 0.0)
            + (0.05 if proximity_fields else 0.0)
            + 0.05 * prefix_ratio
            + 0.10 * ngram_similarity
            + 0.15 * technical_exact_ratio,
        )
        ranking_key = (-score, statement_id)
        worst_index = -1
        if len(retained) >= limit:
            worst_index = max(
                range(len(retained)),
                key=lambda index: (-retained[index].get("score", 0.0), retained[index].get("statement_id", "")),
            )
            worst = retained[worst_index]
            if ranking_key >= (-worst.get("score", 0.0), worst.get("statement_id", "")):
                continue
        if worst_index < 0:
            projected_memory = working_memory + SPARSE_MATCH_WORKING_BYTES
            if projected_memory > max_working_memory_bytes:
                result = {
                    "matches": (),
                    "complete": False,
                    "reason": "working_memory_budget",
                    "query_term_count": len(descriptors),
                    "posting_visits": posting_visits,
                    "working_memory_bytes": working_memory,
                }
                return result
            working_memory = projected_memory
        field_contributions = {}
        for name in SPARSE_FIELD_NAMES:
            raw_value = raw_fields.get(name, 0.0)
            field_contributions[name] = raw_value / (raw_value + normalization) if raw_value else 0.0
        match = {
            "statement_id": statement_id,
            "score": score,
            "field_contributions": field_contributions,
            "phrase_fields": phrase_fields,
            "proximity_fields": proximity_fields,
            "minimum_proximity": minimum_proximity,
            "prefix_match_count": prefix_count,
            "character_ngram_similarity": ngram_similarity,
            "technical_exact_match": technical_exact,
            "technical_exact_ratio": technical_exact_ratio,
            "matched_term_count": len(keys),
        }
        if worst_index < 0:
            retained.append(match)
        else:
            retained[worst_index] = match
    retained.sort(key=lambda match: (-match.get("score", 0.0), match.get("statement_id", "")))
    retained_values = tuple(retained)
    result = {
        "matches": retained_values,
        "complete": True,
        "reason": "sparse_candidates" if retained_values else "sparse_miss",
        "query_term_count": len(descriptors),
        "posting_visits": posting_visits,
        "working_memory_bytes": working_memory,
    }
    return result


def search_sparse_working_set(
    state: dict,
    text: str,
    scope: dict,
    *,
    limit: int,
    max_query_terms: int,
    max_posting_visits: int,
    max_prefix_expansions: int,
    max_working_memory_bytes: int,
    allowed_statement_ids: object = (),
    allowed_predicate: object = (),
) -> dict:
    """Search one immutable state with complete-or-abstain resource bounds."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidRequestError("sparse query text must be a non-empty string")
    validated_scope = validate_scope_key(scope)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_SPARSE_RESULTS:
        raise InvalidRequestError(f"sparse limit must be an integer from 1 through {MAX_SPARSE_RESULTS}")
    for name, value in (
        ("max_query_terms", max_query_terms),
        ("max_posting_visits", max_posting_visits),
        ("max_prefix_expansions", max_prefix_expansions),
        ("max_working_memory_bytes", max_working_memory_bytes),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise InvalidRequestError(f"sparse {name} must be a positive integer")
    query_tokens, query_identifiers, base_descriptors = query_descriptors(text, max_prefix_expansions)
    base_term_count = len({*(f"t:{token}" for token in query_tokens), *(f"x:{value}" for value in query_identifiers)})
    if base_term_count > max_query_terms:
        result = {
            "matches": (),
            "complete": False,
            "reason": "query_term_budget",
            "query_term_count": base_term_count,
            "posting_visits": 0,
            "working_memory_bytes": 0,
        }
        return result
    # Every posting names a document of the same state, so the document lookups
    # below always find one; an empty default could never match the scope.
    documents = state.get("documents", {})
    allowed_cache: dict[str, bool] = {}

    def statement_allowed(sid: str) -> bool:
        if isinstance(allowed_statement_ids, set):
            return sid in allowed_statement_ids
        if callable(allowed_predicate):
            cached = allowed_cache.get(sid)
            if cached is None:
                cached = bool(allowed_predicate(sid))
                allowed_cache[sid] = cached
            return cached
        return True

    descriptors = dict(base_descriptors)
    posting_visits = 0
    exact_identifier_sets = []
    exact_identifier_item_count = 0
    for identifier in query_identifiers:
        statement_ids = set()
        identifier_postings = state.get("postings", {}).get(f"x:{identifier}", {})
        posting_iter = iter(identifier_postings.values())
        for _ in range(len(identifier_postings)):
            if posting_visits >= max_posting_visits:
                result = {
                    "matches": (),
                    "complete": False,
                    "reason": "posting_visit_budget",
                    "query_term_count": len(descriptors),
                    "posting_visits": posting_visits,
                    "working_memory_bytes": 256 + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES,
                }
                return result
            posting = next(posting_iter)
            posting_visits += 1
            if documents.get(posting[0], {}).get("scope", {}) != validated_scope or not statement_allowed(posting[0]):
                continue
            projected_items = exact_identifier_item_count + 1
            projected_memory = (
                256 + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES + projected_items * SPARSE_IDENTIFIER_WORKING_BYTES
            )
            if projected_memory > max_working_memory_bytes:
                result = {
                    "matches": (),
                    "complete": False,
                    "reason": "working_memory_budget",
                    "query_term_count": len(descriptors),
                    "posting_visits": posting_visits,
                    "working_memory_bytes": 256
                    + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                    + exact_identifier_item_count * SPARSE_IDENTIFIER_WORKING_BYTES,
                }
                return result
            statement_ids.add(posting[0])
            exact_identifier_item_count = projected_items
        exact_identifier_sets.append(statement_ids)
        if statement_ids:
            continue
        ngrams = character_ngrams(identifier)
        multiplier = 0.15 / max(1, len(ngrams))
        for ngram in ngrams:
            descriptors[f"g:{ngram}"] = multiplier
    if len(descriptors) > max_query_terms:
        result = {
            "matches": (),
            "complete": False,
            "reason": "query_term_budget",
            "query_term_count": len(descriptors),
            "posting_visits": posting_visits,
            "working_memory_bytes": 0,
        }
        return result
    if not descriptors:
        result = {
            "matches": (),
            "complete": True,
            "reason": "no_sparse_terms",
            "query_term_count": 0,
            "posting_visits": posting_visits,
            "working_memory_bytes": 0,
        }
        return result

    scores: dict[str, dict[str, float]] = {}
    matched_keys: dict[str, set[str]] = {}
    document_count = max(1, len(documents))
    candidate_pool: set[str] = set()
    populated_identifier_sets = [value for value in exact_identifier_sets if value]
    if populated_identifier_sets:
        projected_memory = (
            256
            + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
            + (exact_identifier_item_count + len(populated_identifier_sets[0])) * SPARSE_IDENTIFIER_WORKING_BYTES
        )
        if projected_memory > max_working_memory_bytes:
            result = {
                "matches": (),
                "complete": False,
                "reason": "working_memory_budget",
                "query_term_count": len(descriptors),
                "posting_visits": posting_visits,
                "working_memory_bytes": 256
                + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                + exact_identifier_item_count * SPARSE_IDENTIFIER_WORKING_BYTES,
            }
            return result
        candidate_pool = {sid for sid in populated_identifier_sets[0] if statement_allowed(sid)}
        for statement_ids in populated_identifier_sets[1:]:
            candidate_pool.intersection_update(statement_ids)
        if not candidate_pool:
            for statement_ids in populated_identifier_sets:
                for statement_id in statement_ids:
                    if statement_id in candidate_pool or not statement_allowed(statement_id):
                        continue
                    projected_size = len(candidate_pool) + 1
                    projected_memory = (
                        256
                        + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                        + (exact_identifier_item_count + projected_size) * SPARSE_IDENTIFIER_WORKING_BYTES
                    )
                    if projected_memory > max_working_memory_bytes:
                        result = {
                            "matches": (),
                            "complete": False,
                            "reason": "working_memory_budget",
                            "query_term_count": len(descriptors),
                            "posting_visits": posting_visits,
                            "working_memory_bytes": 256
                            + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                            + (exact_identifier_item_count + len(candidate_pool)) * SPARSE_IDENTIFIER_WORKING_BYTES,
                        }
                        return result
                    candidate_pool.add(statement_id)
    else:
        rare_limit = max(32, min(1_000, document_count // 10))
        anchor_terms = sorted(
            (state.get("document_frequencies", {}).get(term, 0), term)
            for term in descriptors
            if 0 < state.get("document_frequencies", {}).get(term, 0) <= rare_limit
        )[:4]
        for _, term in anchor_terms:
            term_postings = state.get("postings", {}).get(term, {})
            posting_iter = iter(term_postings.values())
            for _ in range(len(term_postings)):
                if posting_visits >= max_posting_visits:
                    result = {
                        "matches": (),
                        "complete": False,
                        "reason": "posting_visit_budget",
                        "query_term_count": len(descriptors),
                        "posting_visits": posting_visits,
                        "working_memory_bytes": 256
                        + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                        + len(candidate_pool) * SPARSE_IDENTIFIER_WORKING_BYTES,
                    }
                    return result
                posting = next(posting_iter)
                posting_visits += 1
                statement_id = posting[0]
                if (
                    documents.get(statement_id, {}).get("scope", {}) != validated_scope
                    or not statement_allowed(statement_id)
                    or statement_id in candidate_pool
                ):
                    continue
                projected_memory = (
                    256
                    + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                    + (len(candidate_pool) + 1) * SPARSE_IDENTIFIER_WORKING_BYTES
                )
                if projected_memory > max_working_memory_bytes:
                    result = {
                        "matches": (),
                        "complete": False,
                        "reason": "working_memory_budget",
                        "query_term_count": len(descriptors),
                        "posting_visits": posting_visits,
                        "working_memory_bytes": 256
                        + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES
                        + len(candidate_pool) * SPARSE_IDENTIFIER_WORKING_BYTES,
                    }
                    return result
                candidate_pool.add(statement_id)
    exact_identifier_sets.clear()
    working_memory = (
        256 + len(descriptors) * SPARSE_DESCRIPTOR_WORKING_BYTES + len(candidate_pool) * SPARSE_IDENTIFIER_WORKING_BYTES
    )
    if working_memory > max_working_memory_bytes:
        result = {
            "matches": (),
            "complete": False,
            "reason": "working_memory_budget",
            "query_term_count": len(descriptors),
            "posting_visits": posting_visits,
            "working_memory_bytes": 0,
        }
        return result
    candidates = tuple(sorted(candidate_pool))
    for term, multiplier in descriptors.items():
        postings = state.get("postings", {}).get(term, {})
        # With a candidate pool, each candidate's posting is looked up directly
        # when that examines fewer slots than the term's posting map. Every
        # examined slot, matching or not, is one visit, so the allowance bounds
        # the work actually done.
        use_candidate_lookup = bool(candidates) and len(candidates) < len(postings)
        slot_count = len(candidates) if use_candidate_lookup else len(postings)
        posting_iter = iter(()) if use_candidate_lookup else iter(postings.values())
        document_frequency = state.get("document_frequencies", {}).get(term, 0)
        inverse_frequency = math_log(1.0 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
        for slot_index in range(slot_count):
            if posting_visits >= max_posting_visits:
                result = {
                    "matches": (),
                    "complete": False,
                    "reason": "posting_visit_budget",
                    "query_term_count": len(descriptors),
                    "posting_visits": posting_visits,
                    "working_memory_bytes": working_memory,
                }
                return result
            posting = postings.get(candidates[slot_index], ()) if use_candidate_lookup else next(posting_iter)
            posting_visits += 1
            if not posting or (candidates and posting[0] not in candidate_pool):
                continue
            statement_id = posting[0]
            document = documents.get(statement_id, {})
            if document.get("scope", {}) != validated_scope or not statement_allowed(statement_id):
                continue
            document_tokens = document.get("tokens", {})
            if statement_id not in scores:
                projected_memory = working_memory + SPARSE_SCORE_WORKING_BYTES
                if projected_memory > max_working_memory_bytes:
                    result = {
                        "matches": (),
                        "complete": False,
                        "reason": "working_memory_budget",
                        "query_term_count": len(descriptors),
                        "posting_visits": posting_visits,
                        "working_memory_bytes": working_memory,
                    }
                    return result
                working_memory = projected_memory
            contributions = scores.setdefault(statement_id, dict.fromkeys(SPARSE_FIELD_NAMES, 0.0))
            matched_keys.setdefault(statement_id, set()).add(term)
            for field_name, frequency in posting[1]:
                field_length = len(document_tokens.get(field_name, ()))
                average_length = state.get("average_field_lengths", {}).get(field_name, 0.0) or 1.0
                denominator = frequency + 1.2 * (1.0 - 0.75 + 0.75 * field_length / average_length)
                bm25 = inverse_frequency * (frequency * 2.2) / denominator
                weighted = bm25 * SPARSE_FIELD_WEIGHTS.get(field_name, 0.0) * multiplier
                contributions[field_name] = contributions.get(field_name, 0.0) + weighted
    result = rank_sparse_matches(
        documents,
        scores,
        matched_keys,
        query_tokens,
        query_identifiers,
        descriptors,
        posting_visits,
        working_memory,
        limit,
        max_working_memory_bytes,
    )
    return result


def search_sparse_index(
    index: SparseIndex,
    artifacts: object,
    text: str,
    scope: dict,
    settings: dict,
    *,
    query_identifiers: tuple[str, ...],
    descriptors: dict[str, float],
    limit: int,
    max_working_memory_bytes: int,
    trusted_artifacts: bool,
    artifact_filter: object = (),
    source_state_generation: int = -1,
) -> dict:
    """Sync the index to ``artifacts`` and score the query's postings."""
    # Every term the scorer can look up: the query descriptors, and the
    # trigrams it adds for an identifier with no exact posting.
    terms = set(descriptors)
    for identifier in query_identifiers:
        terms.update(f"g:{ngram}" for ngram in character_ngrams(identifier))
    # Reserve the request's population map and per-term query state before
    # building either, so an exhausted budget refuses without that work.
    if not isinstance(artifacts, (dict, tuple, list)):
        raise InvalidRequestError("sparse artifacts must be a mapping or sequence")
    state_memory = len(artifacts) * SPARSE_POPULATION_REFERENCE_BYTES + 512 + len(terms) * SPARSE_TERM_WORKING_BYTES
    remaining_memory = max_working_memory_bytes - state_memory
    if remaining_memory < 1:
        result = {
            "matches": (),
            "complete": False,
            "reason": "working_memory_budget",
            "query_term_count": 0,
            "posting_visits": 0,
            "working_memory_bytes": min(state_memory, max_working_memory_bytes),
        }
        return result
    if trusted_artifacts and isinstance(artifacts, dict):
        current = artifacts
    else:
        current = {}
        values = artifacts.values() if isinstance(artifacts, dict) else artifacts
        for artifact_value in values:
            artifact = artifact_value if trusted_artifacts else validate_cached_response_artifact(artifact_value)
            statement_id = artifact.get("statement_id", "")
            if statement_id in current:
                raise InvalidRequestError(f"duplicate sparse statement_id: {statement_id}")
            current[statement_id] = artifact
    predicate = (lambda sid: bool(artifact_filter(current.get(sid, {})))) if callable(artifact_filter) else ()
    with index.internal_lock:
        index.sync(current, settings.get("include_response_text", False), state_generation=source_state_generation)
        state = index.query_state(scope, terms)
        result = search_sparse_working_set(
            state,
            text,
            scope,
            limit=limit,
            max_query_terms=settings.get("max_query_terms", 1),
            max_posting_visits=settings.get("max_posting_visits", 1),
            max_prefix_expansions=settings.get("max_prefix_expansions", 1),
            max_working_memory_bytes=remaining_memory,
            allowed_predicate=predicate,
        )
    result["working_memory_bytes"] = state_memory + result.get("working_memory_bytes", 0)
    return result


def search_sparse_artifacts(
    artifacts: object,
    text: str,
    scope: dict,
    settings: dict[str, object],
    *,
    limit: int,
    max_working_memory_bytes: int,
    trusted_artifacts: bool = False,
    index: object = (),
    artifact_filter: object = (),
    source_state_generation: int = -1,
) -> dict:
    """Search the artifacts' sparse representations for one scope.

    With a ``SparseIndex`` the index is synced to ``artifacts`` and only the
    query's postings are read; without one every structure is built for this
    request. ``trusted_artifacts`` skips per-artifact validation for
    artifacts that a repository snapshot has just validated.
    """
    validated_settings = internal_validated_settings(settings)
    if not validated_settings.get("enabled", False):
        result = {
            "matches": (),
            "complete": False,
            "reason": "sparse_unavailable",
            "query_term_count": 0,
            "posting_visits": 0,
            "working_memory_bytes": 0,
        }
        return result
    if not isinstance(text, str) or not text.strip():
        raise InvalidRequestError("sparse query text must be a non-empty string")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_SPARSE_RESULTS:
        raise InvalidRequestError(f"sparse limit must be an integer from 1 through {MAX_SPARSE_RESULTS}")
    if not isinstance(max_working_memory_bytes, int) or isinstance(max_working_memory_bytes, bool) or max_working_memory_bytes < 1:
        raise InvalidRequestError("sparse working-memory budget must be a positive integer")
    validated_scope = validate_scope_key(scope)
    query_tokens, query_identifiers, descriptors = query_descriptors(
        text,
        validated_settings.get("max_prefix_expansions", 1),
    )
    query_term_count = len({*(f"t:{token}" for token in query_tokens), *(f"x:{value}" for value in query_identifiers)})
    if query_term_count > validated_settings.get("max_query_terms", 1):
        result = {
            "matches": (),
            "complete": False,
            "reason": "query_term_budget",
            "query_term_count": query_term_count,
            "posting_visits": 0,
            "working_memory_bytes": 0,
        }
        return result
    query_working_memory = estimate_working_bytes((query_tokens, query_identifiers, descriptors))
    if query_working_memory > max_working_memory_bytes:
        result = {
            "matches": (),
            "complete": False,
            "reason": "working_memory_budget",
            "query_term_count": query_term_count,
            "posting_visits": 0,
            "working_memory_bytes": max_working_memory_bytes,
        }
        return result
    if isinstance(index, SparseIndex):
        result = search_sparse_index(
            index,
            artifacts,
            text,
            validated_scope,
            validated_settings,
            query_identifiers=query_identifiers,
            descriptors=descriptors,
            limit=limit,
            max_working_memory_bytes=max_working_memory_bytes,
            trusted_artifacts=trusted_artifacts,
            artifact_filter=artifact_filter,
            source_state_generation=source_state_generation,
        )
        return result
    if not isinstance(artifacts, (dict, tuple, list)):
        raise InvalidRequestError("sparse artifacts must be a mapping or sequence")
    artifact_tuple = tuple(artifacts.values()) if isinstance(artifacts, dict) else tuple(artifacts)
    construction = index_sparse_artifacts(
        artifact_tuple,
        scope=validated_scope,
        settings=validated_settings,
        max_working_memory_bytes=max_working_memory_bytes,
        trusted_artifacts=trusted_artifacts,
    )
    construction_peak_memory = construction.get("working_memory_bytes", 0)
    if not construction.get("complete", False):
        result = {
            "matches": (),
            "complete": False,
            "reason": construction.get("reason", "working_memory_budget"),
            "query_term_count": 0,
            "posting_visits": 0,
            "working_memory_bytes": construction_peak_memory,
        }
        return result
    state_memory = construction.get("state_working_memory_bytes", 0)
    remaining_memory = max_working_memory_bytes - state_memory
    if remaining_memory < 1:
        result = {
            "matches": (),
            "complete": False,
            "reason": "working_memory_budget",
            "query_term_count": 0,
            "posting_visits": 0,
            "working_memory_bytes": max(construction_peak_memory, state_memory),
        }
        return result
    state = construction.get("state", {})
    if not isinstance(state, dict):
        raise InvalidRequestError("sparse construction state must be an object")
    allowed_ids: object = ()
    if callable(artifact_filter):
        selected_ids: set[str] = set()
        for art in artifact_tuple:
            validated_art = art if trusted_artifacts else validate_cached_response_artifact(art)
            if artifact_filter(validated_art):
                selected_ids.add(validated_art.get("statement_id", ""))
        allowed_ids = selected_ids
    result = search_sparse_working_set(
        state,
        text,
        validated_scope,
        limit=limit,
        max_query_terms=validated_settings.get("max_query_terms", 1),
        max_posting_visits=validated_settings.get("max_posting_visits", 1),
        max_prefix_expansions=validated_settings.get("max_prefix_expansions", 1),
        max_working_memory_bytes=remaining_memory,
        allowed_statement_ids=allowed_ids,
    )
    result["working_memory_bytes"] = max(
        construction_peak_memory,
        state_memory + result.get("working_memory_bytes", 0),
    )
    return result
