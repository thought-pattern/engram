"""Exact temporal-query contracts and conservative Section 9 parsing."""

from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite as math_isfinite
from re import IGNORECASE, Match as re_Match, compile as re_compile, fullmatch as re_fullmatch

from engram.constants_relation import MAX_TEMPORAL_SOURCE_BYTES, TEMPORAL_QUERY_FIELDS, TemporalAxis, TemporalQueryOperator
from engram.errors import InvalidRequestError
from engram.validation import require_available_utc_timestamp, require_text, utc_datetime

DATE_TOKEN = r"(?:\d{4}-\d{2}-\d{2}(?![-/:T\d])|\d{4}(?![-/:T]\d))"
OPTIONAL_YEAR_LEAD = r"(?:(?:the\s+)?year\s+)?"
BETWEEN_RE = re_compile(
    rf"\bbetween\s+{OPTIONAL_YEAR_LEAD}({DATE_TOKEN})\s+(?:and|to)\s+{OPTIONAL_YEAR_LEAD}({DATE_TOKEN})\b",
    IGNORECASE,
)
AS_OF_RE = re_compile(rf"\b(?:as\s+of|as\s+(?:known|recorded)\s+(?:on|at))\s+{OPTIONAL_YEAR_LEAD}({DATE_TOKEN})\b", IGNORECASE)
# A year followed by -MM or /MM is part of a full date, not the whole year.
IN_YEAR_RE = re_compile(r"\b(?:in|during)\s+(?:the\s+)?(?:year\s+)?(\d{4})\b(?![-/:T]\d)", IGNORECASE)
BEFORE_RE = re_compile(rf"\bbefore\s+{OPTIONAL_YEAR_LEAD}({DATE_TOKEN})\b", IGNORECASE)
AFTER_RE = re_compile(rf"\bafter\s+{OPTIONAL_YEAR_LEAD}({DATE_TOKEN})\b", IGNORECASE)
LATEST_RE = re_compile(r"\b(?:latest|most\s+recent)\b", IGNORECASE)
CURRENT_RE = re_compile(r"\b(?:currently|presently|at\s+present|current)\b", IGNORECASE)
NOW_RE = re_compile(r"\b(?:right\s+now|now)\b", IGNORECASE)
BARE_YEAR_RE = re_compile(r"^\s*(\d{4})\s*[?!.]?\s*$")
SYSTEM_AXIS_RE = re_compile(r"\b(?:system\s+time|transaction\s+time|as\s+(?:known|recorded))\b", IGNORECASE)
WHITESPACE_CONTROL_RE = re_compile(r"[\t\n\r\v\f]")
YEAR_PRECEDING_RE = re_compile(r"\byear\s+$", IGNORECASE)
PRECEDING_WORD_RE = re_compile(r"([^\W\d_]+)\s*-?\s*$")
PREDICATIVE_CURRENT_PRECEDING_RE = re_compile(
    r"\b(?:is|are|was|were|be|been|being|am|stays?|stayed|remains?|remained|seems?|seemed|appears?|appeared|becomes?|became)"
    r"(?:\s+(?:not|n't|still|no\s+longer|already|yet|fully|completely|entirely|most|more|very|quite))?\s+$",
    IGNORECASE,
)
INVERTED_COPULA_LEAD_RE = re_compile(r"(?:^|[?;:,])\s*(?:is|are|was|were)\s+\S", IGNORECASE)
NOUN_DETERMINER_OR_PREP_PRECEDING = {
    "a", "an", "the", "this", "that", "these", "those", "any", "some", "no", "each", "every",
    "of", "in", "into", "to", "for", "from", "with", "without", "by", "against", "under", "over", "through",
}  # fmt: skip
IMMEDIATE_FOLLOWING_WORD_RE = re_compile(r"\s+([^\W\d_]+)")
# A bare four-digit number is a year only in this range and when no unit or
# technical count word follows it: "in 1500 byte frames" and "after 2000
# requests" are quantities. Full dates (YYYY-MM-DD) are always dates. Words
# that often follow a real year ("in 1969 people...") are not listed.
PLAUSIBLE_YEARS = range(1_000, 3_000)
QUANTITY_WORDS = {
    "bit", "byte", "kb", "kib", "mb", "mib", "gb", "gib", "tb", "tib",
    "ms", "millisecond", "second", "sec", "minute", "min", "hour", "hr",
    "day", "week", "month", "year", "decade", "century",
    "hz", "khz", "mhz", "ghz", "rpm", "fps", "px", "pixel", "dpi",
    "frame", "page", "row", "column", "line", "word", "character", "char",
    "token", "item", "unit", "record", "request", "query", "step",
    "iteration", "retry", "attempt", "file", "entry", "message", "packet",
    "connection", "thread", "node", "copy",
    "percent", "%", "degree", "volt", "watt", "mah", "calorie",
    "dollar", "usd", "eur", "euro", "cent",
    "meter", "metre", "km", "cm", "mm", "mile", "foot", "feet", "ft", "inch",
    "kg", "gram", "lb", "ton", "liter", "litre", "ml",
}  # fmt: skip
NON_TEMPORAL_CURRENT_MODIFIERS = {
    "electric", "electrical", "alternating", "direct", "eddy", "leakage",
    "dark", "bias", "load", "collector", "emitter", "drain", "gate",
    "anode", "cathode", "fault", "surge", "peak", "rms",
    "ocean", "tidal", "rip", "air", "wind", "water", "river", "stream", "jet",
}  # fmt: skip
NON_NOUN_FOLLOWERS = {
    "through", "in", "into", "across", "from", "to", "of", "at", "on", "by",
    "for", "with", "without", "between", "under", "over", "around", "along",
    "within", "during", "before", "after", "since", "until", "as", "than",
    "that", "which", "who", "whom", "whose", "where", "when", "while", "if",
    "unless", "because", "and", "or", "but", "nor", "so", "yet",
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "a", "an", "the", "this", "these", "those",
    "flows", "flowing", "flowed",
}  # fmt: skip
FOLLOWING_WORD_RE = re_compile(r"\s*-?\s*([^\W\d_]+|%)")
UNRESOLVED_HEAD_RE = re_compile(
    r"\b(?:as\s+of|as\s+(?:known|recorded)\s+(?:on|at)|before|after|between|during|latest|most\s+recent|"
    r"currently|presently|at\s+present|current|right\s+now|now)\b",
    IGNORECASE,
)
CLAUSE_PUNCTUATION_RE = re_compile(r"[?.,;]")
TRAILING_CONJUNCTION_RE = re_compile(r"\s+(?:and|or|but)\s*$", IGNORECASE)


def internal_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidRequestError("temporal query confidence must be numeric")
    result = float(value)
    if not math_isfinite(result) or not 0.0 <= result <= 1.0:
        raise InvalidRequestError("temporal query confidence must be finite and from 0 through 1")
    return result


def temporal_query(
    operator: object = TemporalQueryOperator.UNSPECIFIED,
    axis: object = TemporalAxis.VALID_TIME,
    source_text: object = "",
    start: object = "",
    start_available: object = False,
    end: object = "",
    end_available: object = False,
    confidence: object = 0.0,
    resolved: object = True,
) -> dict:
    """Build one exact temporal interpretation without inferring missing bounds."""
    if not isinstance(operator, TemporalQueryOperator):
        raise InvalidRequestError("temporal query operator is unsupported")
    if not isinstance(axis, TemporalAxis):
        raise InvalidRequestError("temporal query axis is unsupported")
    if not isinstance(resolved, bool):
        raise InvalidRequestError("temporal query resolved must be a boolean")
    source = require_text(source_text, "temporal query source_text", MAX_TEMPORAL_SOURCE_BYTES, allow_empty=True)
    normalized_start, normalized_start_available = require_available_utc_timestamp(
        start, start_available, "temporal query start", maximum_bytes=64
    )
    normalized_end, normalized_end_available = require_available_utc_timestamp(
        end, end_available, "temporal query end", maximum_bytes=64
    )
    normalized_confidence = internal_confidence(confidence)
    if normalized_start_available and normalized_end_available:
        start_value = utc_datetime(normalized_start)
        end_value = utc_datetime(normalized_end)
        if start_value >= end_value:
            raise InvalidRequestError("temporal query start must be earlier than end")
    bounds = normalized_start_available, normalized_end_available
    expected_bounds = {
        TemporalQueryOperator.UNSPECIFIED: (False, False),
        TemporalQueryOperator.CURRENT: (False, False),
        TemporalQueryOperator.NOW: (False, False),
        TemporalQueryOperator.AS_OF: (True, False),
        TemporalQueryOperator.IN_YEAR: (True, True),
        TemporalQueryOperator.BEFORE: (False, True),
        TemporalQueryOperator.AFTER: (True, False),
        TemporalQueryOperator.BETWEEN: (True, True),
        TemporalQueryOperator.LATEST: (False, False),
    }
    if resolved and bounds != expected_bounds.get(operator, ()):
        raise InvalidRequestError("resolved temporal query bounds conflict with its operator")
    if not resolved and bounds != (False, False):
        raise InvalidRequestError("unresolved temporal query must not carry normalized bounds")
    if operator == TemporalQueryOperator.UNSPECIFIED:
        if source or normalized_confidence or not resolved:
            raise InvalidRequestError("unspecified temporal query must use concrete empty resolved state")
    elif not source:
        raise InvalidRequestError("explicit temporal query requires preserved source text")
    result: dict = {
        "operator": operator,
        "axis": axis,
        "source_text": source,
        "start": normalized_start,
        "start_available": normalized_start_available,
        "end": normalized_end,
        "end_available": normalized_end_available,
        "confidence": normalized_confidence,
        "resolved": resolved,
    }
    return result


def validate_temporal_query(value: object) -> dict:
    if not isinstance(value, Mapping) or set(value) != TEMPORAL_QUERY_FIELDS:
        raise InvalidRequestError("TemporalQuery has invalid fields")
    result = temporal_query(
        operator=value.get("operator", TemporalQueryOperator.UNSPECIFIED),
        axis=value.get("axis", TemporalAxis.VALID_TIME),
        source_text=value.get("source_text", ""),
        start=value.get("start", ""),
        start_available=value.get("start_available", False),
        end=value.get("end", ""),
        end_available=value.get("end_available", False),
        confidence=value.get("confidence", 0.0),
        resolved=value.get("resolved", False),
    )
    return result


def temporal_query_to_dict(value: object) -> dict[str, object]:
    current = validate_temporal_query(value)
    result = {
        "operator": current.get("operator", TemporalQueryOperator.UNSPECIFIED).value,
        "axis": current.get("axis", TemporalAxis.VALID_TIME).value,
        "source_text": current.get("source_text", ""),
        "start": current.get("start", ""),
        "start_available": current.get("start_available", False),
        "end": current.get("end", ""),
        "end_available": current.get("end_available", False),
        "confidence": current.get("confidence", 0.0),
        "resolved": current.get("resolved", False),
    }
    return result


def temporal_query_from_dict(value: object) -> dict:
    if not isinstance(value, Mapping) or set(value) != TEMPORAL_QUERY_FIELDS:
        raise InvalidRequestError("serialized TemporalQuery has invalid fields")
    try:
        operator = TemporalQueryOperator(str(value.get("operator", "")))
        axis = TemporalAxis(str(value.get("axis", "")))
    except ValueError as err:
        raise InvalidRequestError("serialized TemporalQuery enum is unsupported") from err
    result = temporal_query(
        operator=operator,
        axis=axis,
        source_text=value.get("source_text", ""),
        start=value.get("start", ""),
        start_available=value.get("start_available", False),
        end=value.get("end", ""),
        end_available=value.get("end_available", False),
        confidence=value.get("confidence", 0.0),
        resolved=value.get("resolved", False),
    )
    return result


def internal_canonical(value: datetime) -> str:
    result = value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return result


def period(value: str) -> tuple[datetime, datetime]:
    if re_fullmatch(r"\d{4}", value):
        year = int(value)
        if not 1 <= year <= 9_998:
            raise ValueError("temporal year is outside the supported range")
        result = datetime(year, 1, 1, tzinfo=UTC), datetime(year + 1, 1, 1, tzinfo=UTC)
        return result
    parsed = date.fromisoformat(value)
    start = datetime.combine(parsed, time.min, tzinfo=UTC)
    result = start, start + timedelta(days=1)
    return result


def bounded_source(text: str) -> str:
    """Keep an unresolved expression within the source_text limit on a character boundary."""
    encoded = text.encode("utf-8")
    if len(encoded) <= MAX_TEMPORAL_SOURCE_BYTES:
        return text
    result = encoded[:MAX_TEMPORAL_SOURCE_BYTES].decode("utf-8", errors="ignore").rstrip()
    return result


def is_quantity_word(word: str) -> bool:
    """Return whether a lowercased word or its regular singular form names a quantity unit."""
    stems = [word, word.removesuffix("s"), word.removesuffix("es")]
    if word.endswith("ies") and len(word) > 3:
        stems.append(f"{word[:-3]}y")
    result = any(stem in QUANTITY_WORDS for stem in stems)
    return result


def is_quantity(text: str, match: re_Match[str]) -> bool:
    """Return whether a bare four-digit number in a match reads as a quantity, not a year."""
    for group in range(1, match.re.groups + 1):
        value = match.group(group)
        if not value or not re_fullmatch(r"\d{4}", value):
            continue
        explicit_year = bool(YEAR_PRECEDING_RE.search(text[: match.start(group)]))
        following = FOLLOWING_WORD_RE.match(text, match.end(group))
        if following and is_quantity_word(following.group(1).casefold()):
            return True
        if not explicit_year and int(value) not in PLAUSIBLE_YEARS:
            return True
    return False


def is_temporal_current(text: str, match: re_Match[str]) -> bool:
    """Return whether a CURRENT_RE or UNRESOLVED_HEAD_RE match uses 'current' as a temporal modifier."""
    matched_word = match.group(0).casefold()
    if matched_word != "current":
        return True
    prefix = text[: match.start()]
    preceding = PRECEDING_WORD_RE.search(prefix)
    if preceding and preceding.group(1).casefold() in NON_TEMPORAL_CURRENT_MODIFIERS:
        return False
    following = IMMEDIATE_FOLLOWING_WORD_RE.match(text, match.end())
    if following and following.group(1).casefold() not in NON_NOUN_FOLLOWERS:
        return True
    if PREDICATIVE_CURRENT_PRECEDING_RE.search(prefix):
        return True
    prev_word = preceding.group(1).casefold() if preceding else ""
    clause_end = not following or following.group(1).casefold() in {"or", "and", "right", "now", "today", "at"}
    result = bool(
        prev_word and prev_word not in NOUN_DETERMINER_OR_PREP_PRECEDING and clause_end and INVERTED_COPULA_LEAD_RE.search(prefix)
    )
    return result


def unresolved_operator(source: str) -> TemporalQueryOperator:
    """Map an unresolved temporal clause prefix to its closest operator."""
    normalized = source.casefold()
    operator = TemporalQueryOperator.AS_OF
    for prefix, selected in (
        ("before", TemporalQueryOperator.BEFORE),
        ("after", TemporalQueryOperator.AFTER),
        ("between", TemporalQueryOperator.BETWEEN),
        ("during", TemporalQueryOperator.IN_YEAR),
        ("latest", TemporalQueryOperator.LATEST),
        ("most recent", TemporalQueryOperator.LATEST),
        ("current", TemporalQueryOperator.CURRENT),
        ("at present", TemporalQueryOperator.CURRENT),
        ("present", TemporalQueryOperator.CURRENT),
        ("right now", TemporalQueryOperator.NOW),
        ("now", TemporalQueryOperator.NOW),
    ):
        if normalized.startswith(prefix):
            operator = selected
            break
    return operator


def collect_unresolved_clauses(
    text: str,
    candidates: list[tuple[TemporalQueryOperator, re_Match[str]]],
    quantity_starts: set[int],
) -> list[tuple[TemporalQueryOperator, str]]:
    """Collect temporal heads outside recognized candidate spans and quantity phrases."""
    candidate_spans = [cand_match.span() for _, cand_match in candidates]
    clauses: list[tuple[TemporalQueryOperator, str]] = []
    covered_until = -1
    for head_match in UNRESOLVED_HEAD_RE.finditer(text):
        start = head_match.start()
        if start < covered_until or start in quantity_starts:
            continue
        if any(span_start <= start < span_end for span_start, span_end in candidate_spans):
            continue
        if not is_temporal_current(text, head_match):
            continue
        end = len(text)
        punct = CLAUSE_PUNCTUATION_RE.search(text, start)
        if punct:
            end = min(end, punct.start())
        for span_start, _ in candidate_spans:
            if start < span_start < end:
                end = span_start
        clause = TRAILING_CONJUNCTION_RE.sub("", text[start:end]).strip()
        if clause:
            clauses.append((unresolved_operator(clause), clause))
            covered_until = start + len(clause)
    return clauses


def internal_unresolved(operator: TemporalQueryOperator, axis: TemporalAxis, source: str) -> dict:
    # An unresolved expression runs to the next clause mark and can be long.
    # It is kept for diagnostics, so it is shortened rather than rejected.
    result = temporal_query(operator=operator, axis=axis, source_text=bounded_source(source), confidence=0.0, resolved=False)
    return result


def parse_temporal_query(request: object) -> dict:
    """Parse only explicit supported dates and years; retain uncertain expressions.

    Tabs and line breaks are whitespace to the request layers above, so they
    are folded to spaces here. Other control characters are still rejected.
    """
    if isinstance(request, str):
        request = WHITESPACE_CONTROL_RE.sub(" ", request)
    text = require_text(request, "temporal request", 4_096, allow_empty=False)
    axis = TemporalAxis.SYSTEM_TIME if SYSTEM_AXIS_RE.search(text) else TemporalAxis.VALID_TIME
    candidates: list[tuple[TemporalQueryOperator, re_Match[str]]] = []
    recognized_matches: list[tuple[TemporalQueryOperator, re_Match[str]]] = []
    interpretations: set[tuple] = set()
    quantity_starts: set[int] = set()
    for operator, pattern in (
        (TemporalQueryOperator.BETWEEN, BETWEEN_RE),
        (TemporalQueryOperator.AS_OF, AS_OF_RE),
        (TemporalQueryOperator.IN_YEAR, IN_YEAR_RE),
        (TemporalQueryOperator.BEFORE, BEFORE_RE),
        (TemporalQueryOperator.AFTER, AFTER_RE),
        (TemporalQueryOperator.LATEST, LATEST_RE),
        (TemporalQueryOperator.CURRENT, CURRENT_RE),
        (TemporalQueryOperator.NOW, NOW_RE),
    ):
        # Every occurrence counts: a repeated qualifier with a different bound
        # is a compound request, while an exact repeat adds nothing.
        for match in pattern.finditer(text):
            if operator == TemporalQueryOperator.CURRENT and not is_temporal_current(text, match):
                continue
            if is_quantity(text, match):
                quantity_starts.add(match.start())
                continue
            recognized_matches.append((operator, match))
            interpretation = (operator, match.groups())
            if interpretation in interpretations:
                continue
            interpretations.add(interpretation)
            candidates.append((operator, match))
    bare_year = BARE_YEAR_RE.fullmatch(text)
    if bare_year and not is_quantity(text, bare_year):
        candidates = [(TemporalQueryOperator.IN_YEAR, bare_year)]
    extra_unresolved = collect_unresolved_clauses(text, recognized_matches, quantity_starts) if not bare_year else []
    if not candidates:
        if not extra_unresolved:
            result = temporal_query()
            return result
        first_operator, first_source = extra_unresolved[0]
        combined_source = first_source if len(extra_unresolved) == 1 else " | ".join(clause for _, clause in extra_unresolved)
        result = internal_unresolved(first_operator, axis, combined_source)
        return result
    if len(candidates) != 1 or extra_unresolved:
        parts = [*(match.group(0) for _, match in candidates), *(clause for _, clause in extra_unresolved)]
        source = " | ".join(parts)
        result = internal_unresolved(candidates[0][0], axis, source)
        return result
    operator, match = candidates[0]
    source = match.group(0)
    try:
        if operator == TemporalQueryOperator.BETWEEN:
            first_start, _ = period(match.group(1))
            _, second_end = period(match.group(2))
            result = temporal_query(
                operator=operator,
                axis=axis,
                source_text=source,
                start=internal_canonical(first_start),
                start_available=True,
                end=internal_canonical(second_end),
                end_available=True,
                confidence=1.0,
            )
            return result
        if operator in {TemporalQueryOperator.AS_OF, TemporalQueryOperator.IN_YEAR}:
            period_start, period_end = period(match.group(1))
            if operator == TemporalQueryOperator.AS_OF:
                result = temporal_query(
                    operator=operator,
                    axis=axis,
                    source_text=source,
                    start=internal_canonical(period_end - timedelta(microseconds=1)),
                    start_available=True,
                    confidence=1.0,
                )
                return result
            result = temporal_query(
                operator=operator,
                axis=axis,
                source_text=source,
                start=internal_canonical(period_start),
                start_available=True,
                end=internal_canonical(period_end),
                end_available=True,
                confidence=1.0,
            )
            return result
        if operator == TemporalQueryOperator.BEFORE:
            period_start, _ = period(match.group(1))
            result = temporal_query(
                operator=operator,
                axis=axis,
                source_text=source,
                end=internal_canonical(period_start),
                end_available=True,
                confidence=1.0,
            )
            return result
        if operator == TemporalQueryOperator.AFTER:
            _, period_end = period(match.group(1))
            result = temporal_query(
                operator=operator,
                axis=axis,
                source_text=source,
                start=internal_canonical(period_end),
                start_available=True,
                confidence=1.0,
            )
            return result
    except (OverflowError, ValueError):
        result = internal_unresolved(operator, axis, source)
        return result
    result = temporal_query(operator=operator, axis=axis, source_text=source, confidence=1.0)
    return result
