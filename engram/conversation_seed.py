"""Packaged conversational STATIC data for host-owned Engram processes."""

from importlib.resources import files
from json import JSONDecodeError as json_JSONDecodeError, loads as json_loads
from pathlib import Path

DEFAULT_CONVERSATION_SEED_RESOURCE = "data/seed.json"


def conversation_seed_pairs_from_text(text: str) -> list[dict]:
    """Decode one closed conversation-seed document into copied pair records."""
    if not isinstance(text, str):
        raise ValueError("conversation seed must be JSON text")
    try:
        data = json_loads(text)
    except json_JSONDecodeError as err:
        raise ValueError(f"conversation seed is invalid JSON: {err.msg}") from err
    if not isinstance(data, dict) or set(data) != {"pairs"}:
        raise ValueError("conversation seed must be an object containing only pairs")
    raw_pairs = data.get("pairs", [])
    if not isinstance(raw_pairs, list):
        raise ValueError("conversation seed pairs must be a list")
    if not all(isinstance(pair, dict) for pair in raw_pairs):
        raise ValueError("each conversation seed pair must be an object")
    result = [dict(pair) for pair in raw_pairs]
    return result


def load_bundled_conversation_pairs() -> list[dict]:
    """Load the package-owned default conversational corpus."""
    resource = files("engram").joinpath(DEFAULT_CONVERSATION_SEED_RESOURCE)
    result = conversation_seed_pairs_from_text(resource.read_text(encoding="utf-8"))
    return result


def load_conversation_pairs(path: str = "") -> list[dict]:
    """Load a host-selected corpus or the bundled default when path is empty."""
    if not isinstance(path, str):
        raise ValueError("conversation seed path must be a string")
    if not path:
        bundled = load_bundled_conversation_pairs()
        return bundled
    selected = Path(path)
    try:
        text = selected.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as err:
        raise ValueError(f"could not read conversation seed: {selected}") from err
    result = conversation_seed_pairs_from_text(text)
    return result


def text_guarantees_output(value: object) -> bool:
    """Return whether authored template text contains literal non-whitespace characters outside variable tokens."""
    if not isinstance(value, str) or not value:
        return False
    depth = 0
    position = 0
    length = len(value)
    while position < length:
        character = value[position]
        if character == "\\" and position + 1 < length:
            escaped = value[position + 1]
            if depth == 0 and not escaped.isspace():
                return True
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth = max(0, depth - 1)
        elif depth == 0 and not character.isspace():
            return True
        position += 1
    return False


def condition_guarantees_output(condition: object) -> bool:
    """Return whether a conditional template guarantees nonempty output on every reachable branch."""
    if not isinstance(condition, dict):
        return False
    if "exists" in condition or "missing" in condition:
        return template_guarantees_output(condition.get("exists", "")) and template_guarantees_output(condition.get("missing", ""))
    if "pattern" in condition:
        return template_guarantees_output(condition.get("match", "")) and template_guarantees_output(condition.get("nomatch", ""))
    branches = condition.get("branches", [])
    if not isinstance(branches, list) or not branches:
        return False
    for case in branches:
        if not isinstance(case, dict):
            return False
        if "value" in case:
            if not template_guarantees_output(case.get("then", "")):
                return False
        elif "then" in case:
            return template_guarantees_output(case.get("then", ""))
        else:
            return False
    return False


def template_guarantees_output(template: object) -> bool:
    """Return whether a template string or structured template dict guarantees nonempty output."""
    if isinstance(template, str):
        return text_guarantees_output(template)
    if not isinstance(template, dict) or not template:
        return False
    if "text" in template:
        return text_guarantees_output(template.get("text", ""))
    if "random" in template:
        choices = template.get("random", [])
        return isinstance(choices, list) and bool(choices) and all(template_guarantees_output(choice) for choice in choices)
    if "condition" in template:
        return condition_guarantees_output(template.get("condition", {}))
    if "sequence" in template:
        items = template.get("sequence", [])
        return isinstance(items, list) and any(template_guarantees_output(item) for item in items)
    return False


def require_conversation_catch_all(pairs: list[dict]) -> None:
    """Require an unscoped deterministic '*' wildcard needed for non-empty MCP replies."""
    if not isinstance(pairs, list):
        raise ValueError("conversation seed pairs must be a list")
    has_unscoped_catch_all = False
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        pattern = pair.get("pattern", "")
        topic = pair.get("topic", "")
        that = pair.get("that", "")
        response = pair.get("response", "")
        template = pair.get("template", {})
        is_star = isinstance(pattern, str) and pattern.strip() == "*"
        unscoped = not (isinstance(topic, str) and topic.strip()) and not (isinstance(that, str) and that.strip())
        if isinstance(template, dict) and template:
            has_output = template_guarantees_output(template)
        else:
            has_output = text_guarantees_output(response)
        if is_star and unscoped and has_output:
            has_unscoped_catch_all = True
            break
    if not has_unscoped_catch_all:
        raise ValueError("conversational MCP static data requires an unscoped '*' catch-all pattern")
