"""Deterministic working-memory accounting and cooperative checks shared by request-local operations."""

from engram.errors import WorkingMemoryExceededError


def estimate_working_bytes(value: object, seen=()) -> int:
    """Return a conservative, bounded-size estimate for request working data."""
    visited = seen if isinstance(seen, set) else set()
    if isinstance(value, str):
        result = len(value.encode("utf-8")) + 49
        return result
    if isinstance(value, bytes):
        result = len(value) + 33
        return result
    if isinstance(value, (bool, int, float)):
        result = 32
        return result
    identity = id(value)
    if identity in visited:
        result = 0
        return result
    visited.add(identity)
    if isinstance(value, dict):
        result = (
            64
            + 24 * len(value)
            + sum(estimate_working_bytes(key, visited) + estimate_working_bytes(item, visited) for key, item in value.items())
        )
        return result
    if isinstance(value, set):
        result = 64 + 16 * len(value) + sum(estimate_working_bytes(item, visited) for item in value)
        return result
    if isinstance(value, (list, tuple)):
        result = 64 + 8 * len(value) + sum(estimate_working_bytes(item, visited) for item in value)
        return result
    result = len(str(value).encode("utf-8")) + 64
    return result


def require_working_memory(estimated_bytes: int, maximum_bytes: int) -> None:
    """Raise ``WorkingMemoryExceededError`` before retaining work that exceeds a request's memory estimate."""
    if maximum_bytes and estimated_bytes > maximum_bytes:
        raise WorkingMemoryExceededError("resolution working-memory estimate exceeded")


def run_cooperative_check(check=()) -> None:
    """Run an optional resolver-owned cooperative callback."""
    if check:
        if not callable(check):
            raise ValueError("cooperative_check must be callable")
        check()
