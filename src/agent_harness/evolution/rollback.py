"""Rollback to a retained known-good implementation."""


def rollback(current: dict, previous: dict) -> dict:
    if not previous:
        raise ValueError("No known-good implementation is available")
    restored = dict(previous)
    restored["state"] = "active"
    return restored
