"""Discover capability candidates with their availability status."""
from agent_harness.capabilities.matcher import discover_candidates, match_capabilities


def discover_capabilities(query: str = "") -> dict[str, list]:
    candidates = (
        match_capabilities([query])[query].candidates
        if query else discover_candidates()
    )
    return {
        "tools": [
            item.name for item in candidates
            if item.source.startswith("tool:") and item.available
        ],
        "capabilities": [
            item.name for item in candidates
            if item.source.startswith("capability:") and item.available
        ],
        "unavailable": [
            {"name": item.name, "source": item.source, "status": item.status, "reason": item.reason}
            for item in candidates if not item.available
        ],
    }
