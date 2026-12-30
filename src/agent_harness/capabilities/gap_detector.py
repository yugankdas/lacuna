"""Availability-aware capability gap classification."""
from agent_harness.capabilities.matcher import analyze_capabilities
from agent_harness.capabilities.models import CapabilityAnalysis, CapabilityGap

KNOWN_GAP_TYPES = {
    "missing tool",
    "capability unavailable",
    "missing dependency",
    "insufficient permission",
    "inadequate performance",
    "knowledge gap",
    "external resource limitation",
}


def detect_gaps(
    objective: str,
    analysis: CapabilityAnalysis | None = None,
) -> list[CapabilityGap]:
    """Return gaps from the same discovery/matching analysis used by callers."""
    return list((analysis or analyze_capabilities(objective)).gaps)
