"""Experience classification and consolidation."""
from agent_harness.experience.recorder import EXPERIENCES


def classify_outcome(success: bool, recovered: bool = False) -> str:
    if success:
        return "recovered" if recovered else "successful"
    return "failed"


def consolidate_experiences(max_entries: int = 1000) -> int:
    if len(EXPERIENCES) <= max_entries:
        return 0
    removed = len(EXPERIENCES) - max_entries
    del EXPERIENCES[:removed]
    return removed
