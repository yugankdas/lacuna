"""Memory consolidation safeguards."""
from pathlib import Path


def consolidate_markdown(content: str, max_chars: int = 20000) -> str:
    if len(content) <= max_chars:
        return content
    retained = content[-max_chars:]
    return "# Lacuna memory (compacted)\n" + retained
