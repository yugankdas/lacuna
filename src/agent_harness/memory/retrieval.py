"""Retrieve factual memory with explicit limits."""
from agent_harness.memory.manager import load_memory


def retrieve_memory(limit_chars: int = 4000) -> str:
    return load_memory()[:limit_chars]
