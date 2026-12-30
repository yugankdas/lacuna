"""Simple persistent Markdown memory."""
from agent_harness.config import MEMORY_FILE

def load_memory() -> str:
    if MEMORY_FILE.is_file():
        return MEMORY_FILE.read_text(encoding="utf-8")
    return "Nothing saved yet."

def save_memory(fact: str) -> str:
    fact = fact.strip()
    if not fact:
        raise ValueError("Memory fact cannot be empty.")
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MEMORY_FILE.open("a", encoding="utf-8") as handle:
        handle.write(f"- {fact}\n")
    return f"saved: {fact}"
