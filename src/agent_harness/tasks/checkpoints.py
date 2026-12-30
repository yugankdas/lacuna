"""Task checkpoint operations."""
from agent_harness.storage.repositories import insert_checkpoint, fetch_latest_checkpoint

def save_checkpoint(task_id: str, messages: list[dict]) -> str:
    return insert_checkpoint(task_id, messages)

def load_latest_checkpoint(task_id: str) -> list[dict] | None:
    return fetch_latest_checkpoint(task_id)
