"""Task lifecycle operations."""
from agent_harness.storage.repositories import (
    insert_task, set_task_status, fetch_recoverable_tasks,
    fetch_task_description, fetch_task_status,
)
from agent_harness.storage.database import TASK_STATUSES

def create_task(description: str) -> str:
    return insert_task(description)

def update_task_status(task_id: str, status: str) -> None:
    if status not in TASK_STATUSES:
        raise ValueError(f"Invalid task status: {status}")
    set_task_status(task_id, status)

def get_recoverable_tasks() -> list[tuple]:
    return fetch_recoverable_tasks()

def get_task_description(task_id: str) -> str | None:
    return fetch_task_description(task_id)

def get_task_status(task_id: str) -> str | None:
    return fetch_task_status(task_id)
