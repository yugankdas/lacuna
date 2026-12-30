"""Recovery helpers."""
from agent_harness.tasks.checkpoints import load_latest_checkpoint
from agent_harness.tasks.manager import get_recoverable_tasks, get_task_description

def get_task_for_resume(task_id: str) -> tuple[str, list[dict] | None]:
    description = get_task_description(task_id)
    if description is None:
        raise ValueError(f"Task not found: {task_id}")
    recoverable = {row[0] for row in get_recoverable_tasks()}
    if task_id not in recoverable:
        raise ValueError(f"Task is not recoverable: {task_id}")
    return description, load_latest_checkpoint(task_id)
