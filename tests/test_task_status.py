import pytest

from agent_harness.storage import database, repositories
from agent_harness.tasks import manager, recovery


@pytest.fixture
def task_database(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "tasks.sqlite3")
    database.initialize_database()


def test_clarification_status_persists_without_becoming_recoverable(task_database):
    task_id = manager.create_task("Generate a PNG tool")

    manager.update_task_status(task_id, "needs_clarification")

    with database.get_connection() as connection:
        row = connection.execute(
            "SELECT status FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
    assert row == ("needs_clarification",)
    assert task_id not in {task[0] for task in manager.get_recoverable_tasks()}
    with pytest.raises(ValueError, match="Task is not recoverable"):
        recovery.get_task_for_resume(task_id)


def test_task_status_validation_is_shared_by_manager_and_repository(task_database):
    task_id = manager.create_task("Task with an invalid status")

    with pytest.raises(ValueError, match="Invalid task status"):
        manager.update_task_status(task_id, "unknown")
    with pytest.raises(ValueError, match="Invalid task status"):
        repositories.set_task_status(task_id, "unknown")

    manager.update_task_status(task_id, "blocked")
    with database.get_connection() as connection:
        row = connection.execute(
            "SELECT status FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
    assert row == ("blocked",)


def test_awaiting_approval_task_is_available_to_the_agent_review_gate(task_database):
    task_id = manager.create_task("Create a reusable capability")

    manager.update_task_status(task_id, "awaiting_approval")

    recoverable = {task[0] for task in manager.get_recoverable_tasks()}
    assert task_id in recoverable
    description, checkpoint = recovery.get_task_for_resume(task_id)
    assert description == "Create a reusable capability"
    assert checkpoint is None
