import asyncio
import hashlib
import json
import stat

import pytest
from fastapi.testclient import TestClient

from agent_harness.approval.manager import submit_for_approval
from agent_harness.invention.models import Invention
from agent_harness.storage import database
from agent_harness.storage.repositories import (
    fetch_invention,
    insert_execution_trace,
    insert_invention,
    insert_validation_report,
)
from agent_harness.runtime import agent as runtime_agent
from agent_harness.tasks.manager import (
    create_task,
    get_task_status,
    update_task_status,
)
from agent_harness.validation.validator import ValidationReport
from agent_harness.web import app as web_app
from agent_harness.web.app import app
from agent_harness.tools import registry
from agent_harness.tools.models import Tool


async def _no_mcp_tools(_stack):
    return []


async def _fake_mcp_tools(_stack):
    registry.register_tool(Tool(
        name="mcp_test_fetch",
        description="Fetch a URL for an API contract test.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        source="mcp:test",
        executor=lambda: "test result",
    ))
    return ["mcp_test_fetch"]


@pytest.fixture
def api_client(tmp_path, monkeypatch, request):
    previous_registry = registry.TOOL_REGISTRY.copy()
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "lacuna.db")
    monkeypatch.setattr(
        web_app,
        "connect_mcp",
        getattr(request, "param", _no_mcp_tools),
    )
    registry.TOOL_REGISTRY.clear()
    web_app._TASK_RUNS.clear()
    with TestClient(app) as client:
        yield client
    registry.TOOL_REGISTRY.clear()
    registry.TOOL_REGISTRY.update(previous_registry)
    web_app._TASK_RUNS.clear()


def _insert_awaiting_invention():
    source = "def run(value):\n    return value\n"
    invention_id = "web-test-invention"
    invention = Invention(
        kind="tool",
        name="web_test_tool",
        rationale="API contract fixture",
        specification={
            "description": "A test tool.",
            "inputs": {"type": "object"},
            "outputs": {"type": "object"},
        },
        implementation=source,
        state="awaiting_approval",
        invention_id=invention_id,
    )
    insert_invention(invention)
    insert_validation_report(ValidationReport(
        invention_id=invention_id,
        version=1,
        requirements=["returns input"],
        test_results={"passed": True, "trusted_tests_passed": 1},
        security_results={"findings": []},
        performance={},
        overall_assessment="passed",
        timestamp="2025-01-01T00:00:00+00:00",
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    ))
    submit_for_approval(invention_id, 1)
    return invention_id


def test_read_endpoints_return_records_from_temporary_database(api_client):
    task_id = create_task("Inspect the fixture data.")
    invention_id = _insert_awaiting_invention()
    plan_id = "web-test-plan"
    timestamp = "2025-01-01T00:00:00+00:00"
    with database.get_connection() as connection:
        connection.execute(
            """INSERT INTO autonomous_plans
               (plan_id, task_id, objective, decision, status, plan_json,
                created_at, updated_at)
               VALUES (?, ?, ?, 'execute', 'completed', ?, ?, ?)""",
            (
                plan_id,
                task_id,
                "Inspect the fixture data.",
                json.dumps({"plan_id": plan_id, "task_id": task_id}),
                timestamp,
                timestamp,
            ),
        )
    insert_execution_trace(
        plan_id,
        task_id,
        "web_tool",
        {"message": "read_file completed.", "level": "success"},
    )

    state = api_client.get("/api/state")
    approvals = api_client.get("/api/approvals")
    history = api_client.get("/api/history")
    detail = api_client.get(f"/api/inventions/{invention_id}/1")
    capabilities = api_client.get("/api/capabilities")

    assert state.status_code == approvals.status_code == 200
    assert history.status_code == detail.status_code == capabilities.status_code == 200
    assert state.json()["counts"]["approvals"] == 1
    assert state.json()["counts"]["inventions"] == 1
    assert task_id in {task["task_id"] for task in history.json()["tasks"]}
    assert history.json()["autonomous_plans"][0]["plan_id"] == plan_id
    assert history.json()["invention_batches"] == []
    task = next(item for item in history.json()["tasks"] if item["task_id"] == task_id)
    assert task["plan_id"] == plan_id
    assert task["log"][0]["message"] == "read_file completed."
    assert approvals.json()["items"][0]["invention"]["state"] == "awaiting_approval"
    assert detail.json()["implementation"].startswith("def run")
    assert detail.json()["artifact_sha256"] == hashlib.sha256(
        b"def run(value):\n    return value\n"
    ).hexdigest()
    assert capabilities.json()["capabilities"]


@pytest.mark.parametrize("api_client", [_fake_mcp_tools], indirect=True)
def test_web_startup_registers_configured_mcp_tools(api_client):
    response = api_client.get("/api/capabilities")

    assert response.status_code == 200
    names = {item["name"] for item in response.json()["capabilities"]}
    assert "mcp_test_fetch" in names


def test_groq_api_key_can_be_configured_without_returning_the_secret(
    api_client, monkeypatch, tmp_path
):
    api_key = "gsk-test-only-not-a-real-key"
    created_clients = []
    monkeypatch.setattr(web_app.config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime_agent, "client", None)
    monkeypatch.setattr(runtime_agent, "API_KEY", None)
    monkeypatch.setattr(web_app.config, "API_KEY", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def fake_client(**kwargs):
        created_clients.append(kwargs)
        return object()

    monkeypatch.setattr(web_app, "AsyncGroq", fake_client)

    assert api_client.get("/api/settings/groq-key").json() == {
        "configured": False
    }
    response = api_client.put(
        "/api/settings/groq-key",
        json={"api_key": api_key},
    )

    assert response.status_code == 200
    assert response.json() == {"configured": True}
    assert api_key not in response.text
    assert runtime_agent.client is not None
    assert created_clients[0]["api_key"] == api_key
    assert created_clients[0]["max_retries"] == 0
    env_file = tmp_path / ".env"
    assert "GROQ_API_KEY=" in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600


def test_approval_and_activation_are_separate_explicit_actions(api_client):
    invention_id = _insert_awaiting_invention()

    activation = api_client.post(
        f"/api/inventions/{invention_id}/1/activate",
        json={},
    )
    assert activation.status_code == 409
    assert fetch_invention(invention_id, 1)["state"] == "awaiting_approval"

    approval = api_client.post(
        f"/api/inventions/{invention_id}/1/approve",
        json={"reason": "Reviewed in API contract test."},
    )
    assert approval.status_code == 200
    assert approval.json()["state"] == "approved"
    assert fetch_invention(invention_id, 1)["state"] == "approved"
    assert all(
        item["name"] != "web_test_tool"
        for item in api_client.get("/api/capabilities").json()["capabilities"]
    )


def test_rejection_is_available_in_web_approval_flow(api_client):
    invention_id = _insert_awaiting_invention()

    response = api_client.post(
        f"/api/inventions/{invention_id}/1/reject",
        json={"reason": "Does not meet the requested contract."},
    )

    assert response.status_code == 200
    assert response.json()["action"] == "reject"
    assert response.json()["decision"] == "rejected"
    assert response.json()["state"] == "rejected"
    assert fetch_invention(invention_id, 1)["state"] == "rejected"
    assert api_client.post(
        f"/api/inventions/{invention_id}/1/activate",
        json={},
    ).status_code == 409


def test_task_run_retention_preserves_active_and_subscribed_runs(
    api_client, monkeypatch
):
    monkeypatch.setattr(web_app, "_MAX_RETAINED_TASK_RUNS", 1)
    oldest = web_app._TaskRun(task_id="oldest", finished=True)
    oldest.subscribers.add(asyncio.Queue())
    retained = web_app._TaskRun(task_id="retained", finished=True)
    active = web_app._TaskRun(task_id="active")
    web_app._TASK_RUNS.update({
        oldest.task_id: oldest,
        retained.task_id: retained,
        active.task_id: active,
    })

    web_app._prune_task_runs()
    assert set(web_app._TASK_RUNS) == {"oldest", "retained", "active"}

    oldest.subscribers.clear()
    web_app._prune_task_runs()
    assert set(web_app._TASK_RUNS) == {"retained", "active"}


def test_task_submission_streams_runtime_events(api_client, monkeypatch, tmp_path):
    workspace_file = tmp_path / "calendar.ics"
    workspace_file.write_text("BEGIN:VCALENDAR\nEND:VCALENDAR\n")
    monkeypatch.setattr(web_app, "WORKSPACE", tmp_path)
    captured = {}

    async def fake_run_agent(prompt, task_id, invocation_source, event_callback):
        captured["prompt"] = prompt
        event_callback({
            "event_type": "capability-match",
            "task_id": task_id,
            "plan_id": None,
            "message": "read_file matched.",
            "details": {"capability": "read_file"},
        })
        update_task_status(task_id, "completed")
        return "Task completed."

    monkeypatch.setattr(web_app, "run_agent", fake_run_agent)
    submitted = api_client.post(
        "/api/tasks",
        json={
            "prompt": "Read the fixture.",
            "workspace_file": "workspace/calendar.ics",
        },
    )
    assert submitted.status_code == 202
    task_id = submitted.json()["task_id"]

    stream = api_client.get(f"/api/tasks/{task_id}/stream")

    assert stream.status_code == 200
    assert "calendar.ics" in captured["prompt"]
    assert "event: capability-match" in stream.text
    assert "event: assistant" in stream.text
    assert "Task completed." in stream.text
    data = [
        json.loads(line.removeprefix("data: "))
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert {item["task_id"] for item in data} == {task_id}


def test_running_task_can_be_cancelled_without_restarting_server(
    api_client, monkeypatch
):
    async def wait_until_cancelled(*_args, **_kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr(web_app, "run_agent", wait_until_cancelled)
    submitted = api_client.post(
        "/api/tasks",
        json={"prompt": "Run a task that can be stopped."},
    )
    task_id = submitted.json()["task_id"]

    cancelled = api_client.post(f"/api/tasks/{task_id}/cancel")
    stream = api_client.get(f"/api/tasks/{task_id}/stream")

    assert cancelled.status_code == 200
    assert cancelled.json() == {"task_id": task_id, "status": "cancelled"}
    assert get_task_status(task_id) == "cancelled"
    assert "event: cancelled" in stream.text
    assert "You can enter another prompt." in stream.text


def test_blocked_task_stream_reports_failure_not_success(api_client, monkeypatch):
    async def fake_run_agent(prompt, task_id, invocation_source, event_callback):
        update_task_status(task_id, "blocked")
        return "Planning blocked after a provider rate limit."

    monkeypatch.setattr(web_app, "run_agent", fake_run_agent)
    submitted = api_client.post(
        "/api/tasks",
        json={"prompt": "Read the calendar file."},
    )
    task_id = submitted.json()["task_id"]

    stream = api_client.get(f"/api/tasks/{task_id}/stream")

    assert stream.status_code == 200
    assert "event: error" in stream.text
    assert "event: assistant" not in stream.text
    assert "Planning blocked after a provider rate limit." in stream.text
    events = [
        json.loads(line.removeprefix("data: "))
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    error = next(item for item in events if item["event_type"] == "error")
    complete = next(item for item in events if item["event_type"] == "complete")
    assert error["level"] == "error"
    assert error["details"]["status"] == "blocked"
    assert complete["details"]["status"] == "blocked"
