"""FastAPI adapter for the Lacuna runtime and persisted workspace state."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid
from typing import Any

from dotenv import set_key
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from groq import AsyncGroq
from jsonschema import ValidationError as JSONSchemaValidationError
from jsonschema import validate as validate_json
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent_harness import config
from agent_harness.approval.manager import approve, list_approval_queue, reject
from agent_harness.config import WORKSPACE
from agent_harness.invention.groq_retry import reset_provider_rate_limit_state
from agent_harness.invention.activation import (
    activate_invention,
    load_active_inventions,
)
from agent_harness.runtime import agent as runtime_agent
from agent_harness.runtime.agent import run_agent
from agent_harness.storage.database import initialize_database
from agent_harness.storage.repositories import (
    fetch_execution_traces,
    fetch_invention,
    fetch_latest_approval,
    fetch_task_record,
    fetch_task_status,
    fetch_validation_report,
    insert_execution_trace,
    list_autonomous_plans,
    list_invention_batches,
    list_inventions,
    list_invention_versions,
    list_tasks,
)
from agent_harness.tasks.manager import create_task, update_task_status
from agent_harness.tools.executor import call_tool
from agent_harness.tools.local_tools import register_local_tools
from agent_harness.tools.mcp_tools import connect_mcp
from agent_harness.tools.registry import (
    get_tool,
    list_tools,
    unregister_tool,
)
from agent_harness.web.contracts import (
    APIState,
    ApprovalActionRequest,
    ApprovalActionResult,
    ApprovalListItem,
    ApprovalQueue,
    CapabilityContract,
    CapabilityList,
    HistoryResponse,
    InventionDetail,
    InventionSummary,
    GroqAPIKeyRequest,
    GroqAPIKeyStatus,
    QuickTestRequest,
    QuickTestResult,
    StateCounts,
    TaskRequest,
    TaskSubmission,
    TaskSummary,
    TraceEventContract,
)


@dataclass
class _TaskRun:
    task_id: str
    plan_id: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue] = field(default_factory=set)
    finished: bool = False
    task: asyncio.Task | None = None


_TASK_RUNS: dict[str, _TaskRun] = {}
_MAX_RETAINED_TASK_RUNS = 100
_STARTUP_WARNINGS: list[str] = []
_WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


def _level_for(event_type: str, details: dict[str, Any]) -> str:
    if event_type in {"error", "capability-gap"}:
        return "error" if event_type == "error" else "warning"
    if event_type == "tool" and details.get("success") is False:
        return "error"
    if event_type in {"assistant", "tool"}:
        return "success"
    return "info"


def _record_event(
    run: _TaskRun,
    event_type: str,
    message: str,
    *,
    plan_id: str | None = None,
    details: dict[str, Any] | None = None,
    level: str | None = None,
) -> dict[str, Any]:
    if plan_id:
        run.plan_id = plan_id
    event = {
        "trace_id": str(uuid.uuid4()),
        "task_id": run.task_id,
        "plan_id": plan_id or run.plan_id,
        "event_type": event_type,
        "level": level or _level_for(event_type, details or {}),
        "message": message,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    if run.plan_id:
        event["trace_id"] = insert_execution_trace(
            run.plan_id,
            run.task_id,
            f"web_{event_type}",
            {
                "message": event["message"],
                "level": event["level"],
                "details": event["details"],
            },
        )
    run.events.append(event)
    for subscriber in tuple(run.subscribers):
        subscriber.put_nowait(event)
    return event


def _finish_run(run: _TaskRun) -> None:
    if run.finished:
        return
    run.finished = True
    for subscriber in tuple(run.subscribers):
        subscriber.put_nowait(None)
    _prune_task_runs()


def _prune_task_runs() -> None:
    retained = sum(run.finished for run in _TASK_RUNS.values())
    if retained <= _MAX_RETAINED_TASK_RUNS:
        return
    for task_id, run in tuple(_TASK_RUNS.items()):
        if not run.finished:
            continue
        if run.subscribers:
            break
        del _TASK_RUNS[task_id]
        retained -= 1
        if retained <= _MAX_RETAINED_TASK_RUNS:
            break


def _finish_cancelled_run(run: _TaskRun) -> None:
    if run.finished:
        return
    if fetch_task_status(run.task_id) != "cancelled":
        update_task_status(run.task_id, "cancelled")
    _record_event(
        run,
        "cancelled",
        "Task stopped. You can enter another prompt.",
        details={"status": "cancelled"},
        level="warning",
    )
    _finish_run(run)


def _summary(invention: dict) -> InventionSummary:
    return InventionSummary(
        invention_id=invention["invention_id"],
        kind=invention.get("kind") or "tool",
        name=invention.get("name") or invention["invention_id"],
        rationale=invention.get("rationale") or "",
        state=invention.get("state") or "unknown",
        version=invention["version"],
        created_at=invention.get("created_at") or "",
        updated_at=invention.get("updated_at") or "",
    )


def _validation_status(report: dict | None) -> str:
    return str(report.get("overall_assessment", "not_run")) if report else "not_run"


def _validation_environment(report: dict | None) -> str:
    if report is None:
        return "unavailable"
    test_results = report.get("test_results")
    if isinstance(test_results, dict):
        for key in ("environment", "sandbox", "container_runtime"):
            value = test_results.get(key)
            if isinstance(value, str) and value:
                return value
    return "not recorded"


def _trace_contract(
    trace: dict,
    task_id: str | None = None,
) -> TraceEventContract:
    details = trace.get("details") or {}
    if not isinstance(details, dict):
        details = {"value": details}
    event_type = trace.get("event_type", "trace")
    message = details.get("message", event_type.replace("_", " "))
    resolved_task_id = trace.get("task_id") or task_id
    if not resolved_task_id:
        raise ValueError(f"Trace {trace.get('trace_id', '<unknown>')} has no task ID.")
    return TraceEventContract(
        trace_id=trace["trace_id"],
        task_id=resolved_task_id,
        plan_id=trace.get("plan_id"),
        event_type=event_type.removeprefix("web_"),
        level=details.get("level", "info"),
        message=str(message),
        created_at=trace["created_at"],
        details=details.get("details", details),
    )


def _workspace_files() -> list[str]:
    if not WORKSPACE.is_dir():
        return []
    files = []
    for path in WORKSPACE.rglob("*"):
        relative = path.relative_to(WORKSPACE)
        if path.is_file() and not any(
            part.startswith(".") for part in relative.parts
        ):
            files.append(relative.as_posix())
    return sorted(files)[:200]


def _task_summaries(records: list[dict]) -> list[TaskSummary]:
    plans = list_autonomous_plans(limit=100)
    batches = list_invention_batches(limit=100)
    plan_by_task = {item["task_id"]: item for item in plans}
    batch_by_task: dict[str, str] = {}
    for item in batches:
        batch_by_task.setdefault(item["task_id"], item["batch_id"])
    result = []
    for task in records:
        plan = plan_by_task.get(task["task_id"])
        result.append(TaskSummary(
            task_id=task["task_id"],
            objective=task["description"],
            status=task["status"],
            created_at=task["created_at"],
            updated_at=task["updated_at"],
            plan_id=plan.get("plan_id") if plan else None,
            batch_id=batch_by_task.get(task["task_id"]),
            log=[
                _trace_contract(trace, task["task_id"])
                for trace in fetch_execution_traces(task["task_id"], limit=100)
            ],
        ))
    return result


def _approval_items() -> list[ApprovalListItem]:
    queue = {
        (record.invention_id, record.version): record
        for record in list_approval_queue()
    }
    items = []
    for invention in list_invention_versions():
        key = (invention["invention_id"], invention["version"])
        approval = fetch_latest_approval(*key)
        if key in queue:
            record = queue[key]
            decision = record.decision.value
            reason = record.reason
        else:
            decision = approval["decision"] if approval else None
            reason = approval["reason"] if approval else ""
        report = fetch_validation_report(*key)
        items.append(ApprovalListItem(
            invention=_summary(invention),
            decision=decision,
            reason=reason or "",
            validation_status=_validation_status(report),
        ))
    return items


def _get_invention_or_404(invention_id: str, version: int) -> dict:
    invention = fetch_invention(invention_id, version)
    if invention is None:
        raise HTTPException(status_code=404, detail="Invention version not found.")
    return invention


def _safe_workspace_file(value: str) -> str:
    normalized = value.replace("\\", "/").strip()
    parts = Path(normalized).parts
    if Path(normalized).is_absolute() or ".." in parts:
        raise HTTPException(
            status_code=400,
            detail="workspace_file must be a relative path inside the workspace.",
        )
    if parts and parts[0].lower() == "workspace":
        normalized = "/".join(parts[1:])
    resolved = (WORKSPACE / normalized).resolve()
    try:
        relative = resolved.relative_to(WORKSPACE.resolve())
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="workspace_file must remain inside the workspace.",
        ) from exc
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Workspace file not found.")
    return relative.as_posix()


def _stored_run(task_id: str) -> _TaskRun | None:
    record = fetch_task_record(task_id)
    if record is None:
        return None
    run = _TaskRun(task_id=task_id)
    _record_event(
        run,
        "task-trace",
        f"Task {record['status']}.",
        level="info",
        details={"status": record["status"]},
    )
    for trace in fetch_execution_traces(task_id, limit=500):
        contract = _trace_contract(trace, task_id)
        if contract.plan_id:
            run.plan_id = contract.plan_id
        run.events.append(contract.model_dump())
    run.finished = True
    return run


def _sse(event: dict[str, Any]) -> str:
    name = str(event["event_type"]).replace("_", "-")
    return (
        f"id: {event['trace_id']}\n"
        f"event: {name}\n"
        f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    initialize_database()
    register_local_tools()
    _STARTUP_WARNINGS.clear()
    try:
        load_active_inventions()
    except (ValueError, sqlite3.Error) as exc:
        _STARTUP_WARNINGS.append(
            f"Active inventions could not be loaded; execution remains fail-closed: {exc}"
        )
    async with AsyncExitStack() as stack:
        prior_tool_names = {tool.name for tool in list_tools()}
        mcp_tool_names = []
        try:
            mcp_tool_names = await connect_mcp(stack)
        except Exception as exc:
            for tool in list_tools():
                if (
                    tool.name not in prior_tool_names
                    and tool.source.startswith("mcp:")
                ):
                    unregister_tool(tool.name)
            warning = f"MCP tools could not be connected; local tools remain available: {exc}"
            _STARTUP_WARNINGS.append(warning)
            print(f"[mcp-warning] {warning}")
        try:
            yield
        finally:
            for name in mcp_tool_names:
                tool = get_tool(name)
                if tool is not None and tool.source.startswith("mcp:"):
                    unregister_tool(name)


app = FastAPI(title="Lacuna API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/state", response_model=APIState)
def get_state() -> APIState:
    approvals = list_approval_queue()
    inventions = list_inventions()
    recent = _task_summaries(list_tasks(limit=10))
    return APIState(
        counts=StateCounts(
            approvals=len(approvals),
            inventions=len(inventions),
            registered_tools=len(list_tools()),
            recent_tasks=len(recent),
        ),
        recent_tasks=recent,
        workspace_files=_workspace_files(),
        startup_warnings=list(_STARTUP_WARNINGS),
    )


@app.get("/api/settings/groq-key", response_model=GroqAPIKeyStatus)
def get_groq_api_key_status() -> GroqAPIKeyStatus:
    return GroqAPIKeyStatus(configured=runtime_agent.client is not None)


@app.put("/api/settings/groq-key", response_model=GroqAPIKeyStatus)
def configure_groq_api_key(request: GroqAPIKeyRequest) -> GroqAPIKeyStatus:
    api_key = request.api_key.get_secret_value().strip()
    if not api_key:
        raise HTTPException(status_code=422, detail="API key must not be empty.")

    env_path = config.PROJECT_ROOT / ".env"
    try:
        env_path.parent.mkdir(parents=True, exist_ok=True)
        if env_path.is_symlink():
            raise OSError("Project .env must not be a symbolic link.")
        if not env_path.exists():
            descriptor = os.open(
                env_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            os.close(descriptor)
        set_key(str(env_path), "GROQ_API_KEY", api_key, quote_mode="always")
        os.chmod(env_path, 0o600)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not securely save the API key to the project .env file.",
        ) from exc

    os.environ["GROQ_API_KEY"] = api_key
    config.API_KEY = api_key
    runtime_agent.API_KEY = api_key
    runtime_agent.client = AsyncGroq(
        api_key=api_key,
        timeout=45.0,
        max_retries=0,
    )
    reset_provider_rate_limit_state()
    return GroqAPIKeyStatus(configured=True)


@app.get("/api/approvals", response_model=ApprovalQueue)
def get_approvals() -> ApprovalQueue:
    return ApprovalQueue(items=_approval_items())


@app.get(
    "/api/inventions/{invention_id}/{version}",
    response_model=InventionDetail,
)
def get_invention(invention_id: str, version: int) -> InventionDetail:
    invention = _get_invention_or_404(invention_id, version)
    report = fetch_validation_report(invention_id, version)
    approval = fetch_latest_approval(invention_id, version)
    source = invention.get("implementation") or ""
    validation_status = _validation_status(report)
    return InventionDetail(
        invention=_summary(invention),
        approval=(
            {
                **approval,
                "invention_id": invention_id,
                "version": version,
            }
            if approval
            else None
        ),
        specification=invention.get("specification") or {},
        implementation=source,
        artifact_sha256=invention.get("artifact_sha256")
        or hashlib.sha256(source.encode("utf-8")).hexdigest(),
        validation={
            "status": validation_status,
            "environment": _validation_environment(report),
            "summary": (
                "Validation report passed."
                if validation_status == "passed"
                else f"Validation status: {validation_status}."
            ),
        },
        validation_report=report,
    )


@app.post(
    "/api/inventions/{invention_id}/{version}/approve",
    response_model=ApprovalActionResult,
)
def approve_invention(
    invention_id: str,
    version: int,
    request: ApprovalActionRequest,
) -> ApprovalActionResult:
    _get_invention_or_404(invention_id, version)
    try:
        record = approve(invention_id, request.reason, version=version)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    invention = _get_invention_or_404(invention_id, version)
    return ApprovalActionResult(
        invention_id=invention_id,
        version=version,
        action="approve",
        decision=record.decision.value,
        state=invention["state"],
        message="Approved. Activation remains a separate explicit action.",
    )


@app.post(
    "/api/inventions/{invention_id}/{version}/reject",
    response_model=ApprovalActionResult,
)
def reject_invention(
    invention_id: str,
    version: int,
    request: ApprovalActionRequest,
) -> ApprovalActionResult:
    _get_invention_or_404(invention_id, version)
    try:
        record = reject(invention_id, request.reason, version=version)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    invention = _get_invention_or_404(invention_id, version)
    return ApprovalActionResult(
        invention_id=invention_id,
        version=version,
        action="reject",
        decision=record.decision.value,
        state=invention["state"],
        message="Rejected. This invention version cannot be activated.",
    )


@app.post(
    "/api/inventions/{invention_id}/{version}/activate",
    response_model=ApprovalActionResult,
)
def activate_approved_invention(
    invention_id: str,
    version: int,
    request: ApprovalActionRequest,
) -> ApprovalActionResult:
    del request
    _get_invention_or_404(invention_id, version)
    try:
        activate_invention(invention_id, version=version)
    except ValueError as exc:
        if "Docker or Podman is required" in str(exc):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    invention = _get_invention_or_404(invention_id, version)
    return ApprovalActionResult(
        invention_id=invention_id,
        version=version,
        action="activate",
        decision="approved",
        state=invention["state"],
        message="The approved invention version is active.",
    )


@app.get("/api/capabilities", response_model=CapabilityList)
def get_capabilities() -> CapabilityList:
    capabilities = []
    for tool in list_tools(enabled_only=True):
        capabilities.append(CapabilityContract(
            capability_id=tool.name,
            name=tool.name,
            description=tool.description,
            category="tool",
            source="invented" if tool.source == "invention" else "built_in",
            state="active" if tool.enabled else "disabled",
            version=tool.version,
            execution_policy=tool.execution_policy,
            input_schema=tool.parameters,
            output_schema=tool.output_expectations or {},
            supported_operations=tool.supported_operations or [],
        ))
    return CapabilityList(capabilities=capabilities)


@app.post(
    "/api/capabilities/{capability_id}/test",
    response_model=QuickTestResult,
)
async def test_capability(
    capability_id: str,
    request: QuickTestRequest,
) -> QuickTestResult:
    tool = get_tool(capability_id)
    if tool is None:
        raise HTTPException(status_code=404, detail="Capability not found.")
    if not tool.enabled or tool.execution_policy == "disabled":
        raise HTTPException(status_code=409, detail="Capability is disabled.")
    if tool.execution_policy == "approval":
        raise HTTPException(
            status_code=409,
            detail="Approval-gated capabilities cannot run from a quick test.",
        )
    try:
        validate_json(instance=request.inputs, schema=tool.parameters)
    except JSONSchemaValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    result = await call_tool(capability_id, request.inputs)
    if not result.success:
        raise HTTPException(
            status_code=502,
            detail={
                "error_type": result.error_type,
                "message": result.content,
            },
        )
    try:
        output = json.loads(result.content)
        if not isinstance(output, dict):
            output = {"result": output}
    except (json.JSONDecodeError, TypeError):
        output = {"result": result.content}
    return QuickTestResult(
        success=True,
        output=output,
        duration_ms=max(0, round(result.duration_ms)),
    )


@app.get("/api/history", response_model=HistoryResponse)
def get_history() -> HistoryResponse:
    return HistoryResponse(
        tasks=_task_summaries(list_tasks(limit=100)),
        autonomous_plans=list_autonomous_plans(limit=100),
        invention_batches=list_invention_batches(limit=100),
    )


@app.post("/api/tasks", response_model=TaskSubmission, status_code=202)
async def submit_task(request: TaskRequest) -> TaskSubmission:
    if not request.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt must not be empty.")
    prompt = request.prompt.strip()
    if request.workspace_file:
        relative = _safe_workspace_file(request.workspace_file)
        prompt = (
            f"{prompt}\n\nUse the existing workspace file `{relative}` as the input."
        )
    task_id = create_task(prompt)
    run = _TaskRun(task_id=task_id)
    _TASK_RUNS[task_id] = run
    _record_event(
        run,
        "task-trace",
        "Task created from web input.",
        details={"source": "web", "action": "created"},
    )

    async def execute() -> None:
        try:
            answer = await run_agent(
                prompt,
                task_id=task_id,
                invocation_source="web",
                event_callback=lambda event: _record_event(
                    run,
                    event["event_type"],
                    event["message"],
                    plan_id=event.get("plan_id"),
                    details=event.get("details"),
                ),
            )
            task_status = fetch_task_status(task_id)
            if answer:
                if task_status in {"blocked", "failed"}:
                    _record_event(
                        run,
                        "error",
                        answer,
                        details={"status": task_status},
                        level="error",
                    )
                else:
                    _record_event(run, "assistant", answer, level="success")
            _record_event(
                run,
                "complete",
                "Task execution finished.",
                details={"status": task_status},
            )
        except asyncio.CancelledError:
            _finish_cancelled_run(run)
        except Exception as exc:
            try:
                if fetch_task_status(task_id) == "running":
                    update_task_status(task_id, "failed")
            except ValueError as status_error:
                exc = RuntimeError(
                    f"{exc}; additionally failed to mark task failed: {status_error}"
                )
            _record_event(
                run,
                "error",
                str(exc),
                details={"error_type": type(exc).__name__},
                level="error",
            )
        finally:
            _finish_run(run)

    run.task = asyncio.create_task(execute())
    return TaskSubmission(
        task_id=task_id,
        status="running",
        stream_url=f"/api/tasks/{task_id}/stream",
    )


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, str]:
    run = _TASK_RUNS.get(task_id)
    if run is None:
        if fetch_task_record(task_id) is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        raise HTTPException(
            status_code=409,
            detail="This task is not running in the current server process.",
        )
    if run.finished:
        return {
            "task_id": task_id,
            "status": fetch_task_status(task_id) or "finished",
        }
    if run.task is None:
        raise HTTPException(
            status_code=409,
            detail="The task has not started yet; try stopping it again.",
        )

    run.task.cancel()
    await asyncio.gather(run.task, return_exceptions=True)
    _finish_cancelled_run(run)
    return {"task_id": task_id, "status": "cancelled"}


@app.get("/api/tasks/{task_id}/stream")
async def stream_task(task_id: str) -> StreamingResponse:
    run = _TASK_RUNS.get(task_id)
    if run is None:
        run = _stored_run(task_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        _TASK_RUNS[task_id] = run
        _prune_task_runs()

    async def stream():
        subscriber: asyncio.Queue = asyncio.Queue()
        run.subscribers.add(subscriber)
        sent: set[str] = set()
        try:
            for event in run.events:
                sent.add(event["trace_id"])
                yield _sse(event)
            while not run.finished:
                event = await subscriber.get()
                if event is None:
                    break
                if event["trace_id"] in sent:
                    continue
                sent.add(event["trace_id"])
                yield _sse(event)
        finally:
            run.subscribers.discard(subscriber)
            _prune_task_runs()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if _WEB_DIST.is_dir():
    class _SPAStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope):
            try:
                return await super().get_response(path, scope)
            except StarletteHTTPException as exc:
                if (
                    exc.status_code == 404
                    and not path.startswith("api/")
                    and "." not in Path(path).name
                ):
                    return await super().get_response("index.html", scope)
                raise

    app.mount("/", _SPAStaticFiles(directory=str(_WEB_DIST), html=True), name="web")
