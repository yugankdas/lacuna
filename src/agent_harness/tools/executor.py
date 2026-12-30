"""Validated, policy-aware tool execution."""
import asyncio
import inspect
import sqlite3
import time
import uuid

from jsonschema import ValidationError, validate as validate_json

from agent_harness.config import TOOL_TIMEOUT_SECONDS
from agent_harness.storage.repositories import insert_execution
from agent_harness.tools.models import ToolResult
from agent_harness.tools.local_tools import binary_read_error
from agent_harness.tools.registry import get_tool

def _result(
    success: bool, content: str, error_type: str | None,
    execution_id: str, started: float, tool_name: str, task_id: str | None,
) -> ToolResult:
    result = ToolResult(
        success=success, content=content, error_type=error_type,
        execution_id=execution_id,
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    try:
        insert_execution(result, tool_name, task_id)
    except sqlite3.Error as exc:
        print(f"[database-error] Could not save execution: {exc}")
        if result.success:
            result.success = False
            result.error_type = "ExecutionRecordError"
            result.content = (
                "The tool returned an output, but its successful execution could not "
                "be recorded; completion is unverified."
            )
    return result

async def call_tool(name: str, args: dict, task_id: str | None = None) -> ToolResult:
    execution_id = str(uuid.uuid4())
    started = time.perf_counter()

    def finish(ok: bool, content: str, error: str | None = None) -> ToolResult:
        return _result(ok, content, error, execution_id, started, name, task_id)

    tool = get_tool(name)
    if tool is None:
        return finish(False, f"Unknown tool: {name}", "UnknownTool")
    if not tool.enabled:
        return finish(False, f"Tool '{name}' is not enabled.", "ToolDisabled")

    try:
        validate_json(instance=args, schema=tool.parameters)

        if name == "read_file":
            message = binary_read_error(args["filename"])
            if message:
                return finish(False, message, "BinaryFileReadBlocked")

        if tool.execution_policy == "disabled":
            return finish(False, f"Tool '{name}' is disabled.", "PermissionDenied")

        if tool.execution_policy == "approval":
            approved = await asyncio.to_thread(
                input, f"\\n[approval] Allow '{name}' to execute? (y/n): "
            )
            if approved.strip().lower() != "y":
                return finish(False, f"Execution of '{name}' was denied.", "ApprovalDenied")

        if inspect.iscoroutinefunction(tool.executor):
            output = await asyncio.wait_for(
                tool.executor(**args), timeout=TOOL_TIMEOUT_SECONDS
            )
        else:
            output = await asyncio.wait_for(
                asyncio.to_thread(tool.executor, **args),
                timeout=TOOL_TIMEOUT_SECONDS,
            )
            if inspect.isawaitable(output):
                output = await asyncio.wait_for(output, timeout=TOOL_TIMEOUT_SECONDS)

        return finish(True, str(output))
    except ValidationError as exc:
        return finish(False, exc.message, "InvalidArguments")
    except asyncio.TimeoutError:
        return finish(
            False, f"Tool execution exceeded {TOOL_TIMEOUT_SECONDS} seconds.",
            "ExecutionTimeout",
        )
    except Exception as exc:
        return finish(False, str(exc), type(exc).__name__)
