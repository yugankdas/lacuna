"""CLI entry point and application startup."""
import asyncio
import agent_harness
import json
import re
import sqlite3
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from agent_harness.config import (
    DATABASE_FILE,
    PROJECT_ROOT,
    WORKSPACE,
    MODEL,
    validate_config,
)
from agent_harness.runtime.agent import AgentExecutionError, run_agent
from agent_harness.storage.database import initialize_database, verify_v82_schema
from agent_harness.tasks.recovery import get_task_for_resume
from agent_harness.tools.local_tools import register_local_tools
from agent_harness.tools.mcp_tools import connect_mcp
from agent_harness.tools.registry import inspect_registry, list_tools
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.strategies.registry import list_strategies
from agent_harness.experience.retrieval import retrieve_experiences
from agent_harness.approval.manager import (
    approve,
    list_approval_queue,
    reject,
    request_modifications,
)
from agent_harness.invention.activation import (
    activate_invention,
    deactivate_invention,
    load_active_inventions,
)
from agent_harness.tasks.manager import get_recoverable_tasks
from agent_harness.storage.repositories import (
    fetch_execution_traces,
    list_autonomous_plans,
    list_invention_batches,
    list_inventions,
)

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([a-z0-9_]*(?:api[_ -]?key|access[_ -]?token|refresh[_ -]?token|"
    r"token|secret|password|passwd|authorization))(\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_BEARER_SECRET = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_COMMON_SECRET_TOKEN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|gsk_[A-Za-z0-9_-]{12,}|"
    r"gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}|"
    r"xox[baprs]-[A-Za-z0-9-]{12,})\b"
)
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
    re.DOTALL,
)


def _redact_cli_input(value: str) -> str:
    redacted = _BEARER_SECRET.sub("Bearer <redacted>", value)
    redacted = _SECRET_ASSIGNMENT.sub(r"\1\2<redacted>", redacted)
    redacted = _COMMON_SECRET_TOKEN.sub("<redacted>", redacted)
    return _PRIVATE_KEY_BLOCK.sub("<redacted private key>", redacted)


def _trace_cli_input(source: str, question: str) -> None:
    print(f"[cli-input] source={source} question={_redact_cli_input(question)!r}")


def _report_runtime_identity() -> None:
    migration = verify_v82_schema()
    print(
        "[runtime-identity] "
        f"project_root={PROJECT_ROOT.resolve()} "
        f"package_path={Path(agent_harness.__file__).resolve()} "
        f"database_path={DATABASE_FILE.resolve()} "
        f"schema_version={migration} "
        f"python={Path(sys.executable).resolve()}"
    )


def _input_source(command: str) -> str:
    if command == "/multiline":
        return "multiline"
    if command == "/resume" or command.startswith("/resume "):
        return "resume"
    if command.startswith("/"):
        return "other_command"
    return "normal_input"


def _parse_invention_reference(value: str) -> tuple[str, int | None]:
    parts = value.split()
    if len(parts) == 1 and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", parts[0]
    ):
        return parts[0], None
    if len(parts) == 2 and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", parts[0]
    ):
        if not re.fullmatch(r"[0-9]+", parts[1]):
            raise ValueError("Version must be a positive integer.")
        version = int(parts[1])
        if version < 1:
            raise ValueError("Version must be a positive integer.")
        return parts[0], version
    raise ValueError("Usage: COMMAND INVENTION_ID [VERSION]")


async def _read_multiline_submission() -> str | None:
    lines = []
    while True:
        try:
            line = await asyncio.to_thread(input, "... ")
        except (EOFError, KeyboardInterrupt):
            return None
        _trace_cli_input("multiline", line)
        if line.strip() == "/send":
            message = "\n".join(lines)
            return message if message.strip() else None
        if line.strip() == "/cancel":
            return None
        lines.append(line)


async def async_main() -> None:
    validate_config()
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    initialize_database()
    _report_runtime_identity()
    register_local_tools()
    try:
        loaded = load_active_inventions()
        if loaded:
            print(f"[invention] Restored {len(loaded)} explicitly activated tool(s).")
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"[invention-load-error] {exc}")

    async with AsyncExitStack() as stack:
        try:
            await connect_mcp(stack)
        except Exception as exc:
            # Keep local tools usable if an optional MCP server is unavailable.
            print(f"[mcp-warning] MCP connection failed: {exc}")

        inspect_registry()
        print(f"\nLacuna ({MODEL}) with {len(list_tools())} tools — Ctrl+C to exit")

        while True:
            try:
                question = await asyncio.to_thread(input, "\nyou: ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting...")
                return

            command = question.strip()
            if not command:
                continue
            source = _input_source(command)
            _trace_cli_input(source, question)

            if command == "/multiline":
                multiline = await _read_multiline_submission()
                if multiline is None:
                    continue
                try:
                    answer = await run_agent(
                        multiline, invocation_source="multiline"
                    )
                except AgentExecutionError as exc:
                    print(f"\n[agent-error] {exc}")
                    continue
                print("\nassistant: ", answer)
                continue

            if command == "/help":
                print(
                    "\nCommands:\n"
                    "/help /status /tools /capabilities /strategies /tasks /multiline\n"
                    "/resume [TASK_ID] /plan /plans [TASK_ID] /traces TASK_ID\n"
                    "/batches [TASK_ID]\n"
                    "/experiences /inventions\n"
                    "/approvals /approve ID [VERSION] /reject ID [VERSION] "
                    "/request-changes ID REASON /activate ID [VERSION] /deactivate ID\n"
                    "/disable TOOL\n"
                    "/rollback /quit"
                )
                continue

            if command == "/status":
                print(f"\nModel: {MODEL}\nWorkspace: {WORKSPACE}")
                print(f"Registered tools: {len(list_tools())}")
                print(f"Active capabilities: {len(find_capabilities(state='active'))}")
                continue

            if command == "/tools":
                inspect_registry()
                continue

            if command == "/capabilities":
                capabilities = find_capabilities()
                print("\n--- CAPABILITIES ---")
                for capability in capabilities:
                    print(f"{capability.name} | v{capability.version} | {capability.state.value}")
                if not capabilities:
                    print("(none)")
                continue

            if command == "/strategies":
                print("\n--- STRATEGIES ---")
                for strategy in list_strategies():
                    print(f"{strategy.name} | v{strategy.version} | {strategy.state}")
                if not list_strategies():
                    print("(none)")
                continue

            if command == "/tasks":
                for task_id, description, status, updated_at in get_recoverable_tasks():
                    print(f"\nID: {task_id}\nDescription: {description}\nStatus: {status}\nUpdated: {updated_at}")
                continue

            if command == "/plan":
                records = list_autonomous_plans(limit=5)
                if not records:
                    print("\nNo autonomous plans have been recorded.")
                for record in records:
                    print(
                        f"\n{record['plan_id']} | task={record['task_id']} | "
                        f"{record['decision']} | {record['status']}"
                    )
                continue

            if command == "/plans" or command.startswith("/plans "):
                task_filter = command[len("/plans"):].strip() or None
                try:
                    records = list_autonomous_plans(task_filter)
                except ValueError as exc:
                    print(f"\n[planning-error] {exc}")
                    continue
                if not records:
                    print("\nNo autonomous plans found.")
                for record in records:
                    plan = record["plan"]
                    assessment = plan["gap_assessment"]
                    print(
                        f"\nPlan: {record['plan_id']} | task={record['task_id']} | "
                        f"{record['decision']} | {record['status']}"
                    )
                    print(f"Objective: {record['objective']}")
                    print(
                        f"Gap: {assessment['category']} — {assessment['rationale']}"
                    )
                    print(
                        "Decomposition: "
                        f"{plan.get('decomposition_method', 'legacy_regex')} | "
                        f"{plan.get('decomposition_status', 'fallback')} | "
                        f"validation={plan.get('validation_status', 'not_run')}"
                    )
                    analysis = plan.get("analysis", {})
                    for task_input in analysis.get("task_inputs", []):
                        origin = task_input.get("origin", "external")
                        resource = (
                            f" | workspace resource={task_input['resource_path']}"
                            if task_input.get("resource_path")
                            else ""
                        )
                        print(
                            f"  task input {task_input['input_id']} "
                            f"[{origin}:{task_input['data_type']}; "
                            f"{'required' if task_input['required'] else 'optional'}]"
                            f"{resource}: {task_input['description']}"
                        )
                    for reference, path in analysis.get(
                        "resolved_inputs", {}
                    ).items():
                        print(
                            f"  resolved workspace resource {reference}: {path}"
                        )
                    for error in plan.get("planning_errors", []):
                        print(f"  planning error: {error}")
                    for step in plan["subtasks"]:
                        deps = ", ".join(step["dependencies"]) or "none"
                        operation_type = step.get("operation_type", "tool_execution")
                        deterministic = step.get(
                            "requires_deterministic_execution", False
                        )
                        print(
                            f"  {step['subtask_id']} [{operation_type}]: "
                            f"{step['description']} (depends on: {deps}; "
                            f"deterministic={deterministic})"
                        )
                        for binding in step.get(
                            "input_contract", {}
                        ).get("input_bindings", []):
                            source = (
                                f"{binding['source_id']}."
                                f"{binding['source_property']}"
                                if binding.get("source_property")
                                else binding["source_id"]
                            )
                            print(
                                f"    input {binding['input_property']} <- "
                                f"{binding['source_type']}:{source}"
                            )
                    for mapping in plan["mappings"]:
                        selected = ", ".join(
                            item["name"] for item in mapping["selected"]
                        ) or "none"
                        print(
                            f"  capability {mapping['requirement']}: {selected} "
                            f"[{mapping['status']}]"
                        )
                    if plan.get("invention_ref"):
                        ref = plan["invention_ref"]
                        print(
                            f"  invention: {ref['invention_id']} v{ref['version']}"
                        )
                continue

            if command == "/traces":
                print("\n[planning-error] Usage: /traces TASK_ID")
                continue

            if command.startswith("/traces "):
                task_id = command[len("/traces "):].strip()
                if not task_id:
                    print("\n[planning-error] Usage: /traces TASK_ID")
                    continue
                try:
                    traces = fetch_execution_traces(task_id)
                except ValueError as exc:
                    print(f"\n[planning-error] {exc}")
                    continue
                if not traces:
                    print("\nNo execution traces found for that task.")
                for trace in traces:
                    print(
                        f"\n{trace['created_at']} | {trace['event_type']} | "
                        f"{json.dumps(trace['details'], ensure_ascii=False)}"
                    )
                continue

            if command == "/inventions":
                print("\n--- INVENTIONS ---")
                try:
                    inventions = list_inventions()
                except sqlite3.Error as exc:
                    print(f"[database-error] Could not load inventions: {exc}")
                    continue
                for invention in inventions:
                    print(
                        f"{invention['invention_id']} | {invention['name']} | "
                        f"v{invention['version']} | {invention['state']}"
                    )
                if not inventions:
                    print("(none)")
                continue

            if command == "/batches" or command.startswith("/batches "):
                task_filter = command[len("/batches"):].strip() or None
                try:
                    batches = list_invention_batches(task_filter)
                except (ValueError, sqlite3.Error) as exc:
                    print(f"\n[database-error] Could not load invention batches: {exc}")
                    continue
                print("\n--- INVENTION BATCHES ---")
                for batch in batches:
                    print(
                        f"\n{batch['batch_id']} | task={batch['task_id']} | "
                        f"{batch['status']} | integration={batch['integration_status']}"
                    )
                    for proposal in batch["proposals"]:
                        dependencies = ", ".join(
                            f"{item['kind']}:{item['id']}"
                            for item in proposal["dependencies"]
                        ) or "none"
                        version = (
                            f" v{proposal['version']}"
                            if proposal["version"] is not None else ""
                        )
                        print(
                            f"  {proposal['proposal_id']} | "
                            f"{proposal['tool_name']} ({proposal['invention_id']}{version}) | "
                            f"{proposal['status']} | depends={dependencies}"
                        )
                if not batches:
                    print("(none)")
                continue

            if command == "/rollback":
                print("\nRollback requires an explicit capability ID and known-good version.")
                continue

            if command == "/experiences":
                experiences = retrieve_experiences("")
                print("\n--- EXPERIENCES ---")
                for experience in experiences:
                    print(f"{experience.experience_id} | {experience.classification} | {experience.objective}")
                if not experiences:
                    print("(none)")
                continue

            if command == "/approvals":
                print("\n--- APPROVAL QUEUE ---")
                try:
                    approvals = list_approval_queue()
                except sqlite3.Error as exc:
                    print(f"[database-error] Could not load approvals: {exc}")
                    continue
                for record in approvals:
                    print(f"{record.invention_id} | v{record.version} | {record.decision.value}")
                if not approvals:
                    print("(none)")
                continue

            if command.startswith("/approve "):
                try:
                    invention_id, version = _parse_invention_reference(
                        command[len("/approve "):].strip()
                    )
                    record = approve(invention_id, version=version)
                    print(
                        f"\nApproved {record.invention_id} version {record.version}. "
                        "It is not active; use /activate ID explicitly."
                    )
                except (ValueError, sqlite3.Error) as exc:
                    print(f"\n[approval-error] {exc}")
                continue

            if command.startswith("/reject "):
                try:
                    invention_id, version = _parse_invention_reference(
                        command[len("/reject "):].strip()
                    )
                    record = reject(invention_id, version=version)
                    print(f"\nRejected {record.invention_id} version {record.version}.")
                except (ValueError, sqlite3.Error) as exc:
                    print(f"\n[approval-error] {exc}")
                continue

            if command.startswith("/request-changes "):
                request = command[len("/request-changes "):].strip().split(maxsplit=1)
                if len(request) != 2:
                    print("\n[approval-error] Usage: /request-changes ID REASON")
                    continue
                invention_id, reason = request
                try:
                    record = request_modifications(invention_id, reason)
                    print(
                        f"\nRequested modifications for {record.invention_id} "
                        f"version {record.version}."
                    )
                except (ValueError, sqlite3.Error) as exc:
                    print(f"\n[approval-error] {exc}")
                continue

            if command.startswith("/activate "):
                try:
                    invention_id, version = _parse_invention_reference(
                        command[len("/activate "):].strip()
                    )
                    tool = activate_invention(invention_id, version=version)
                    print(f"\nActivated {tool.name} version {tool.version}.")
                except (ValueError, RuntimeError, sqlite3.Error) as exc:
                    print(f"\n[activation-error] {exc}")
                continue

            if command.startswith("/deactivate "):
                invention_id = command[len("/deactivate "):].strip()
                try:
                    deactivate_invention(invention_id)
                    print(f"\nDeactivated invention {invention_id}.")
                except (ValueError, RuntimeError, sqlite3.Error) as exc:
                    print(f"\n[deactivation-error] {exc}")
                continue

            if command.startswith("/disable "):
                tool_name = command[len("/disable "):].strip()
                try:
                    from agent_harness.tools.registry import disable_tool, get_tool
                    tool = get_tool(tool_name)
                    if tool is not None and tool.source == "invention" and tool.tags:
                        deactivate_invention(tool.tags[-1])
                    else:
                        disable_tool(tool_name)
                    print(f"\nDisabled tool: {tool_name}")
                except ValueError as exc:
                    print(f"\n{exc}")
                continue

            if command in {"/quit", "/exit"}:
                print("\nExiting...")
                return

            if command == "/resume":
                tasks = get_recoverable_tasks()
                if not tasks:
                    print("\nNo interrupted tasks found.")
                for task_id, description, status, updated_at in tasks:
                    print(
                        f"\nID: {task_id}\nDescription: {description}"
                        f"\nStatus: {status}\nUpdated: {updated_at}"
                    )
                continue

            if command.startswith("/resume "):
                task_id = command[len("/resume "):].strip()
                try:
                    description, _checkpoint = get_task_for_resume(task_id)
                except ValueError as exc:
                    print(f"\n{exc}")
                    continue
                print("\nResuming task...")
                try:
                    answer = await run_agent(
                        description,
                        task_id=task_id,
                        resume=True,
                        invocation_source="resume",
                    )
                except AgentExecutionError as exc:
                    print(f"\n[agent-error] {exc}")
                    continue
                print("\nassistant: ", answer)
                continue

            try:
                answer = await run_agent(
                    question, invocation_source="normal_input"
                )
            except AgentExecutionError as exc:
                print(f"\n[agent-error] {exc}")
                continue
            print("\nassistant: ", answer)

def cli() -> None:
    asyncio.run(async_main())

if __name__ == "__main__":
    cli()
