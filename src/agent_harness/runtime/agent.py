"""Groq-backed agent execution loop."""
import hashlib
import json
import re
import sqlite3
import uuid
from typing import Any, Callable

from groq import AsyncGroq, GroqError

from agent_harness.config import API_KEY, MODEL
from agent_harness.invention.groq_retry import (
    call_with_rate_limit_backoff,
    provider_error_message,
)
from agent_harness.runtime.messages import (
    initial_messages,
    limit_tool_result_messages,
    serialize_assistant_tool_calls,
    serialize_tool_result,
)
from agent_harness.tasks.checkpoints import load_latest_checkpoint, save_checkpoint
from agent_harness.tasks.manager import create_task, update_task_status
from agent_harness.tools.executor import call_tool
from agent_harness.tools.models import ToolResult
from agent_harness.tools.registry import get_tool, get_tool_schemas, list_tools
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.storage.repositories import (
    fetch_invention,
    fetch_invention_batch,
    fetch_latest_approval,
    fetch_latest_autonomous_plan,
    fetch_validation_report,
    insert_autonomous_plan,
    insert_execution_trace,
    insert_execution,
    insert_plan,
    list_inventions,
    update_autonomous_plan,
)
from agent_harness.planning.engine import (
    build_autonomous_plan_semantic,
    build_non_execution_plan,
)
from agent_harness.planning.models import PlanStep, TaskPlan
from agent_harness.planning.planner import decompose_objective
from agent_harness.capabilities.matcher import analyze_capabilities
from agent_harness.runtime.understanding import (
    RequestIntent,
    RequestUnderstandingError,
    answer_conversational_query,
    specification_for_autonomous_invention,
    understand_request,
)
from agent_harness.runtime.orchestrator import orchestrate_objective
from agent_harness.invention.pipeline import InventionWorkflowError, invent_tool
from agent_harness.invention.batches import process_invention_batch
from agent_harness.invention.tool_generator import ToolGenerationError
from agent_harness.invention.specification import ToolSpecificationError
from agent_harness.experience.models import Experience
from agent_harness.experience.recorder import record_experience

client = (
    AsyncGroq(api_key=API_KEY, timeout=45.0, max_retries=0)
    if API_KEY
    else None
)
MAX_TOOL_ROUNDS = 12
MAX_INVALID_TOOL_CALLS = 3
# Observed once with openai/gpt-oss-120b on Groq: channel metadata was fused
# to this function name. Keep the compatibility case exact; reject other suffixes.
MODEL_TOOL_NAME_ARTIFACTS = {
    "read_file<|channel|>commentary": "read_file",
}


class AgentExecutionError(RuntimeError):
    """A task could not continue safely or the provider rejected the request."""

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        invalid_fields: tuple[str, ...] = (),
    ):
        super().__init__(message)
        self.stage = stage
        self.invalid_fields = invalid_fields


_SUCCESS_CLAIM = re.compile(
    r"\b(success(?:ful(?:ly)?)?|converted|conversion\s+(?:complete|completed)|"
    r"created|wrote|saved|deleted|completed|verified)\b",
    re.IGNORECASE,
)
_ACTION_REQUEST = re.compile(
    r"\b(create|write|read|list|convert|save|delete|move|copy|run|execute|"
    r"install|export|rename|open|generate)\b",
    re.IGNORECASE,
)
_INVENTION_SUCCESS_CLAIM = re.compile(
    r"\b(?:invented|created|generated|developed|implemented|built)\b"
    r".{0,80}\b(?:reusable\s+)?(?:tool|capability|invention)\b|"
    r"\b(?:reusable\s+)?(?:tool|capability|invention)\b.{0,80}\b"
    r"(?:invented|created|generated|developed|implemented|built|ready)\b|"
    r"\b(?:successful|successfully)\s+(?:invention|tool|capability)\b",
    re.IGNORECASE,
)
_TEST_SUCCESS_CLAIM = re.compile(
    r"\b(?:tests?|testing|test suite|sandbox tests?)\b.{0,80}\b"
    r"(?:passed|succeeded|successful|successfully)\b|"
    r"\b(?:passed|succeeded|successful|successfully)\b.{0,80}\b"
    r"(?:tests?|testing|test suite)\b",
    re.IGNORECASE,
)
_VALIDATION_SUCCESS_CLAIM = re.compile(
    r"\b(?:validation|validated)\b.{0,80}\b"
    r"(?:passed|succeeded|successful|successfully|completed)\b|"
    r"\b(?:passed|succeeded|successful|successfully)\b.{0,80}\bvalidation\b|"
    r"\bvalidated\b",
    re.IGNORECASE,
)
_JSON_OUTPUT_REQUEST = re.compile(
    r"\b(?:return|respond|reply|output|provide|format|give|produce)\b"
    r"[^.!?\n]{0,60}\b(?:as\s+)?(?:valid\s+)?json\b|"
    r"\bjson\s+(?:object|array|response|output|format)\b",
    re.IGNORECASE,
)
_APPROVAL_PENDING_CLAIM = re.compile(
    r"\b(?:awaiting|pending)\s+(?:human\s+)?approval\b|"
    r"\bapproval\s+(?:is\s+|remains\s+)?pending\b|"
    r"\bsubmitted\s+for\s+(?:human\s+)?approval\b|"
    r"\bapproval\s+(?:was\s+)?requested\b|"
    r"\brequested\s+(?:human\s+)?approval\b",
    re.IGNORECASE,
)
_APPROVAL_GRANTED_CLAIM = re.compile(
    r"\bapproved\b|\bapproval\s+(?:was\s+)?granted\b",
    re.IGNORECASE,
)
_CLAIM_NEGATION = re.compile(
    r"\b(?:not|never|did\s+not|didn't|has\s+not|hasn't|is\s+not|isn't|"
    r"was\s+not|wasn't|cannot|can't|failed\s+to)\b",
    re.IGNORECASE,
)


def _failure_summary(results: dict[str, ToolResult]) -> str | None:
    failures = []
    for name, result in results.items():
        if result.success:
            continue
        detail = result.content
        if len(detail) > 1_000:
            detail = detail[:1_000] + " [error detail truncated]"
        failures.append(
            f"{name}: {result.error_type or 'execution failed'} - {detail}"
        )
    return "; ".join(failures) if failures else None


def _emit_runtime_event(
    callback: Callable[[dict[str, Any]], None] | None,
    event_type: str,
    task_id: str,
    message: str,
    *,
    plan_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    if callback is not None:
        callback({
            "event_type": event_type,
            "task_id": task_id,
            "plan_id": plan_id,
            "message": message,
            "details": details or {},
        })


def _has_verified_png_result(results: dict[str, ToolResult]) -> bool:
    for name, result in results.items():
        tool = get_tool(name)
        if (
            result.success
            and tool is not None
            and tool.tags
            and "verification:png_grayscale" in tool.tags
        ):
            return True
    return False


def _known_capability_names() -> set[str]:
    known_names = {tool.name for tool in list_tools()}
    known_names.update(capability.name for capability in find_capabilities())
    known_names.update(
        item["name"] for item in list_inventions()
        if item.get("state") == "active" and isinstance(item.get("name"), str)
    )
    return known_names


def _has_positive_claim(pattern: re.Pattern, text: str) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 24):match.start()]
        claim = text[match.start():match.end()]
        if _CLAIM_NEGATION.search(prefix) or _CLAIM_NEGATION.search(claim):
            continue
        return True
    return False


def _explicitly_requests_json(text: str) -> bool:
    for match in _JSON_OUTPUT_REQUEST.finditer(text):
        prefix = text[max(0, match.start() - 24):match.start()]
        if re.search(
            r"\b(?:do\s+not|don['’]t|never|avoid|without|not)\s*$",
            prefix,
            re.IGNORECASE,
        ):
            continue
        return True
    return False


def _readable_json_value(value, key: str | None = None) -> str:
    if isinstance(value, dict):
        if not value:
            return "No results."
        lines = []
        for item_key, item_value in value.items():
            label = str(item_key)
            if isinstance(item_value, dict):
                fields = "; ".join(
                    f"{field.replace('_', ' ')}: "
                    f"{_readable_json_value(field_value, field)}"
                    for field, field_value in item_value.items()
                )
                lines.append(f"{label}: {fields}")
            elif isinstance(item_value, list):
                lines.append(
                    f"{label}: "
                    + "; ".join(
                        _readable_json_value(list_item)
                        for list_item in item_value
                    )
                )
            else:
                lines.append(
                    f"{label.replace('_', ' ')}: "
                    f"{_readable_json_value(item_value, label)}"
                )
        return "\n".join(lines)
    if isinstance(value, list):
        return "; ".join(_readable_json_value(item) for item in value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return "not specified"
    if isinstance(value, (int, float)):
        if key and "size" in key.lower():
            return f"{value:,} bytes"
        return f"{value:,}"
    return str(value)


def _present_answer(answer: str, user_message: str) -> str:
    if _explicitly_requests_json(user_message):
        return answer
    candidate = answer.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return answer
    if isinstance(value, dict) and value and all(
        isinstance(item, dict)
        and isinstance(item.get("count"), (int, float))
        and not isinstance(item.get("count"), bool)
        and any(
            isinstance(field_value, (int, float))
            and not isinstance(field_value, bool)
            and "size" in field.lower()
            for field, field_value in item.items()
        )
        for item in value.values()
    ):
        rows = []
        for extension, item in value.items():
            size = next(
                field_value
                for field, field_value in item.items()
                if "size" in field.lower()
                and isinstance(field_value, (int, float))
                and not isinstance(field_value, bool)
            )
            count = item["count"]
            label = "No extension" if extension in {"", "."} else str(extension)
            noun = "file" if count == 1 else "files"
            rows.append(
                f"{label}: {count:,} {noun}, {size:,} bytes total"
            )
        return "File summary by extension:\n" + "\n".join(rows)
    return _readable_json_value(value)


def _successful_lifecycle_claims(text: str, user_message: str) -> set[str]:
    claims = set()
    if _has_positive_claim(_INVENTION_SUCCESS_CLAIM, text):
        claims.add("invention")
    named_capability = re.search(
        r"\b(?:tool|capability)\s+(?:called|named)\s+[`'\"]?([\w-]+)",
        user_message,
        re.IGNORECASE,
    )
    if named_capability:
        name = re.escape(named_capability.group(1).rstrip(".`'\""))
        named_invention_claim = re.compile(
            rf"\b(?:{name})\b.{{0,60}}\b(?:was\s+|is\s+|has\s+been\s+)?"
            r"(?:successfully\s+)?(?:invented|created|generated|developed|"
            r"implemented|built)\b|"
            rf"\b(?:successfully\s+)?(?:invented|created|generated|developed|"
            rf"implemented|built)\b.{{0,60}}\b(?:{name})\b",
            re.IGNORECASE,
        )
        if _has_positive_claim(named_invention_claim, text):
            claims.add("invention")
    if _has_positive_claim(_TEST_SUCCESS_CLAIM, text):
        claims.add("testing")
    if _has_positive_claim(_VALIDATION_SUCCESS_CLAIM, text):
        claims.add("validation")
    if _has_positive_claim(_APPROVAL_PENDING_CLAIM, text):
        claims.add("approval_pending")
    if _has_positive_claim(_APPROVAL_GRANTED_CLAIM, text):
        claims.add("approval_granted")
    return claims


def _claims_requiring_invention_evidence(
    claims: set[str],
    answer: str,
    plan,
) -> set[str]:
    has_proposals = bool(
        getattr(plan, "invention_batch_id", None)
        or getattr(plan, "invention_plans", [])
    )
    if has_proposals:
        return claims
    lifecycle_claims = claims & {
        "invention", "approval_pending", "approval_granted",
    }
    if claims & {"testing", "validation"} and re.search(
        r"\b(?:invention|invented|tool|capability|proposal)\b",
        answer,
        re.IGNORECASE,
    ):
        lifecycle_claims.update(claims & {"testing", "validation"})
    return lifecycle_claims


def _persisted_lifecycle_state(
    invention_id: str,
    version: int,
    expected_implementation: str | None = None,
) -> str | None:
    invention = fetch_invention(invention_id, version)
    if invention is None or not isinstance(invention.get("implementation"), str):
        return None

    implementation_hash = hashlib.sha256(
        invention["implementation"].encode("utf-8")
    ).hexdigest()
    artifact_hash = invention.get("artifact_sha256")
    if artifact_hash != implementation_hash:
        return None
    if expected_implementation is not None and hashlib.sha256(
        expected_implementation.encode("utf-8")
    ).hexdigest() != artifact_hash:
        return None

    report = fetch_validation_report(invention_id, version)
    if (
        report is None
        or report["overall_assessment"] != "passed"
        or report["source_sha256"] != artifact_hash
    ):
        return None

    approval = fetch_latest_approval(invention_id, version)
    if (
        invention["state"] == "awaiting_approval"
        and approval is not None
        and approval["decision"] == "pending"
    ):
        return "pending"
    if (
        invention["state"] in {"approved", "active"}
        and approval is not None
        and approval["decision"] == "approved"
    ):
        return "approved"
    return None


def _persisted_lifecycle_states_for_request(user_message: str) -> list[str]:
    states = []
    for invention in list_inventions():
        name = invention.get("name")
        if not isinstance(name, str) or not name:
            continue
        if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", user_message, re.IGNORECASE):
            continue
        state = _persisted_lifecycle_state(
            invention["invention_id"], invention["version"]
        )
        if state is not None:
            states.append(state)
    return states


def _persisted_lifecycle_states_for_plan(plan, user_message: str) -> list[str]:
    states = []
    references = []
    batch_id = getattr(plan, "invention_batch_id", None)
    if batch_id:
        batch = fetch_invention_batch(batch_id)
        if batch is not None:
            references.extend(
                (item["invention_id"], item["version"])
                for item in batch["proposals"]
                if isinstance(item.get("version"), int)
            )
    for item in getattr(plan, "invention_plans", []):
        if item.invention_id:
            references.append((item.invention_id, 1))
    for reference in references:
        state = _persisted_lifecycle_state(*reference)
        if state is not None:
            states.append(state)
    if not references:
        states.extend(_persisted_lifecycle_states_for_request(user_message))
    return states


def _lifecycle_claim_is_supported(claims: set[str], states: list[str]) -> bool:
    for state in states:
        if "approval_pending" in claims and state != "pending":
            continue
        if "approval_granted" in claims and state != "approved":
            continue
        if (
            claims & {"invention", "testing", "validation"}
            and state not in {"pending", "approved"}
        ):
            continue
        return True
    return False


def _record_unverified_completion(
    user_message: str,
    task_id: str,
    plan_id: str,
    reason: str,
) -> str:
    update_task_status(task_id, "failed")
    update_autonomous_plan(plan_id, status="unverified_completion")
    insert_execution_trace(
        plan_id,
        task_id,
        "completion_rejected",
        {"reason": reason},
    )
    record_experience(Experience(
        objective=user_message,
        classification="unresolved",
        task_id=task_id,
        content={
            "plan_id": plan_id,
            "completion_rejected": reason,
        },
    ))
    return f"Task not verified: {reason}"

def _function(tool_call):
    if isinstance(tool_call, dict):
        return tool_call.get("function")
    return getattr(tool_call, "function", None)


def _function_name(tool_call) -> object:
    function = _function(tool_call)
    if isinstance(function, dict):
        return function.get("name")
    return getattr(function, "name", None)


def _function_arguments(tool_call) -> object:
    function = _function(tool_call)
    if isinstance(function, dict):
        return function.get("arguments", "{}")
    return getattr(function, "arguments", "{}")


def _call_id(tool_call) -> object:
    if isinstance(tool_call, dict):
        return tool_call.get("id")
    return getattr(tool_call, "id", None)


def _tool_name(tool_call) -> object:
    name = _function_name(tool_call)
    if isinstance(name, str) and name in MODEL_TOOL_NAME_ARTIFACTS:
        normalized = MODEL_TOOL_NAME_ARTIFACTS[name]
        if get_tool(normalized) is not None:
            return normalized
    return name


def _is_registered_call(tool_call) -> bool:
    name = _tool_name(tool_call)
    call_id = _call_id(tool_call)
    return isinstance(name, str) and bool(name) and get_tool(name) is not None and (
        isinstance(call_id, str) and bool(call_id)
    )


def _record_invalid_tool_call(
    name: object, task_id: str, error_type: str = "UnknownTool"
) -> ToolResult:
    result = ToolResult(
        success=False,
        content=f"Invalid tool call ({error_type}): {name!r}. No tool was executed.",
        error_type=error_type,
        execution_id=str(uuid.uuid4()),
        duration_ms=0.0,
    )
    try:
        insert_execution(
            result, name if isinstance(name, str) and name else "(missing tool name)",
            task_id,
        )
    except sqlite3.Error as exc:
        print(f"[database-error] Could not save invalid tool call: {exc}")
    return result


def _record_repeated_failed_invocation(name: str, task_id: str) -> ToolResult:
    result = ToolResult(
        success=False,
        content=(
            "This exact tool invocation already failed in the current task and was "
            "not retried. Change the inputs or stop."
        ),
        error_type="RepeatedFailedToolCall",
        execution_id=str(uuid.uuid4()),
        duration_ms=0.0,
    )
    try:
        insert_execution(result, name, task_id)
    except sqlite3.Error as exc:
        print(f"[database-error] Could not save repeated failed invocation: {exc}")
    return result


def _task_plan_from_autonomous(autonomous_plan, task_id: str) -> TaskPlan:
    steps = [
        PlanStep(
            description=item.description,
            expected_outcome=item.expected_outcome,
            dependencies=list(item.dependencies),
            step_id=item.subtask_id,
            operation_type=item.operation_type,
            input_contract=item.input_contract,
            output_contract=item.output_contract,
            requires_deterministic_execution=(
                item.requires_deterministic_execution
            ),
            validation_requirements=list(item.validation_requirements),
            execution_constraints=list(item.execution_constraints),
            source_evidence=list(item.source_evidence),
        )
        for item in autonomous_plan.subtasks
    ]
    return TaskPlan(
        objective=autonomous_plan.objective,
        steps=steps,
        plan_id=autonomous_plan.plan_id,
        task_id=task_id,
        task_inputs=list(autonomous_plan.analysis.task_inputs),
    )


def _approval_gate_for_resume(task_id: str) -> str | None:
    prior = fetch_latest_autonomous_plan(task_id)
    if prior is None or prior["status"] != "awaiting_approval":
        return None
    batch_id = prior["plan"].get("invention_batch_id")
    if batch_id:
        batch = fetch_invention_batch(batch_id)
        if batch is None:
            raise ValueError(f"Persisted invention batch is missing: {batch_id}")
        proposals = batch["proposals"]
        if batch["status"] == "planned" and not any(
            item["status"] != "planned" for item in proposals
        ):
            # Older singular-plan callers may have no corresponding batch
            # lifecycle state; preserve their original approval gate.
            batch_id = None
    if batch_id:
        batch = fetch_invention_batch(batch_id)
        proposals = batch["proposals"]
        pending = [
            item for item in proposals if item["status"] == "pending_approval"
        ]
        if pending:
            update_task_status(task_id, "awaiting_approval")
            return (
                f"Batch {batch_id} still has {len(pending)} invention proposal(s) "
                "awaiting human approval. The objective has not resumed."
            )
        rejected = [
            item for item in proposals
            if item["status"] in {"rejected", "modification_requested"}
        ]
        if rejected:
            update_autonomous_plan(prior["plan_id"], status="replanning_required")
            insert_execution_trace(
                prior["plan_id"],
                task_id,
                "invention_batch_rejected",
                {
                    "batch_id": batch_id,
                    "proposal_ids": [item["proposal_id"] for item in rejected],
                },
            )
            update_task_status(task_id, "running")
            return None
        approved = [
            item for item in proposals if item["status"] == "approved"
        ]
        if approved:
            update_task_status(task_id, "awaiting_approval")
            return (
                f"Batch {batch_id} has approved versions that are not active yet. "
                "Use /activate for each approved invention before resuming."
            )
        active = [item for item in proposals if item["status"] == "active"]
        if active and len(active) == len(proposals):
            for item in active:
                tool = get_tool(item["tool_name"])
                if (
                    tool is None
                    or not tool.enabled
                    or tool.artifact_sha256 != item["artifact_sha256"]
                ):
                    return (
                        f"Batch {batch_id} is active in storage but its exact "
                        "capability is not registered in this process. Restart "
                        "Lacuna, then resume."
                    )
            update_autonomous_plan(
                prior["plan_id"], status="capability_activated"
            )
            insert_execution_trace(
                prior["plan_id"],
                task_id,
                "invention_batch_activated",
                {
                    "batch_id": batch_id,
                    "invention_ids": [
                        item["invention_id"] for item in active
                    ],
                },
            )
            return None
        # A failed or blocked candidate is reconsidered by the persisted planner
        # on resume; retry limits and proposal IDs are enforced by the coordinator.
        return None

    invention_ref = prior["plan"].get("invention_ref")
    if not isinstance(invention_ref, dict):
        return (
            "This task is waiting for human approval. Inspect /approvals before "
            "resuming it."
        )
    invention_id = invention_ref.get("invention_id")
    version = invention_ref.get("version")
    if not isinstance(invention_id, str) or not isinstance(version, int):
        raise ValueError("The persisted planning record has an invalid invention reference.")
    invention = fetch_invention(invention_id, version)
    if invention is None:
        raise ValueError("The planned invention record is missing.")
    approval = fetch_latest_approval(invention_id, version)
    if invention["state"] == "active" and _persisted_lifecycle_state(
        invention_id, version
    ) == "approved":
        tool = get_tool(invention["name"])
        if (
            tool is not None
            and tool.source == "invention"
            and tool.version == version
            and tool.artifact_sha256 == invention.get("artifact_sha256")
            and tool.tags
            and invention_id in tool.tags
        ):
            update_autonomous_plan(
                prior["plan_id"], status="capability_activated"
            )
            insert_execution_trace(
                prior["plan_id"],
                task_id,
                "approved_capability_activated",
                {
                    "invention_id": invention_id,
                    "version": version,
                    "artifact_sha256": invention.get("artifact_sha256"),
                },
            )
            return None
        return (
            "The invention is active in storage but not registered in this process. "
            "Restart Lacuna to reload the explicitly activated capability, then resume."
        )
    if approval is not None and approval["decision"] == "pending":
        return (
            f"Invention {invention_id} v{version} is awaiting human approval. "
            "Use /approve, then /activate explicitly before resuming."
        )
    if approval is not None and approval["decision"] == "approved":
        return (
            f"Invention {invention_id} v{version} is approved but not active. "
            "Use /activate explicitly before resuming."
        )
    if approval is not None and approval["decision"] == "modification_requested":
        update_autonomous_plan(prior["plan_id"], status="modification_requested")
        insert_execution_trace(
            prior["plan_id"],
            task_id,
            "approval_changes_requested",
            {"invention_id": invention_id, "version": version},
        )
        update_task_status(task_id, "blocked")
        return (
            f"Modifications were requested for invention {invention_id} v{version}. "
            "The original objective was not resumed."
        )
    if approval is None or approval["decision"] != "rejected":
        return (
            f"Invention {invention_id} v{version} has no usable approval decision. "
            "The original objective was not resumed."
        )
    update_autonomous_plan(prior["plan_id"], status="rejected")
    insert_execution_trace(
        prior["plan_id"],
        task_id,
        "approval_rejected",
        {"invention_id": invention_id, "version": version},
    )
    update_task_status(task_id, "blocked")
    return (
        f"Invention {invention_id} v{version} was not approved. "
        "The original objective was not resumed."
    )


async def run_agent(
    user_message: str,
    task_id: str | None = None,
    resume: bool = False,
    invocation_source: str = "programmatic",
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    if not user_message or not user_message.strip():
        return ""
    if client is None:
        raise RuntimeError("Groq client is not configured. Check GROQ_API_KEY.")

    if task_id is None:
        task_id = create_task(user_message)
        task_action = "created"
    else:
        task_action = "reused"
    print(
        f"[task-trace] source={invocation_source} action={task_action} "
        f"task_id={task_id}"
    )
    if task_action == "created":
        _emit_runtime_event(
            event_callback,
            "task-trace",
            task_id,
            "Task created from normal input.",
            details={"source": invocation_source, "action": task_action},
        )

    autonomous_plan = None
    plan_persisted = False
    try:
        if not resume:
            _emit_runtime_event(
                event_callback,
                "task-trace",
                task_id,
                "Checking whether this request needs workspace or tool access.",
                details={"stage": "request_routing"},
            )
            try:
                direct_answer = await answer_conversational_query(
                    user_message,
                    client=client,
                    model=MODEL,
                )
            except RequestUnderstandingError as exc:
                detail = f"{exc.stage} failed: {exc}"
                if exc.invalid_fields:
                    detail += f" (invalid fields: {', '.join(exc.invalid_fields)})"
                raise AgentExecutionError(
                    detail,
                    stage=exc.stage,
                    invalid_fields=exc.invalid_fields,
                ) from exc
            if direct_answer is not None:
                update_task_status(task_id, "completed")
                _emit_runtime_event(
                    event_callback,
                    "assistant",
                    task_id,
                    direct_answer,
                    details={"mode": "direct"},
                )
                return direct_answer

        if resume:
            try:
                approval_gate = _approval_gate_for_resume(task_id)
            except (ValueError, sqlite3.Error) as exc:
                raise AgentExecutionError(
                    f"Approval continuation gate failed: {exc}",
                    stage="approval_gate",
                ) from exc
            if approval_gate is not None:
                return approval_gate
        _emit_runtime_event(
            event_callback,
            "task-trace",
            task_id,
            "Interpreting the request and identifying required actions.",
            details={"stage": "request_understanding"},
        )
        try:
            structured_request = await understand_request(
                user_message, client=client, model=MODEL
            )
        except RequestUnderstandingError as exc:
            update_task_status(task_id, "failed")
            invalid_fields = exc.invalid_fields
            detail = f"{exc.stage} failed: {exc}"
            if invalid_fields:
                detail += f" (invalid fields: {', '.join(invalid_fields)})"
            raise AgentExecutionError(
                detail,
                stage=exc.stage,
                invalid_fields=invalid_fields,
            ) from exc

        known_names = _known_capability_names()
        if structured_request.intent == RequestIntent.EXECUTE:
            _emit_runtime_event(
                event_callback,
                "task-trace",
                task_id,
                "Building and validating the workflow plan.",
                details={"stage": "planning"},
            )
            autonomous_plan, capability_analysis = (
                await build_autonomous_plan_semantic(
                    user_message,
                    task_id,
                    client=client,
                    model=MODEL,
                    known_names=known_names,
                )
            )
        else:
            autonomous_plan, capability_analysis = build_non_execution_plan(
                user_message,
                task_id,
            )
        plan = _task_plan_from_autonomous(autonomous_plan, task_id)
        gaps = capability_analysis.gaps
        insert_plan(plan)
        insert_autonomous_plan(autonomous_plan)
        plan_persisted = True
        insert_execution_trace(
            autonomous_plan.plan_id,
            task_id,
            "planning_completed",
            {
                "decision": autonomous_plan.decision,
                "gap_category": autonomous_plan.gap_assessment.category.value,
                "requirements": capability_analysis.requirements,
                "confidence": autonomous_plan.gap_assessment.confidence,
                "invention_warranted": autonomous_plan.gap_assessment.invention_warranted,
                "resolved_inputs": autonomous_plan.analysis.resolved_inputs,
                "input_candidates": autonomous_plan.analysis.input_candidates,
                "task_inputs": [
                    item.to_dict()
                    for item in autonomous_plan.analysis.task_inputs
                ],
                "clarification_questions": (
                    autonomous_plan.analysis.clarification_questions
                ),
                "operations": [
                    {
                        "subtask_id": item.subtask_id,
                        "description": item.description,
                        "requirements": item.requirements,
                        "reasoning_operations": item.reasoning_operations,
                        "dependencies": item.dependencies,
                        "operation_type": item.operation_type.value,
                        "input_contract": item.input_contract.to_dict(),
                        "output_contract": item.output_contract.to_dict(),
                        "requires_deterministic_execution": (
                            item.requires_deterministic_execution
                        ),
                        "validation_requirements": item.validation_requirements,
                        "execution_constraints": item.execution_constraints,
                        "source_evidence": item.source_evidence,
                    }
                    for item in autonomous_plan.subtasks
                ],
                "decomposition_method": autonomous_plan.decomposition_method,
                "decomposition_status": autonomous_plan.decomposition_status.value,
                "validation_status": autonomous_plan.validation_status.value,
                "planning_errors": autonomous_plan.planning_errors,
                "decomposition_provenance": autonomous_plan.decomposition_provenance,
            },
        )
        for mapping in autonomous_plan.mappings:
            if mapping.selected:
                print(f"\n[capability-match] {mapping.selected[0]['name']}")
                _emit_runtime_event(
                    event_callback,
                    "capability-match",
                    task_id,
                    f"{mapping.selected[0]['name']} matched for {mapping.requirement}.",
                    plan_id=plan.plan_id,
                    details={
                        "requirement": mapping.requirement,
                        "capability": mapping.selected[0]["name"],
                        "subtask_id": mapping.subtask_id,
                    },
                )
            elif mapping.execution_mode == "model_reasoning":
                _emit_runtime_event(
                    event_callback,
                    "task-trace",
                    task_id,
                    f"Agent reasoning will handle: {mapping.requirement}.",
                    plan_id=plan.plan_id,
                    details={
                        "stage": "model_reasoning",
                        "requirement": mapping.requirement,
                        "subtask_id": mapping.subtask_id,
                    },
                )
            elif mapping.candidates:
                print(f"\n[capability-unavailable] {mapping.requirement}: {mapping.status}")
        if gaps:
            for gap in gaps:
                message = f"{gap.requirement}: {gap.gap_type} ({gap.reason})"
                _emit_runtime_event(
                    event_callback,
                    "capability-gap",
                    task_id,
                    message,
                    plan_id=plan.plan_id,
                    details={
                        "requirement": gap.requirement,
                        "gap_type": gap.gap_type,
                        "reason": gap.reason,
                    },
                )
        input_bindings = [
            {
                "operation_id": step.step_id,
                **binding.to_dict(),
            }
            for step in plan.steps
            for binding in step.input_contract.input_bindings
        ]
        print(
            f"\n[plan] {plan.plan_id} status={autonomous_plan.status} "
            f"operations={len(plan.steps)} "
            f"task_inputs={[item.to_dict() for item in plan.task_inputs]} "
            f"input_bindings={input_bindings}"
        )
        mappings_by_subtask = {}
        for mapping in autonomous_plan.mappings:
            if mapping.subtask_id is not None and (
                mapping.subtask_id not in mappings_by_subtask or mapping.selected
            ):
                mappings_by_subtask[mapping.subtask_id] = mapping
        operation_records = []
        output_records = []
        binding_records = []
        for step in plan.steps:
            mapping = mappings_by_subtask.get(step.step_id)
            operation_records.append({
                "operation_id": step.step_id,
                "description": step.description,
                "capability_id": (
                    mapping.selected[0]["name"]
                    if mapping is not None and mapping.selected
                    else None
                ),
                "dependencies": step.dependencies,
            })
            output_records.append({
                "output_id": step.step_id,
                "description": (
                    step.output_contract.description or step.expected_outcome
                ),
            })
            binding_records.extend(
                {
                    "operation_id": step.step_id,
                    **binding.to_dict(),
                }
                for binding in step.input_contract.input_bindings
            )
        plan_record = {
            "plan_id": plan.plan_id,
            "task_id": task_id,
            "objective": plan.objective,
            "task_inputs": [item.to_dict() for item in plan.task_inputs],
            "operations": operation_records,
            "outputs": output_records,
            "input_bindings": binding_records,
            "status": autonomous_plan.status,
        }
        plan_message = (
            f"Validated plan with {len(plan.steps)} operations, "
            f"{len(plan.task_inputs)} task inputs, and explicit input bindings."
            if autonomous_plan.validation_status.value == "passed"
            else (
                "Planning blocked: "
                f"{autonomous_plan.gap_assessment.rationale}"
                if autonomous_plan.status == "blocked"
                else f"Plan status: {autonomous_plan.status}."
            )
        )
        _emit_runtime_event(
            event_callback,
            "plan",
            task_id,
            plan_message,
            plan_id=plan.plan_id,
            details={"plan": plan_record},
        )
        if gaps:
            gap_summary = "; ".join(
                f"{gap.requirement}: {gap.gap_type} ({gap.reason})" for gap in gaps
            )
            print(f"\n[capability-gap] {gap_summary}")

        if autonomous_plan.decision == "clarify":
            update_autonomous_plan(plan.plan_id, status="needs_clarification")
            insert_execution_trace(
                plan.plan_id,
                task_id,
                "clarification_requested",
                {"questions": autonomous_plan.analysis.clarification_questions},
            )
            update_task_status(task_id, "needs_clarification")
            return " ".join(autonomous_plan.analysis.clarification_questions)

        if (
            autonomous_plan.gap_assessment.category.value == "invalid_plan"
            or (
            autonomous_plan.decision == "blocked"
            and structured_request.intent == RequestIntent.EXECUTE
            )
        ):
            update_autonomous_plan(plan.plan_id, status="blocked")
            insert_execution_trace(
                plan.plan_id,
                task_id,
                "planning_blocked",
                {
                    "category": autonomous_plan.gap_assessment.category.value,
                    "rationale": autonomous_plan.gap_assessment.rationale,
                    "planning_errors": autonomous_plan.planning_errors,
                },
            )
            update_task_status(task_id, "blocked")
            if autonomous_plan.gap_assessment.category.value == "invalid_plan":
                return (
                    "I could not build a validated plan, so nothing was executed: "
                    f"{autonomous_plan.gap_assessment.rationale}"
                )
            return (
                "I could not find a safe, enabled capability for this objective: "
                f"{autonomous_plan.gap_assessment.rationale}"
            )

        if (
            structured_request.intent == RequestIntent.EXECUTE
            and autonomous_plan.decision == "invent"
            and autonomous_plan.invention_plans
        ):
            try:
                batch = await process_invention_batch(
                    autonomous_plan,
                    client=client,
                    model=MODEL,
                )
            except (RequestUnderstandingError, ToolGenerationError,
                    InventionWorkflowError, ToolSpecificationError,
                    sqlite3.Error, TypeError, ValueError) as exc:
                stage = getattr(exc, "stage", None) or "batch"
                update_autonomous_plan(plan.plan_id, status="failed")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "invention_batch_failed",
                    {"stage": stage, "error_type": type(exc).__name__},
                )
                update_task_status(task_id, "failed")
                return (
                    f"Capability batch failed at {stage} "
                    f"({type(exc).__name__}). No unvalidated candidate was submitted."
                )

            if batch is None:
                raise AgentExecutionError(
                    "The coordinated invention batch was not persisted.",
                    stage="batch_persistence",
                )
            clarification = [
                item for item in batch["proposals"]
                if item["status"] == "needs_clarification"
            ]
            if clarification:
                details = "; ".join(
                    item["error"] or item["requirement"]
                    for item in clarification
                )
                update_autonomous_plan(
                    plan.plan_id, status="needs_clarification"
                )
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "invention_batch_clarification",
                    {
                        "batch_id": batch["batch_id"],
                        "proposal_ids": [
                            item["proposal_id"] for item in clarification
                        ],
                        "details": details,
                    },
                )
                update_task_status(task_id, "needs_clarification")
                return (
                    "I need more information to define the missing capability "
                    f"before generation: {details}"
                )
            insert_execution_trace(
                plan.plan_id,
                task_id,
                "invention_batch_updated",
                {
                    "batch_id": batch["batch_id"],
                    "status": batch["status"],
                    "integration_status": batch["integration_status"],
                    "proposals": [
                        {
                            "proposal_id": item["proposal_id"],
                            "invention_id": item["invention_id"],
                            "version": item["version"],
                            "status": item["status"],
                            "artifact_sha256": item["artifact_sha256"],
                            "error": item["error"],
                        }
                        for item in batch["proposals"]
                    ],
                },
            )
            pending = [
                item for item in batch["proposals"]
                if item["status"] == "pending_approval"
            ]
            if pending:
                update_autonomous_plan(
                    plan.plan_id,
                    status="awaiting_approval",
                    invention_id=pending[0]["invention_id"],
                    invention_version=pending[0]["version"],
                    invention_refs=[
                        {
                            "invention_id": item["invention_id"],
                            "version": item["version"],
                        }
                        for item in pending
                    ],
                )
                update_task_status(task_id, "awaiting_approval")
                proposal_summary = ", ".join(
                    f"{item['tool_name']} ({item['invention_id']} v{item['version']})"
                    for item in pending
                )
                return (
                    f"Validated batch {batch['batch_id']} is awaiting human approval "
                    f"for: {proposal_summary}. Nothing was activated. Review /approvals "
                    "and explicitly approve, then activate each accepted version."
                )

            update_autonomous_plan(plan.plan_id, status="batch_blocked")
            update_task_status(task_id, "blocked")
            failures = ", ".join(
                f"{item['tool_name']}: {item['status']}"
                + (f" ({item['error']})" if item["error"] else "")
                for item in batch["proposals"]
                if item["status"] not in {"active", "approved", "pending_approval"}
            )
            return (
                f"Capability batch {batch['batch_id']} did not reach human review "
                f"({batch['status']}). No candidate was activated. "
                f"Unresolved proposals: {failures or 'none'}."
            )

        if structured_request.intent != RequestIntent.EXECUTE:
            try:
                orchestration = await orchestrate_objective(
                    user_message,
                    structured_request=structured_request,
                    capability_analysis=capability_analysis,
                    plan=plan,
                    client=client,
                    model=MODEL,
                )
            except (
                ToolGenerationError,
                ToolSpecificationError,
                InventionWorkflowError,
                sqlite3.Error,
            ) as exc:
                update_task_status(task_id, "failed")
                stage = getattr(exc, "stage", None) or "persistence"
                invalid_fields = getattr(exc, "invalid_fields", ())
                detail = f"{stage} failed: {exc}"
                if invalid_fields:
                    detail += f" (invalid fields: {', '.join(invalid_fields)})"
                raise AgentExecutionError(
                    detail,
                    stage=stage,
                    invalid_fields=invalid_fields,
                ) from exc
            outcome = orchestration["outcome"]
            if outcome.get("status") == "needs_clarification":
                update_autonomous_plan(plan.plan_id, status="needs_clarification")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "clarification_requested",
                    {"missing": outcome.get("missing", [])},
                )
                update_task_status(task_id, "needs_clarification")
                missing = ", ".join(outcome.get("missing", []))
                return (
                    "I need more information before I can generate a safe tool: "
                    f"{missing}."
                )
            if outcome.get("status") == "unsupported":
                update_autonomous_plan(plan.plan_id, status="blocked")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "planning_blocked",
                    {"reason": outcome.get("message", "unsupported request")},
                )
                update_task_status(task_id, "blocked")
                return outcome["message"]
            if "invention" in outcome:
                invention = outcome["invention"]
                report = outcome["report"]
                sandbox = outcome["sandbox"]
                if invention.state == "awaiting_approval":
                    report_hash = hashlib.sha256(
                        invention.implementation.encode("utf-8")
                    ).hexdigest()
                    if (
                        getattr(report, "overall_assessment", None) != "passed"
                        or getattr(report, "source_sha256", None) != report_hash
                        or _persisted_lifecycle_state(
                            invention.invention_id,
                            invention.version,
                            invention.implementation,
                        ) != "pending"
                    ):
                        return _record_unverified_completion(
                            user_message,
                            task_id,
                            plan.plan_id,
                            "no persisted invention record, matching passing validation "
                            "report, and pending approval support this result",
                        )
                    update_autonomous_plan(
                        plan.plan_id,
                        status="awaiting_approval",
                        invention_id=invention.invention_id,
                        invention_version=invention.version,
                    )
                    insert_execution_trace(
                        plan.plan_id,
                        task_id,
                        "awaiting_human_approval",
                        {
                            "invention_id": invention.invention_id,
                            "version": invention.version,
                            "artifact_sha256": report_hash,
                        },
                    )
                    update_task_status(task_id, "completed")
                    return (
                        f"Generated {invention.name} (ID: {invention.invention_id}); "
                        f"independent validation passed and it is awaiting human approval. "
                        "It is not active. Review it with /approvals, then use /approve "
                        f"{invention.invention_id} and /activate {invention.invention_id} "
                        "only when ready."
                    )
                if invention.state == "validation_blocked":
                    update_autonomous_plan(plan.plan_id, status="validation_blocked")
                    insert_execution_trace(
                        plan.plan_id,
                        task_id,
                        "invention_validation_failed",
                        {
                            "invention_id": invention.invention_id,
                            "version": invention.version,
                            "stage": outcome.get("failure_stage"),
                            "failure_kind": sandbox.failure_kind,
                        },
                    )
                    update_task_status(task_id, "blocked")
                    return (
                        f"Generated {invention.name} (ID: {invention.invention_id}), "
                        f"but {outcome.get('failure_stage', 'validation')} is blocked: "
                        f"{sandbox.detail} The tool was not "
                        "submitted for approval or activated."
                    )
                update_autonomous_plan(plan.plan_id, status="failed")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "invention_validation_failed",
                    {
                        "invention_id": invention.invention_id,
                        "version": invention.version,
                        "stage": outcome.get("failure_stage"),
                        "failure_kind": sandbox.failure_kind,
                    },
                )
                update_task_status(task_id, "failed")
                return (
                    f"Generated {invention.name} (ID: {invention.invention_id}), but "
                    f"{outcome.get('failure_stage', 'validation')} stage failed "
                    f"({report.overall_assessment}): {sandbox.detail} "
                    "The tool was not submitted for approval or activated."
                )
            if outcome.get("status") == "completed":
                update_autonomous_plan(plan.plan_id, status="completed")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "discovery_completed",
                    {"registered_tool_count": len(outcome.get("tools", []))},
                )
                update_task_status(task_id, "completed")
                tools = outcome.get("tools", [])
                if not tools:
                    return "No tools are currently registered."
                return "Registered tools:\n" + "\n".join(
                    f"- {tool['name']}: {tool['description']}"
                    f"{'' if tool['enabled'] else ' (disabled)'}"
                    for tool in tools
                )
            update_autonomous_plan(plan.plan_id, status="blocked")
            insert_execution_trace(
                plan.plan_id,
                task_id,
                "planning_blocked",
                {"reason": str(outcome)},
            )
            update_task_status(task_id, "blocked")
            return str(outcome)

        messages = load_latest_checkpoint(task_id) if resume else None
        if messages is None:
            messages = initial_messages(user_message)
        else:
            messages = limit_tool_result_messages(messages)
        planning_context = {
            "decision": autonomous_plan.decision,
            "goals": autonomous_plan.analysis.goals,
            "constraints": autonomous_plan.analysis.constraints,
            "inputs": autonomous_plan.analysis.inputs,
            "resolved_inputs": autonomous_plan.analysis.resolved_inputs,
            "input_candidates": autonomous_plan.analysis.input_candidates,
            "task_inputs": [
                item.to_dict()
                for item in autonomous_plan.analysis.task_inputs
            ],
            "outputs": autonomous_plan.analysis.outputs,
            "success_criteria": autonomous_plan.analysis.success_criteria,
            "ordered_subtasks": [
                {
                    "id": item.subtask_id,
                    "description": item.description,
                    "depends_on": item.dependencies,
                    "reasoning_operations": item.reasoning_operations,
                    "operation_type": item.operation_type.value,
                    "input_contract": item.input_contract.to_dict(),
                    "output_contract": item.output_contract.to_dict(),
                    "requires_deterministic_execution": (
                        item.requires_deterministic_execution
                    ),
                    "validation_requirements": item.validation_requirements,
                    "source_evidence": item.source_evidence,
                }
                for item in autonomous_plan.subtasks
            ],
            "capability_mappings": [
                {
                    "requirement": item.requirement,
                    "selected": [candidate["name"] for candidate in item.selected],
                    "strategies": [strategy["name"] for strategy in item.strategies],
                    "status": item.status,
                    "execution_mode": item.execution_mode,
                    "proposed_execution_mode": item.proposed_execution_mode,
                    "verified_executable_coverage": (
                        item.verified_executable_coverage
                    ),
                    "subtask_id": item.subtask_id,
                }
                for item in autonomous_plan.mappings
            ],
            "gap_category": autonomous_plan.gap_assessment.category.value,
            "gap_rationale": autonomous_plan.gap_assessment.rationale,
        }
        messages.insert(1, {
            "role": "system",
            "content": (
                "Lacuna's persisted autonomous plan is guidance for this task. "
                "Use only registered tools supplied in the tool list, respect "
                "subtask dependency order, prefer the mapped existing capabilities, "
                "perform listed model_reasoning operations on prior tool results "
                "without inventing a tool for them, and never use model reasoning "
                "as a substitute for a requires_deterministic_execution operation, "
                "and do not claim a result without execution evidence. Present the "
                "final result in concise, readable prose or Markdown; do not dump "
                "raw JSON or tool output unless the user explicitly requested it. Plan: "
                + json.dumps(planning_context, ensure_ascii=False)
            ),
        })

        update_task_status(task_id, "running")
        insert_execution_trace(
            plan.plan_id,
            task_id,
            "execution_started",
            {"resume": resume, "invocation_source": invocation_source},
        )

        invalid_tool_calls = 0
        had_tool_calls = False
        latest_execution_results: dict[str, ToolResult] = {}
        failed_invocations: set[tuple[str, str]] = set()
        for _round in range(MAX_TOOL_ROUNDS):
            try:
                # Persist the latest recoverable state before every provider request.
                save_checkpoint(task_id, messages)
                response = await call_with_rate_limit_backoff(
                    client.chat.completions.create,
                    model=MODEL, messages=messages, tools=get_tool_schemas()
                )
            except GroqError as exc:
                try:
                    save_checkpoint(task_id, messages)
                except sqlite3.Error as db_exc:
                    print(f"[database-error] Could not save failed request state: {db_exc}")
                update_task_status(task_id, "failed")
                failure_summary = _failure_summary(latest_execution_results)
                error_message = provider_error_message(exc)
                if failure_summary:
                    error_message = (
                        f"{error_message}. A preceding tool also failed: "
                        f"{failure_summary}"
                    )
                raise AgentExecutionError(
                    error_message
                ) from exc

            message = response.choices[0].message

            if not message.tool_calls:
                answer = message.content or ""
                unresolved_failure = _failure_summary(latest_execution_results)
                if had_tool_calls and unresolved_failure:
                    return _record_unverified_completion(
                        user_message,
                        task_id,
                        plan.plan_id,
                        f"the latest tool execution was not successful ({unresolved_failure})",
                    )
                lifecycle_claims = _successful_lifecycle_claims(
                    answer, user_message
                )
                invention_evidence_claims = _claims_requiring_invention_evidence(
                    lifecycle_claims, answer, autonomous_plan
                )
                if invention_evidence_claims and not _lifecycle_claim_is_supported(
                    invention_evidence_claims,
                    _persisted_lifecycle_states_for_plan(
                        autonomous_plan, user_message
                    ),
                ):
                    return _record_unverified_completion(
                        user_message,
                        task_id,
                        plan.plan_id,
                        "no persisted invention record with a matching passing validation "
                        "report and approval state supports that claim",
                    )
                if (
                    _SUCCESS_CLAIM.search(answer)
                    and _ACTION_REQUEST.search(user_message)
                    and not any(
                        result.success for result in latest_execution_results.values()
                    )
                ):
                    return _record_unverified_completion(
                        user_message,
                        task_id,
                        plan.plan_id,
                        "no successful tool execution record supports that claim",
                    )
                if (
                    _SUCCESS_CLAIM.search(answer)
                    and re.search(r"\bpng\b", user_message, re.IGNORECASE)
                    and re.search(r"\bgr[ae]y(?:scale)?\b", user_message, re.IGNORECASE)
                    and not _has_verified_png_result(latest_execution_results)
                ):
                    return _record_unverified_completion(
                        user_message,
                        task_id,
                        plan.plan_id,
                        "no verified PNG grayscale output was recorded",
                    )
                answer = _present_answer(answer, user_message)
                update_task_status(task_id, "completed")
                update_autonomous_plan(plan.plan_id, status="completed")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "execution_completed",
                    {
                        "tool_execution_count": len(latest_execution_results),
                        "successful_tool_execution_count": sum(
                            result.success for result in latest_execution_results.values()
                        ),
                    },
                )
                record_experience(Experience(
                    objective=user_message,
                    classification="successful" if not gaps else "unresolved",
                    task_id=task_id,
                    content={"plan_id": plan.plan_id, "gaps": [gap.__dict__ for gap in gaps]},
                ))
                return answer

            requested_calls = list(message.tool_calls)
            had_tool_calls = True
            call_id_counts: dict[str, int] = {}
            for call in requested_calls:
                call_id = _call_id(call)
                if isinstance(call_id, str):
                    call_id_counts[call_id] = call_id_counts.get(call_id, 0) + 1
            duplicate_ids = {
                call_id for call_id, count in call_id_counts.items() if count > 1
            }
            valid_calls = [
                call for call in requested_calls
                if _is_registered_call(call) and _call_id(call) not in duplicate_ids
            ]
            invalid_calls = [
                call for call in requested_calls
                if (
                    not _is_registered_call(call)
                    or (
                        isinstance(_call_id(call), str)
                        and _call_id(call) in duplicate_ids
                    )
                )
            ]

            if valid_calls:
                name_overrides = {
                    _call_id(call): _tool_name(call)
                    for call in valid_calls
                    if _tool_name(call) != _function_name(call)
                }
                messages.append(serialize_assistant_tool_calls(
                    message, valid_calls, name_overrides=name_overrides
                ))

            for tool_call in requested_calls:
                tool_name = _tool_name(tool_call)
                call_id = _call_id(tool_call)
                if (
                    not _is_registered_call(tool_call)
                    or (isinstance(call_id, str) and call_id in duplicate_ids)
                ):
                    invalid_tool_calls += 1
                    error_type = (
                        "UnknownTool"
                        if isinstance(tool_name, str) and get_tool(tool_name) is None
                        else "InvalidToolCall"
                    )
                    result = _record_invalid_tool_call(tool_name, task_id, error_type)
                    latest_execution_results[str(tool_name)] = result
                    print(f"\n[tool-error] {result.content}")
                    continue
                if tool_name != _function_name(tool_call):
                    print(
                        "[tool-name-compat] Recognized the observed Groq channel "
                        f"artifact for {tool_name}."
                    )
                try:
                    raw_arguments = _function_arguments(tool_call)
                    if not isinstance(raw_arguments, str):
                        raise ValueError("Tool arguments must be a JSON string.")
                    arguments = json.loads(raw_arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    invocation_arguments = json.dumps(
                        arguments, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    invocation_key = (tool_name, invocation_arguments)
                    if invocation_key in failed_invocations:
                        result = _record_repeated_failed_invocation(
                            tool_name, task_id
                        )
                    else:
                        result = await call_tool(tool_name, arguments, task_id)
                        if not result.success:
                            failed_invocations.add(invocation_key)
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    result = ToolResult(
                        success=False, content=str(exc), error_type="InvalidArguments",
                        execution_id=str(uuid.uuid4()), duration_ms=0.0,
                    )
                    latest_execution_results[str(tool_name)] = result
                    try:
                        insert_execution(result, tool_name, task_id)
                    except sqlite3.Error as db_exc:
                        print(f"[database-error] Could not save malformed tool call: {db_exc}")
                else:
                    latest_execution_results[tool_name] = result

                status = "SUCCESS" if result.success else "FAILED"
                print(
                    f"\n[tool] {tool_name}\n"
                    f"[tool-result] {status} | ID: {result.execution_id} | "
                    f"Duration: {result.duration_ms} ms"
                )
                if not result.success:
                    print(f"[tool-error] {result.error_type}: {result.content}")
                insert_execution_trace(
                    plan.plan_id,
                    task_id,
                    "tool_execution",
                    {
                        "tool_name": tool_name,
                        "execution_id": result.execution_id,
                        "success": result.success,
                        "error_type": result.error_type,
                    },
                )
                _emit_runtime_event(
                    event_callback,
                    "tool",
                    task_id,
                    (
                        f"{tool_name} completed."
                        if result.success else (
                            f"{tool_name} failed: {result.error_type}: "
                            f"{result.content[:1_000]}"
                        )
                    ),
                    plan_id=plan.plan_id,
                    details={
                        "tool_name": tool_name,
                        "execution_id": result.execution_id,
                        "success": result.success,
                        "error_type": result.error_type,
                        "duration_ms": result.duration_ms,
                    },
                )

                messages.append(serialize_tool_result(
                    call_id,
                    (
                        result.content if result.success
                        else f"ToolError ({result.error_type}): {result.content}"
                    ),
                ))

            if invalid_calls:
                messages.append({
                    "role": "user",
                    "content": json.dumps({
                        "type": "tool_call_rejected",
                        "reason": "invalid_tool_call",
                        "instruction": (
                            "Do not retry that name. Choose an exact name from the "
                            "provided tool list or answer without a tool."
                        ),
                        "rejected_names": [
                            repr(_function_name(call)) for call in invalid_calls
                        ],
                    }),
                })

            save_checkpoint(task_id, messages)
            if invalid_tool_calls >= MAX_INVALID_TOOL_CALLS:
                raise AgentExecutionError(
                    f"Stopped after {MAX_INVALID_TOOL_CALLS} unregistered tool calls."
                )

        raise AgentExecutionError(
            f"Stopped after reaching the {MAX_TOOL_ROUNDS}-round tool-call limit."
        )
    except Exception as exc:
        update_task_status(task_id, "failed")
        if plan_persisted and autonomous_plan is not None:
            update_autonomous_plan(autonomous_plan.plan_id, status="failed")
            insert_execution_trace(
                autonomous_plan.plan_id,
                task_id,
                "execution_failed",
                {"error_type": type(exc).__name__},
            )
        raise
