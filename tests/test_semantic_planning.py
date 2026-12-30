import json
import tiktoken
import httpx
from pathlib import Path
from types import SimpleNamespace

import pytest
from groq import RateLimitError

from agent_harness.invention import groq_retry
from agent_harness.capabilities.models import CapabilityState
from agent_harness.capabilities.registry import CAPABILITY_REGISTRY
from agent_harness.planning.capability_mapper import map_capabilities
from agent_harness.planning.engine import build_autonomous_plan_semantic
from agent_harness.planning.engine import build_autonomous_plan
from agent_harness.planning.input_resolver import resolve_workspace_inputs
from agent_harness.planning.models import (
    InputBindingSource,
    ObjectiveAnalysis,
    OperationContract,
    OperationInputBinding,
    OperationType,
    Subtask,
    TaskInput,
    TaskInputDataType,
    TaskInputOrigin,
)
from agent_harness.planning.plan_validator import validate_plan
from agent_harness.planning.objective_analyzer import analyze_objective
from agent_harness.planning.semantic_decomposer import (
    MAX_COMPLETION_TOKENS,
    MAX_DECOMPOSITION_ATTEMPTS,
    SemanticDecompositionError,
    _prompt,
    _parse_operations,
    decompose_semantically,
)
from agent_harness.planning.task_decomposer import (
    _promote_in_memory_synthesis,
    decompose_tasks_semantically,
)
from agent_harness.tools import local_tools
from agent_harness.tools.registry import TOOL_REGISTRY
from agent_harness.storage import database
from agent_harness.storage.repositories import (
    fetch_invention_batch,
    fetch_latest_autonomous_plan,
    insert_autonomous_plan,
)
from agent_harness.tasks.manager import create_task


_EMPTY_INPUT = {
    "description": "Closed operation input.",
    "schema": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "input_bindings": [],
}
_OBJECT_OUTPUT = {
    "description": "Structured operation output.",
    "schema": {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    },
}


def _operation(
    operation_id,
    evidence,
    *,
    requirements=None,
    operation_type=OperationType.TOOL_EXECUTION,
    dependencies=None,
    input_contract=None,
    output_contract=None,
    deterministic=False,
):
    return Subtask(
        subtask_id=operation_id,
        description=f"Perform {operation_id}.",
        expected_outcome=f"{operation_id} is complete.",
        requirements=requirements or [operation_id],
        dependencies=dependencies or [],
        operation_type=operation_type,
        input_contract=OperationContract.from_dict(input_contract or _EMPTY_INPUT),
        output_contract=OperationContract.from_dict(output_contract or _OBJECT_OUTPUT),
        requires_deterministic_execution=deterministic,
        validation_requirements=[f"Validate {operation_id}."],
        source_evidence=evidence if isinstance(evidence, list) else [evidence],
    )


def _raw_operation(
    operation_id,
    evidence,
    *,
    requirement=None,
    operation_type="tool_execution",
    dependencies=None,
    input_contract=None,
    output_contract=None,
    deterministic=False,
    execution_constraints=None,
):
    return {
        "id": operation_id,
        "description": f"Perform {operation_id}.",
        "expected_outcome": f"{operation_id} is complete.",
        "operation_type": operation_type,
        "requirements": [requirement or operation_id],
        "input_contract": input_contract or _EMPTY_INPUT,
        "output_contract": output_contract or _OBJECT_OUTPUT,
        "requires_deterministic_execution": deterministic,
        "execution_constraints": execution_constraints or [],
        "validation_requirements": [f"Validate {operation_id}."],
        "source_evidence": [evidence],
        "dependencies": dependencies or [],
    }


class _FakeClient:
    def __init__(self, responses):
        self.response_values = list(responses)
        self.responses = iter(self.response_values)
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **request):
        self.calls.append(request)
        try:
            content = next(self.responses)
        except StopIteration:
            content = self.response_values[-1]
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _response(operations, task_inputs=()):
    return json.dumps({
        "schema_version": 2,
        "task_inputs": [item.to_dict() if isinstance(item, TaskInput) else item
                        for item in task_inputs],
        "operations": operations,
    })


@pytest.mark.asyncio
async def test_semantic_planner_retries_transient_groq_rate_limit(monkeypatch):
    objective = "Read records.csv and return the records."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.csv"],
        outputs=["the records"],
    )
    operation = _raw_operation(
        "read_records",
        objective,
        requirement="read records",
    )
    rate_limit = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "0.25"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    client = _FakeClient([rate_limit, _response([operation])])
    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    assert result.provenance["validation_outcome"] == "passed"
    assert len(client.calls) == 2
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_rate_limited_semantic_planning_uses_validated_simple_fallback(
    planning_workspace, monkeypatch
):
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "600"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)
    client = _FakeClient([error])

    plan, _ = await build_autonomous_plan_semantic(
        "Read a file",
        "rate-limited-simple-read",
        client=client,
        model="test-model",
    )

    assert plan.decomposition_provenance["provider_rate_limited"] is True
    assert plan.decision == "execute"
    assert plan.decomposition_method == "regex_conservative"
    assert plan.decomposition_status.value == "fallback"
    assert plan.validation_status.value == "passed"
    assert len(plan.subtasks) == 1
    assert plan.decomposition_provenance["provider_rate_limited"] is True
    assert delays == []


@pytest.mark.asyncio
async def test_rate_limited_complex_semantic_plan_remains_blocked(
    planning_workspace,
):
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "600"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    plan, _ = await build_autonomous_plan_semantic(
        "Read a file and write a report",
        "rate-limited-complex-task",
        client=_FakeClient([error]),
        model="test-model",
    )

    assert plan.decision == "blocked"
    assert plan.decomposition_method == "groq_semantic"
    assert plan.subtasks == []
    assert plan.invention_plans == []


def test_semantic_prompt_and_completion_fit_groq_token_budget():
    objective = (
        "Create a workflow that reads an iCalendar (.ics) file, extracts its "
        "calendar events into normalized JSON records, and identifies every "
        "pair of events that overlap in time. The output should contain the "
        "normalized events and a list of conflicting event pairs, including "
        "their overlap durations. Handle events with different time zones, "
        "all-day events, and events with missing or malformed fields. Preserve "
        "the original input file. Use existing capabilities wherever possible. "
        "If capabilities are missing, identify and invent what is necessary."
    )
    prompt = _prompt(objective, analyze_objective(objective))
    tokenizer = tiktoken.get_encoding("o200k_base")
    prompt_tokens = len(tokenizer.encode(prompt))

    assert "task_inputs is an array of task inputs (may be [])" in prompt
    assert "operations is an array of operations (minItems=1)" in prompt
    assert "constraints closed object (may be {}, optional keys" in prompt
    assert (
        "execution_constraints array of non-empty strings "
        "(optional, may be [])"
    ) in prompt
    assert (
        "validation_requirements array of non-empty strings minItems=1"
    ) in prompt
    assert "dependencies array of non-empty strings (may be [])" in prompt
    assert (
        "input_bindings array of bindings (may be [] only if there are no required"
    ) in prompt
    assert "enum array minItems=1" in prompt
    assert (
        "allowed_extensions array of unique strings minItems=1, each starting "
        "with a dot"
    ) in prompt
    assert "`.ics`, never `ics`" in prompt
    assert "in-memory summarizing, grouping, counting" in prompt
    assert "bound dependency outputs" in prompt
    assert "Every source_evidence Each evidence item" not in prompt
    assert prompt_tokens < 1_500
    assert prompt_tokens + MAX_COMPLETION_TOKENS < 6_000
    assert MAX_COMPLETION_TOKENS == 4_608
    assert MAX_DECOMPOSITION_ATTEMPTS == 6


@pytest.mark.asyncio
async def test_semantic_decomposer_repairs_requirement_and_evidence_field_types():
    objective = "Extracts its calendar events and returns normalized records."
    analysis = ObjectiveAnalysis(objective=objective)
    malformed = _raw_operation(
        "extract_events",
        "extracts its calendar events",
    )
    malformed["requirements"] = []
    malformed["source_evidence"] = "extracts its calendar events"
    valid = _raw_operation(
        "extract_events",
        "extracts its calendar events",
        requirement="extract calendar events",
    )
    client = _FakeClient([
        _response([malformed]),
        _response([valid]),
    ])

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    initial_prompt = client.calls[0]["messages"][-1]["content"]
    assert "requirements array of non-empty strings minItems=1" in initial_prompt
    assert "source_evidence array of non-empty strings minItems=1" in initial_prompt
    assert (
        '"requirements":["extract calendar events"],'
        '"source_evidence":["extracts its calendar events"]'
    ) in initial_prompt
    assert result.provenance["attempt_count"] == 2
    assert result.provenance["attempt_history"][0]["diagnostics"] == [
        "Response schema errors: operations.0.requirements [minItems]: [] "
        "should be non-empty; operations.0.source_evidence [type]: "
        "'extracts its calendar events' is not of type 'array'"
    ]


@pytest.mark.asyncio
async def test_semantic_decomposer_repairs_missing_extension_dot():
    objective = "Read calendar.ics."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["calendar.ics"],
    )
    invalid_input = _task_input(
        "calendar_file",
        "calendar.ics",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": ["ics"]},
    )
    valid_input = _task_input(
        "calendar_file",
        "calendar.ics",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".ics"]},
    )
    operation = _raw_operation("read", objective, requirement="read file")
    client = _FakeClient([
        _response([operation], [invalid_input]),
        _response([operation], [valid_input]),
    ])

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    repair = client.calls[1]["messages"][-1]["content"]
    assert len(client.calls) == 2
    assert "task_inputs.0.constraints.allowed_extensions.0 [pattern]" in repair
    assert "must start with a dot" in repair
    assert "`.ics`; `ics` is invalid" in repair
    assert result.task_inputs[0].constraints["allowed_extensions"] == [".ics"]
    assert result.provenance["attempt_history"][0]["response_sha256"]


def _task_binding(input_property, input_id):
    return {
        "input_property": input_property,
        "source_type": InputBindingSource.TASK_INPUT.value,
        "source_id": input_id,
        "source_property": None,
    }


def _output_binding(input_property, operation_id, output_property):
    return {
        "input_property": input_property,
        "source_type": InputBindingSource.OPERATION_OUTPUT.value,
        "source_id": operation_id,
        "source_property": output_property,
    }


def _object_contract(description, properties, required, bindings=None):
    contract = {
        "description": description,
        "schema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }
    if bindings is not None:
        contract["input_bindings"] = list(bindings)
    return contract


def _task_input(
    input_id,
    evidence,
    *,
    data_type=TaskInputDataType.STRING,
    constraints=None,
    required=True,
    origin=TaskInputOrigin.EXTERNAL,
    resource_path=None,
):
    return TaskInput(
        input_id=input_id,
        description=f"Input {input_id}.",
        data_type=data_type,
        required=required,
        constraints=constraints or {},
        source_evidence=[evidence],
        origin=origin,
        resource_path=resource_path,
    ).to_dict()


@pytest.fixture
def planning_workspace(monkeypatch, tmp_path):
    from agent_harness.capabilities.registry import CAPABILITY_REGISTRY
    from agent_harness.planning import engine as planning_engine

    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(planning_engine, "WORKSPACE", workspace)
    monkeypatch.setattr(local_tools, "WORKSPACE", workspace)
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "planning.sqlite3")
    local_tools.register_local_tools()
    database.initialize_database()
    yield workspace
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()


@pytest.mark.asyncio
async def test_workspace_listing_summary_is_reasoning_not_a_capability_gap(
    planning_workspace,
):
    objective = (
        "List all files currently in workspace and summarize their file "
        "extensions and sizes."
    )
    listing = _raw_operation(
        "list_workspace_files",
        objective,
        requirement="list all files currently in workspace",
        output_contract=_object_contract(
            "The workspace file listing.",
            {"listing": {"type": "string"}},
            ["listing"],
        ),
    ) | {
        "description": "List all files currently in workspace.",
        "expected_outcome": "The workspace file listing is available.",
    }
    summary = _raw_operation(
        "summarize_file_listing",
        "summarize their file extensions and sizes",
        requirement="summarize their file extensions and sizes",
        operation_type="deterministic_computation",
        dependencies=["list_workspace_files"],
        deterministic=True,
        input_contract=_object_contract(
            "The file listing returned by the prior operation.",
            {"listing": {"type": "string"}},
            ["listing"],
            [_output_binding("listing", "list_workspace_files", "listing")],
        ),
        output_contract=_object_contract(
            "A summary of file extensions and sizes.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    ) | {
        "description": "Summarize the file extensions and sizes in the listing.",
        "expected_outcome": "A concise summary of file extensions and sizes.",
    }
    client = _FakeClient([_response([listing, summary])])

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        "workspace-summary-task",
        client=client,
        model="test-model",
    )

    listing_mapping = next(
        item for item in plan.mappings
        if item.subtask_id == "list_workspace_files"
    )
    summary_mapping = next(
        item for item in plan.mappings
        if item.subtask_id == "summarize_file_listing"
    )
    assert plan.decision == "execute"
    assert listing_mapping.selected[0]["name"] == "list_files"
    assert summary_mapping.execution_mode == "model_reasoning"
    assert summary_mapping.status == "reasoning_available"
    assert capability_analysis.gaps == []
    assert plan.invention_plans == []
    assert plan.decomposition_provenance["deterministic_repairs"] == [
        {
            "operation_id": "summarize_file_listing",
            "previous_operation_type": "deterministic_computation",
            "previous_requires_deterministic_execution": True,
            "operation_type": "model_reasoning",
        }
    ]


@pytest.mark.asyncio
async def test_missing_or_outside_read_path_blocks_planning_before_invention(
    planning_workspace,
):
    objective = "Read /etc/passwd and return its contents as JSON."
    client = _FakeClient([])

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        "outside-file-task",
        client=client,
        model="test-model",
        workspace=planning_workspace,
    )

    assert plan.decision == "clarify"
    assert plan.invention_plans == []
    assert plan.analysis.inputs == ["/etc/passwd"]
    assert any("outside the workspace" in item
               for item in plan.analysis.clarification_questions)
    assert capability_analysis.gaps == []
    assert client.calls == []


@pytest.mark.asyncio
async def test_unselected_log_file_requests_input_before_invention(
    planning_workspace,
):
    objective = (
        "Parse a plain-text server log file, count occurrences by log level "
        "(INFO, WARN, ERROR), and extract the top 5 most frequent error "
        "messages as JSON. Do not modify the log file."
    )
    client = _FakeClient([])

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        "unselected-log-task",
        client=client,
        model="test-model",
        workspace=planning_workspace,
    )

    assert plan.decision == "clarify"
    assert plan.invention_plans == []
    assert capability_analysis.gaps == []
    assert any("Which workspace file" in question
               for question in plan.analysis.clarification_questions)
    assert client.calls == []

    selected_file = analyze_objective(
        objective + " Use workspace/logs/server.log as the input."
    )
    assert selected_file.inputs == ["logs/server.log"]
    assert not selected_file.needs_clarification


@pytest.mark.asyncio
async def test_missing_log_path_blocks_before_invention(planning_workspace):
    objective = "Parse workspace/missing-server.log and count log levels."
    client = _FakeClient([])

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        "missing-log-task",
        client=client,
        model="test-model",
        workspace=planning_workspace,
    )

    assert plan.decision == "clarify"
    assert plan.invention_plans == []
    assert capability_analysis.gaps == []
    assert plan.analysis.inputs == ["missing-server.log"]
    assert any("couldn't find" in question
               for question in plan.analysis.clarification_questions)
    assert client.calls == []


@pytest.mark.asyncio
async def test_mixed_file_listing_operation_keeps_synthesis_out_of_capability_gaps(
    planning_workspace,
):
    objective = (
        "List all files currently in workspace and summarize their file "
        "extensions and sizes."
    )
    combined = _raw_operation(
        "list_and_summarize_files",
        objective,
        requirement="list all files in workspace",
        deterministic=True,
        output_contract=_object_contract(
            "Summary of workspace files by extension and size.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    ) | {
        "description": (
            "List all files in the workspace and compute a summary of "
            "file extensions and sizes."
        ),
        "expected_outcome": "A summary of workspace files by extension and size.",
        "requirements": [
            "list all files in workspace",
            "summarize file extensions and sizes",
        ],
    }

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        "mixed-file-summary-task",
        client=_FakeClient([_response([combined])]),
        model="test-model",
    )

    operation = plan.subtasks[0]
    listing_mapping = next(
        item for item in plan.mappings
        if item.requirement == "list all files in workspace"
    )
    reasoning_mapping = next(
        item for item in plan.mappings
        if item.requirement == "summarize file extensions and sizes"
    )
    assert plan.decision == "execute"
    assert operation.operation_type == OperationType.TOOL_EXECUTION
    assert operation.requirements == ["list all files in workspace"]
    assert operation.reasoning_operations == [
        "summarize file extensions and sizes"
    ]
    assert listing_mapping.selected[0]["name"] == "list_files"
    assert reasoning_mapping.execution_mode == "model_reasoning"
    assert reasoning_mapping.status == "reasoning_available"
    assert capability_analysis.gaps == []
    assert plan.invention_plans == []
    assert plan.decomposition_provenance["deterministic_repairs"] == [
        {
            "operation_id": "list_and_summarize_files",
            "previous_operation_type": "tool_execution",
            "previous_requires_deterministic_execution": True,
            "operation_type": "tool_execution",
            "promotion_mode": "mixed_operation",
        }
    ]


def test_log_file_analysis_splits_read_from_text_analysis():
    task_input = TaskInput(
        input_id="sample_log_txt",
        description="Log file to parse.",
        data_type=TaskInputDataType.FILE_PATH,
        required=True,
        source_evidence=["sample_log.txt"],
        origin=TaskInputOrigin.WORKSPACE_RESOURCE,
        resource_path="sample_log.txt",
    )
    operation = _operation(
        "analyze_log",
        "Parse the log file and count/error-summary it.",
        requirements=[
            "parse log file",
            "count log level occurrences",
            "extract top 5 error messages",
        ],
        operation_type=OperationType.TOOL_EXECUTION,
        input_contract=_object_contract(
            "Selected log file.",
            {"log_file_path": {"type": "string", "format": "path"}},
            ["log_file_path"],
            [_task_binding("log_file_path", "sample_log_txt")],
        ),
        output_contract=_object_contract(
            "Counts and top error messages.",
            {
                "counts": {"type": "object"},
                "top_errors": {"type": "array"},
            },
            ["counts", "top_errors"],
        ),
        deterministic=True,
    )

    operations = [operation]
    repairs = _promote_in_memory_synthesis(operations, [task_input])

    assert repairs[0]["promotion_mode"] == "file_read_plus_model_analysis"
    assert operation.operation_type == OperationType.TOOL_EXECUTION
    assert operation.requirements == ["read file"]
    assert operation.output_contract.schema["type"] == "string"
    analysis = operations[1]
    assert analysis.operation_type == OperationType.MODEL_REASONING
    assert analysis.dependencies == [operation.subtask_id]
    assert analysis.reasoning_operations == [
        "count log level occurrences",
        "extract top 5 error messages",
    ]


def test_existing_log_parser_prevents_generic_file_analysis_split(
    planning_workspace,
):
    from agent_harness.tools.models import Tool
    from agent_harness.tools.registry import register_tool

    register_tool(Tool(
        name="parse_and_aggregate_log",
        description=(
            "Parse plain-text server log files, count occurrences by log "
            "level, and extract the most frequent error message."
        ),
        parameters={
            "type": "object",
            "properties": {"filename": {"type": "string"}},
            "required": ["filename"],
        },
        source="invention",
        executor=lambda **_kwargs: {},
        supported_operations=[
            "Parse plain-text server log files.",
            "Count occurrences by log level.",
            "Extract the most frequent error message.",
        ],
    ))
    task_input = TaskInput(
        input_id="sample_log_txt",
        description="Log file to parse.",
        data_type=TaskInputDataType.FILE_PATH,
        required=True,
        source_evidence=["sample_log.txt"],
        origin=TaskInputOrigin.WORKSPACE_RESOURCE,
        resource_path="sample_log.txt",
    )
    operation = _operation(
        "analyze_log",
        "Parse the log file and count/error-summary it.",
        requirements=[
            "parse sample_log.txt",
            "count log level occurrences",
            "extract top 5 error messages",
        ],
        input_contract=_object_contract(
            "Selected log file.",
            {"filename": {"type": "string", "format": "path"}},
            ["filename"],
            [_task_binding("filename", "sample_log_txt")],
        ),
        deterministic=True,
    )

    repairs = _promote_in_memory_synthesis([operation], [task_input])

    assert repairs == []
    assert operation.requirements == [
        "parse sample_log.txt",
        "count log level occurrences",
        "extract top 5 error messages",
    ]
    assert operation.operation_type == OperationType.TOOL_EXECUTION
    mappings, capability_analysis = map_capabilities(
        "Parse sample_log.txt, count log level occurrences, and extract the "
        "top 5 error messages.",
        [operation],
    )

    assert [mapping.selected[0]["name"] for mapping in mappings] == [
        "parse_and_aggregate_log",
        "parse_and_aggregate_log",
        "parse_and_aggregate_log",
    ]
    assert capability_analysis.gaps == []


def test_exact_deterministic_synthesis_is_not_promoted_to_model_reasoning():
    operation = _operation(
        "exact_count",
        "Count exact records.",
        requirements=["count exact records"],
        operation_type=OperationType.DETERMINISTIC_COMPUTATION,
        dependencies=["read_records"],
        input_contract=_object_contract(
            "Records from the previous operation.",
            {"records": {"type": "array"}},
            ["records"],
            [_output_binding("records", "read_records", "records")],
        ),
        deterministic=True,
    )

    repairs = _promote_in_memory_synthesis([operation], [])

    assert repairs == []
    assert operation.operation_type == OperationType.DETERMINISTIC_COMPUTATION
    assert operation.requires_deterministic_execution is True


def test_semantic_response_rejects_missing_or_malformed_contracts():
    incomplete = _raw_operation("read", "Read the file.")
    del incomplete["input_contract"]
    with pytest.raises(ValueError, match="schema errors"):
        _parse_operations(_response([incomplete]))

    malformed = _raw_operation(
        "read",
        "Read the file.",
        input_contract={
            **_EMPTY_INPUT,
            "schema": {"type": "not-a-json-schema-type"},
        },
    )
    with pytest.raises(ValueError, match="invalid input JSON Schema"):
        _parse_operations(_response([malformed]))


@pytest.mark.asyncio
async def test_semantic_decomposer_repairs_incomplete_response_with_bounded_retries():
    objective = "Read records.json and serialize the result."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.json"],
        outputs=["the result"],
    )
    client = _FakeClient([
        "{not json",
        _response([]),
        _response([_raw_operation("read", "Read records.json.")]),
    ])

    result = await decompose_semantically(
        objective, analysis, client=client, model="test-model"
    )

    assert len(client.calls) == 3
    assert result.provenance["attempt_count"] == 3
    assert result.provenance["validation_outcome"] == "passed"
    assert result.provenance["provider"] == "groq"
    assert len(result.provenance["objective_sha256"]) == 64
    assert len(result.provenance["response_sha256"]) == 64
    assert "Regenerate the complete JSON plan" in (
        client.calls[1]["messages"][-1]["content"]
    )
    assert [len(call["messages"]) for call in client.calls] == [2, 3, 3]
    assert all(
        call["max_completion_tokens"] == MAX_COMPLETION_TOKENS
        for call in client.calls
    )
    assert all(
        message["role"] != "assistant"
        for call in client.calls[1:]
        for message in call["messages"]
    )


@pytest.mark.asyncio
async def test_invalid_input_contract_gets_actionable_schema_feedback_and_retries():
    objective = "Read records.json."
    analysis = ObjectiveAnalysis(objective=objective, inputs=["records.json"])
    malformed = _raw_operation("read", "Read records.json.")
    malformed["input_contract"] = {
        "description": "Input data.",
        "schema": _EMPTY_INPUT["schema"],
    }
    valid = _raw_operation("read", "Read records.json.")
    client = _FakeClient([
        _response([malformed]),
        _response([valid]),
    ])

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    repair_prompt = client.calls[1]["messages"][-1]["content"]
    assert len(client.calls) == 2
    assert "operations.0.input_contract [required]" in repair_prompt
    assert "'input_bindings' is a required property" in repair_prompt
    assert "source_operation_ids" in repair_prompt
    original_prompt = client.calls[1]["messages"][1]["content"]
    assert (
        "input_contract has exactly: description non-empty string, schema object, "
        "input_bindings array of bindings"
    ) in original_prompt
    assert '"source_type":"operation_output"' in original_prompt
    assert "fan-in" in original_prompt
    assert result.provenance["attempt_count"] == 2
    assert result.provenance["attempt_history"][0]["response_sha256"]
    assert "operations.0.input_contract [required]" in (
        result.provenance["attempt_history"][0]["diagnostics"][0]
    )


@pytest.mark.asyncio
async def test_plan_repair_guides_grounded_requirements_and_deterministic_types():
    objective = (
        "Read a calendar file, extract event records, normalize time zone data, "
        "and calculate overlap durations."
    )
    analysis = ObjectiveAnalysis(objective=objective)
    invalid_operations = [
        _raw_operation(
            "read",
            objective,
            requirement="read file",
        ),
        _raw_operation(
            "parse_ics_events",
            objective,
            requirement="parse calendar format",
            operation_type="structured_parsing",
            dependencies=["read"],
            deterministic=True,
        ),
        _raw_operation(
            "normalize_events",
            objective,
            requirement="convert event times to utc",
            operation_type="data_transformation",
            dependencies=["parse_ics_events"],
            deterministic=True,
        ),
        _raw_operation(
            "detect_overlaps",
            objective,
            requirement="calculate overlap durations",
            operation_type="model_reasoning",
            dependencies=["normalize_events"],
            deterministic=True,
        ),
    ]
    corrected_operations = [
        _raw_operation(
            "read",
            objective,
            requirement="read file",
        ),
        _raw_operation(
            "extract_events",
            objective,
            requirement="extract event records",
            operation_type="structured_parsing",
            dependencies=["read"],
            deterministic=True,
        ),
        _raw_operation(
            "normalize_times",
            objective,
            requirement="normalize time zone data",
            operation_type="data_transformation",
            dependencies=["extract_events"],
            deterministic=True,
        ),
        _raw_operation(
            "detect_overlaps",
            objective,
            requirement="calculate overlap durations",
            operation_type="deterministic_computation",
            dependencies=["normalize_times"],
            deterministic=True,
        ),
    ]
    client = _FakeClient([
        _response(invalid_operations),
        _response(corrected_operations),
    ])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    repair_prompt = client.calls[1]["messages"][-1]["content"]
    assert validation.valid
    assert len(client.calls) == 2
    assert "requirement 'parse calendar format' is not grounded" in repair_prompt
    assert "Do not add unstated implementation details, conversions" in repair_prompt
    assert "operation_type='model_reasoning'" in (
        repair_prompt
    )
    assert "keep requires_deterministic_execution=true" in repair_prompt
    assert "do not clear the flag" in repair_prompt
    assert decomposition.subtasks[-1].operation_type == (
        OperationType.DETERMINISTIC_COMPUTATION
    )
    assert decomposition.subtasks[-1].requires_deterministic_execution


@pytest.mark.asyncio
async def test_plan_repair_grounds_output_assembly_requirement_in_objective():
    objective = (
        "Read a calendar file, extract event records, and return the records."
    )
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["calendar file"],
        outputs=["records"],
    )
    invalid_operations = [
        _raw_operation("read_calendar", objective, requirement="read file"),
        _raw_operation(
            "extract_events",
            objective,
            requirement="extract event records",
            dependencies=["read_calendar"],
        ),
        _raw_operation(
            "assemble_output",
            objective,
            requirement="produce final result",
            dependencies=["extract_events"],
        ),
    ]
    corrected_operations = [
        *invalid_operations[:2],
        _raw_operation(
            "assemble_output",
            objective,
            requirement="return records",
            dependencies=["extract_events"],
        ),
    ]
    client = _FakeClient([
        _response(invalid_operations),
        _response(corrected_operations),
    ])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    repair_prompt = client.calls[1]["messages"][-1]["content"]
    assert validation.valid
    assert len(client.calls) == 2
    assert "requirement 'produce final result' is not grounded" in repair_prompt
    assert (
        "Replace each rejected requirement with a short, exact objective excerpt"
        in repair_prompt
    )
    assert "source_evidence quote does not substitute" in repair_prompt
    assert decomposition.provenance["attempt_history"][0]["diagnostics"] == [
        "Plan validation errors: assemble_output: requirement 'produce final "
        "result' is not grounded in the objective"
    ]


@pytest.mark.asyncio
async def test_semantic_retry_repairs_missing_action_and_ungrounded_assembly():
    objective = (
        "A workflow reads records.json and serializes normalized records. "
        "The output should contain normalized records."
    )
    analysis = analyze_objective(objective)
    task_input = _task_input(
        "records_file",
        "records.json",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".json"]},
    )

    def read_operation(include_action):
        operation = _raw_operation(
            "read_file",
            "reads records.json",
            requirement="read file" if include_action else "records.json",
            input_contract=_object_contract(
                "Source file path.",
                {"filename": {"type": "string", "format": "path"}},
                ["filename"],
                [_task_binding("filename", "records_file")],
            ),
            output_contract=_object_contract(
                "Source file contents.",
                {"content": {"type": "string"}},
                ["content"],
            ),
        )
        operation["description"] = (
            "Read records.json from the supplied path."
            if include_action else "Access the supplied records path."
        )
        operation["expected_outcome"] = (
            "The file contents are available."
            if include_action else "The source content is available."
        )
        operation["validation_requirements"] = ["Check the source path."]
        return operation

    def serialize_operation(requirement):
        return _raw_operation(
            "assemble_output",
            "serializes normalized records",
            requirement=requirement,
            dependencies=["read_file"],
            input_contract=_object_contract(
                "Source text.",
                {"content": {"type": "string"}},
                ["content"],
                [_output_binding("content", "read_file", "content")],
            ),
            output_contract=_object_contract(
                "Normalized records.",
                {"records": {"type": "array", "items": {"type": "object"}}},
                ["records"],
            ),
        ) | {
            "description": "Serialize normalized records.",
            "expected_outcome": "Normalized records are serialized.",
            "validation_requirements": ["Check the serialized records."],
        }

    invalid_operations = [
        read_operation(include_action=False),
        serialize_operation("assemble final output"),
    ]
    malformed_operations = [
        *invalid_operations,
        {
            **_raw_operation("extra", "records.json"),
            "source_evidence": [],
        },
    ]
    corrected_operations = [
        read_operation(include_action=True),
        serialize_operation("serialize normalized records"),
    ]
    client = _FakeClient([
        _response(invalid_operations, [task_input]),
        _response(malformed_operations, [task_input]),
        _response(invalid_operations, [task_input]),
        _response(corrected_operations, [task_input]),
    ])

    def validate(task_inputs, operations):
        return validate_plan(objective, analysis, operations, task_inputs).errors

    decomposition = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
        validate_subtasks=validate,
    )

    repair_prompt = client.calls[3]["messages"][-1]["content"]
    assert len(client.calls) == 4
    assert "requirement 'assemble final output' is not grounded" in repair_prompt
    assert "Requested outcome action 'reads' is not represented" in repair_prompt
    assert "The validator rejected these exact requirement values" in repair_prompt
    assert "operation ID, evidence quote, or input binding alone does not count" in (
        repair_prompt
    )
    assert decomposition.provenance["attempt_count"] == 4
    assert decomposition.subtasks[0].requirements == ["read file"]
    assert decomposition.subtasks[1].requirements == [
        "serialize normalized records"
    ]


@pytest.mark.asyncio
async def test_semantic_retry_repairs_binding_grounding_action_and_output_evidence():
    objective = "Reads records.json and returns the records."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.json"],
        outputs=["the records"],
    )
    task_input = _task_input(
        "records_file",
        "records.json",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".json"]},
    )
    invalid_operation = _raw_operation(
        "read_records",
        "Reads records.json",
        requirement="detect overlapping events",
        input_contract=_object_contract(
            "The path to read.",
            {"file_path": {"type": "string", "format": "path"}},
            ["file_path"],
            [_task_binding("filename", "records_file")],
        ),
    ) | {
        "description": "Access the supplied records path.",
        "expected_outcome": "Source content is available.",
        "validation_requirements": ["Check the source path."],
    }
    valid_operation = _raw_operation(
        "read_records",
        objective,
        requirement="read file",
        input_contract=_object_contract(
            "The path to read.",
            {"file_path": {"type": "string", "format": "path"}},
            ["file_path"],
            [_task_binding("file_path", "records_file")],
        ),
        output_contract=_object_contract(
            "The returned records.",
            {"records": {"type": "array", "items": {"type": "string"}}},
            ["records"],
        ),
    ) | {
        "description": "Read records.json and return the records.",
        "expected_outcome": "The records are returned.",
    }
    client = _FakeClient([
        *[_response([invalid_operation], [task_input]) for _ in range(5)],
        _response([valid_operation], [task_input]),
    ])

    def validate(task_inputs, operations):
        return validate_plan(objective, analysis, operations, task_inputs).errors

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
        validate_subtasks=validate,
    )

    repair_prompt = client.calls[-1]["messages"][-1]["content"]
    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    assert "read_records.input_property='filename'" in repair_prompt
    assert "declare that exact property in the closed input schema" in repair_prompt
    assert "requirement 'detect overlapping events' is not grounded" in repair_prompt
    assert "Replace each rejected requirement with a short, exact objective excerpt" in (
        repair_prompt
    )
    assert "Requested outcome action 'Reads' is not represented" in repair_prompt
    assert "Copy each action verb from the objective" in repair_prompt
    assert "Objective output is not covered by operation evidence: the records" in (
        repair_prompt
    )
    assert "copy the complete value verbatim from the objective" in repair_prompt
    assert result.provenance["attempt_count"] == MAX_DECOMPOSITION_ATTEMPTS
    assert [
        item["validation_outcome"]
        for item in result.provenance["attempt_history"]
    ] == ["failed"] * 5 + ["passed"]
    assert result.subtasks[0].input_contract.input_bindings[0].input_property == (
        "file_path"
    )


@pytest.mark.asyncio
async def test_plan_repair_copies_evidence_and_covers_preservation_constraint():
    objective = (
        "Read records.csv, identify matching rows, and return matching rows. "
        "Preserve the original input file."
    )
    preservation = "Preserve the original input file"
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.csv"],
        outputs=["matching rows"],
        constraints=[preservation],
        success_criteria=[preservation],
    )
    invalid_operations = [
        _raw_operation(
            "read_records",
            "Read records.csv",
            requirement="read file",
        ),
        _raw_operation(
            "identify_rows",
            "identifies matching rows",
            requirement="identify matching rows",
            dependencies=["read_records"],
        ),
        _raw_operation(
            "assemble_output",
            "return matching rows",
            requirement="assemble final result",
            dependencies=["identify_rows"],
        ),
    ]
    corrected_read = _raw_operation(
        "read_records",
        "Read records.csv",
        requirement="read file",
    )
    corrected_read["source_evidence"].append(preservation)
    corrected_operations = [
        corrected_read,
        _raw_operation(
            "identify_rows",
            "identify matching rows",
            requirement="identify matching rows",
            dependencies=["read_records"],
        ),
        _raw_operation(
            "assemble_output",
            "return matching rows",
            requirement="return matching rows",
            dependencies=["identify_rows"],
            execution_constraints=[preservation],
        ),
    ]
    client = _FakeClient([
        _response(invalid_operations),
        _response(corrected_operations),
    ])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    repair_prompt = client.calls[1]["messages"][-1]["content"]
    assert validation.valid
    assert len(client.calls) == 2
    assert (
        "Preserve exact wording, including articles, possessives, and verb "
        "inflections"
    ) in repair_prompt
    assert "covering every listed input, output, constraint, or success criterion" in (
        repair_prompt
    )
    assert "keep it in execution_constraints, not requirements" in repair_prompt
    first_diagnostic = decomposition.provenance["attempt_history"][0]["diagnostics"][0]
    assert "identifies matching rows' is not a normalized substring" in (
        first_diagnostic
    )
    assert "requirement 'assemble final result' is not grounded" in first_diagnostic
    assert "Objective constraint is not covered by operation evidence" in (
        first_diagnostic
    )
    assert "Objective success criterion is not covered by operation evidence" in (
        first_diagnostic
    )


@pytest.mark.asyncio
async def test_semantic_decomposer_fails_after_maximum_attempts():
    objective = "Read records.json."
    analysis = ObjectiveAnalysis(objective=objective, inputs=["records.json"])
    client = _FakeClient(["{}", "[]", "{bad"])

    with pytest.raises(
        SemanticDecompositionError,
        match=f"after {MAX_DECOMPOSITION_ATTEMPTS} attempts",
    ) as error:
        await decompose_semantically(
            objective, analysis, client=client, model="test-model"
        )

    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    assert error.value.provenance["validation_outcome"] == "failed"


@pytest.mark.asyncio
async def test_final_output_repair_fails_closed_without_complete_output_evidence():
    objective = "Read records.json and return the records."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.json"],
        outputs=["the records"],
    )
    operation = _raw_operation(
        "return_results",
        "Read records.json.",
        requirement="assemble final output",
    )
    client = _FakeClient([
        _response([operation])
        for _ in range(MAX_DECOMPOSITION_ATTEMPTS)
    ])

    def validate(task_inputs, operations):
        return validate_plan(objective, analysis, operations, task_inputs).errors

    with pytest.raises(SemanticDecompositionError) as error:
        await decompose_semantically(
            objective,
            analysis,
            client=client,
            model="test-model",
            validate_subtasks=validate,
        )

    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    assert "requirement 'assemble final output' is not grounded" in str(error.value)
    assert "Objective output is not covered by operation evidence: the records" in (
        str(error.value)
    )
    assert error.value.provenance["validation_outcome"] == "failed"


@pytest.mark.asyncio
async def test_final_retry_adds_evidence_only_for_declared_execution_constraint():
    objective = "Read records.csv. Preserve the original input file."
    preservation = "Preserve the original input file"
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.csv"],
        constraints=[preservation],
        success_criteria=[preservation],
    )
    operation = _raw_operation(
        "read_records",
        "Read records.csv.",
        requirement="read file",
        execution_constraints=[preservation],
    )
    client = _FakeClient([
        _response([operation])
        for _ in range(MAX_DECOMPOSITION_ATTEMPTS)
    ])

    def validate(task_inputs, operations):
        return validate_plan(objective, analysis, operations, task_inputs).errors

    decomposition = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
        validate_subtasks=validate,
    )

    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    assert decomposition.subtasks[0].source_evidence == [
        "Read records.csv.",
        preservation,
    ]
    assert decomposition.provenance["validation_outcome"] == "passed"
    assert decomposition.provenance["deterministic_repairs"] == [
        {
            "operation_id": "read_records",
            "source_evidence_added": preservation,
        }
    ]
    assert decomposition.provenance["attempt_history"][-1][
        "validation_outcome"
    ] == "passed_after_grounded_repair"


@pytest.mark.asyncio
async def test_final_retry_does_not_invent_missing_execution_constraint():
    objective = "Read records.csv. Preserve the original input file."
    preservation = "Preserve the original input file"
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["records.csv"],
        constraints=[preservation],
        success_criteria=[preservation],
    )
    operation = _raw_operation(
        "read_records",
        "Read records.csv.",
        requirement="read file",
    )
    client = _FakeClient([
        _response([operation])
        for _ in range(MAX_DECOMPOSITION_ATTEMPTS)
    ])

    def validate(task_inputs, operations):
        return validate_plan(objective, analysis, operations, task_inputs).errors

    with pytest.raises(SemanticDecompositionError) as error:
        await decompose_semantically(
            objective,
            analysis,
            client=client,
            model="test-model",
            validate_subtasks=validate,
        )

    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    assert "Objective constraint is not covered by operation evidence" in (
        str(error.value)
    )
    assert error.value.provenance["validation_outcome"] == "failed"


def test_validator_rejects_ungrounded_evidence_and_uncovered_outputs():
    objective = "Read events.ics and serialize normalized events."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["events.ics"],
        outputs=["normalized events"],
    )
    subtask = _operation(
        "read",
        "Read a private database.",
        requirements=["read events.ics"],
    )

    result = validate_plan(objective, analysis, [subtask])

    assert not result.valid
    assert any("normalized substring" in item for item in result.errors)
    assert any("Read a private database." in item for item in result.errors)
    assert any("output is not covered" in item for item in result.errors)


def test_validator_normalizes_unicode_compatibility_hyphens_in_evidence():
    objective = "Handle events with different time zones, all-day events."
    analysis = ObjectiveAnalysis(objective=objective)
    operation = _operation(
        "handle_events",
        "Handle events with different time zones, all\u2011day events.",
        requirements=["handle events"],
    )

    result = validate_plan(objective, analysis, [operation])

    assert result.valid


@pytest.mark.asyncio
async def test_semantic_decomposer_repairs_split_output_evidence():
    objective = "Serialize normalized event records and conflicting event pairs."
    analysis = analyze_objective(objective)
    output = analysis.outputs[0]
    invalid_operation = _raw_operation(
        "serialize",
        "normalized event records",
        requirement="serialize normalized event records",
    )
    invalid_operation["source_evidence"].append("conflicting event pairs")
    valid_operation = _raw_operation(
        "serialize",
        output,
        requirement="serialize normalized event records",
    )
    client = _FakeClient([
        _response([invalid_operation]),
        _response([valid_operation]),
    ])

    def validate(task_inputs, operations):
        return validate_plan(
            objective, analysis, operations, task_inputs
        ).errors

    result = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
        validate_subtasks=validate,
    )

    repair_prompt = client.calls[1]["messages"][-1]["content"]
    assert len(client.calls) == 2
    assert "complete value verbatim" in repair_prompt
    assert repr(output) in repair_prompt
    assert len(result.subtasks[0].source_evidence) == 1
    assert result.subtasks[0].source_evidence[0] == output
    assert result.provenance["attempt_history"][0]["diagnostics"] == [
        "Plan validation errors: Objective output is not covered by operation "
        f"evidence: {output}"
    ]


def test_validator_rejects_omitted_requested_operation_and_unsupported_requirement():
    objective = "Read events.ics and calculate overlap durations."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["events.ics"],
        success_criteria=["calculate overlap durations"],
    )
    only_read = _operation(
        "read",
        objective,
        requirements=["read events.ics"],
    )
    result = validate_plan(objective, analysis, [only_read])
    assert any("calculate" in item and "not represented" in item
               for item in result.errors)

    only_read.requirements = ["delete a remote account"]
    result = validate_plan(objective, analysis, [only_read])
    assert any("not grounded in the objective" in item for item in result.errors)


def test_validator_accepts_parallel_branches_and_checks_dependency_first_order():
    objective = "Read events.ics, parse calendar components, and calculate overlap durations."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["events.ics"],
        success_criteria=["calculate overlap durations"],
    )
    root = _operation(
        "read",
        "Read events.ics",
        requirements=["read events.ics"],
        output_contract={
            "description": "Parsed source text.",
            "schema": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
                "additionalProperties": False,
            },
        },
    )
    branch_one = _operation(
        "parse",
        "parse calendar components",
        requirements=["parse calendar components"],
        operation_type=OperationType.STRUCTURED_PARSING,
        dependencies=["read"],
        input_contract={
            "description": "Text from the source file.",
            "schema": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
                "additionalProperties": False,
            },
            "input_bindings": [
                _output_binding("content", "read", "content")
            ],
        },
    )
    branch_two = _operation(
        "calculate",
        "calculate overlap durations",
        requirements=["calculate overlap durations"],
        operation_type=OperationType.DETERMINISTIC_COMPUTATION,
        dependencies=["read"],
        deterministic=True,
    )

    result = validate_plan(objective, analysis, [root, branch_one, branch_two])

    assert result.valid
    assert [item.subtask_id for item in result.ordered_subtasks] == [
        "read", "parse", "calculate"
    ]


def test_validator_rejects_cycles_and_non_topological_dependencies():
    objective = "Parse records and transform records."
    analysis = ObjectiveAnalysis(objective=objective)
    first = _operation(
        "first",
        "Parse records",
        requirements=["parse records"],
        dependencies=["second"],
    )
    second = _operation(
        "second",
        "transform records",
        requirements=["transform records"],
        dependencies=["first"],
    )

    result = validate_plan(objective, analysis, [first, second])

    assert not result.valid
    assert any("dependency cycle" in item for item in result.errors)


def test_validator_rejects_incompatible_dependency_contracts():
    objective = "Read records and calculate totals."
    analysis = ObjectiveAnalysis(objective=objective)
    producer = _operation(
        "read",
        "Read records",
        requirements=["read records"],
        output_contract={
            "description": "Record value.",
            "schema": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    )
    consumer = _operation(
        "calculate",
        "calculate totals",
        requirements=["calculate totals"],
        operation_type=OperationType.DETERMINISTIC_COMPUTATION,
        dependencies=["read"],
        deterministic=True,
        input_contract={
            "description": "Numeric count input.",
            "schema": {
                "type": "object",
                "properties": {"count": {"type": "number"}},
                "required": ["count"],
                "additionalProperties": False,
            },
            "input_bindings": [
                _output_binding("count", "read", "value")
            ],
        },
    )

    result = validate_plan(objective, analysis, [producer, consumer])

    assert not result.valid
    assert any("incompatible type 'string'; expected 'number'" in item
               for item in result.errors)


def test_declared_external_file_input_does_not_require_existing_workspace_file():
    objective = "Read workspace/not-yet-created.ics."
    task_input = TaskInput.from_dict(_task_input(
        "calendar_file",
        "workspace/not-yet-created.ics",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".ics"]},
    ))
    operation = _operation(
        "read",
        objective,
        requirements=["read workspace/not-yet-created.ics"],
        input_contract=_object_contract(
            "Path supplied by the task environment.",
            {"filename": {"type": "string", "format": "path"}},
            ["filename"],
            [_task_binding("filename", "calendar_file")],
        ),
    )

    result = validate_plan(
        objective,
        ObjectiveAnalysis(objective=objective),
        [operation],
        task_inputs=[task_input],
    )

    assert result.valid
    assert task_input.origin == TaskInputOrigin.EXTERNAL
    assert task_input.resource_path is None


def test_workspace_resource_input_requires_an_explicit_resolved_path():
    objective = "Read workspace/calendar.ics."
    analysis = ObjectiveAnalysis(
        objective=objective,
        inputs=["calendar.ics"],
        resolved_inputs={"calendar.ics": "calendar.ics"},
    )
    task_input = TaskInput.from_dict(_task_input(
        "calendar_file",
        "workspace/calendar.ics",
        data_type=TaskInputDataType.FILE_PATH,
        origin=TaskInputOrigin.WORKSPACE_RESOURCE,
        resource_path="calendar.ics",
    ))
    operation = _operation(
        "read",
        objective,
        requirements=["read workspace/calendar.ics"],
        input_contract=_object_contract(
            "Resolved calendar path.",
            {"filename": {"type": "string", "format": "path"}},
            ["filename"],
            [_task_binding("filename", "calendar_file")],
        ),
    )

    result = validate_plan(
        objective,
        analysis,
        [operation],
        task_inputs=[task_input],
    )

    assert result.valid
    task_input.resource_path = "missing.ics"
    result = validate_plan(
        objective,
        analysis,
        [operation],
        task_inputs=[task_input],
    )
    assert any("must reference a path present in ObjectiveAnalysis" in item
               for item in result.errors)


def test_validator_rejects_undeclared_and_unbound_required_task_inputs():
    objective = "Read workspace/calendar.ics."
    unbound = _operation(
        "read",
        objective,
        requirements=["read workspace/calendar.ics"],
        input_contract=_object_contract(
            "Calendar path.",
            {"filename": {"type": "string"}},
            ["filename"],
            [],
        ),
    )
    result = validate_plan(
        objective,
        ObjectiveAnalysis(objective=objective),
        [unbound],
    )
    assert any("required input field 'filename' has no explicit source binding"
               in item for item in result.errors)

    undeclared = _operation(
        "read",
        objective,
        requirements=["read workspace/calendar.ics"],
        input_contract=_object_contract(
            "Calendar path.",
            {"filename": {"type": "string"}},
            ["filename"],
            [_task_binding("filename", "calendar_file")],
        ),
    )
    result = validate_plan(
        objective,
        ObjectiveAnalysis(objective=objective),
        [undeclared],
    )
    assert any("binds to undeclared task input 'calendar_file'" in item
               for item in result.errors)


def test_validator_rejects_missing_output_properties_and_dependency_edges():
    objective = "Parse events and normalize the extracted records."
    producer = _operation(
        "parse",
        objective,
        requirements=["parse events"],
        output_contract=_object_contract(
            "Parsed records.",
            {"records": {"type": "array"}},
            ["records"],
        ),
    )
    consumer = _operation(
        "normalize",
        objective,
        requirements=["normalize the extracted records"],
        dependencies=["parse"],
        input_contract=_object_contract(
            "Records to normalize.",
            {"items": {"type": "array"}},
            ["items"],
            [_output_binding("items", "parse", "unknown_records")],
        ),
    )
    result = validate_plan(
        objective, ObjectiveAnalysis(objective=objective), [producer, consumer]
    )
    assert any("property is not declared; available outputs: records" in item
               for item in result.errors)

    consumer.input_contract.input_bindings = [
        OperationInputBinding(
            input_property="items",
            source_type=InputBindingSource.OPERATION_OUTPUT,
            source_id="parse",
            source_property="records",
        )
    ]
    consumer.dependencies = []
    result = validate_plan(
        objective, ObjectiveAnalysis(objective=objective), [producer, consumer]
    )
    assert any("which is not a declared dependency" in item
               for item in result.errors)


def test_validator_accepts_parallel_producers_with_multi_source_consumer():
    objective = "Parse records and summarize records, then compare both results."
    parse = _operation(
        "parse",
        objective,
        requirements=["parse records"],
        output_contract=_object_contract(
            "Parsed records.",
            {"records": {"type": "array"}},
            ["records"],
        ),
    )
    summarize = _operation(
        "summarize",
        objective,
        requirements=["summarize records"],
        output_contract=_object_contract(
            "Record summary.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    )
    compare = _operation(
        "compare",
        objective,
        requirements=["compare both results"],
        dependencies=["parse", "summarize"],
        input_contract=_object_contract(
            "Both independent results.",
            {
                "records": {"type": "array"},
                "summary": {"type": "string"},
            },
            ["records", "summary"],
            [
                _output_binding("records", "parse", "records"),
                _output_binding("summary", "summarize", "summary"),
            ],
        ),
    )

    result = validate_plan(
        objective,
        ObjectiveAnalysis(objective=objective),
        [parse, summarize, compare],
    )

    assert result.valid
    assert [item.subtask_id for item in result.ordered_subtasks] == [
        "parse", "summarize", "compare"
    ]


@pytest.mark.asyncio
async def test_invalid_evidence_and_unbound_input_are_corrected_on_retry():
    objective = "Read workspace/calendar.ics."
    task_input = _task_input(
        "calendar_file",
        "workspace/calendar.ics",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".ics"]},
    )
    invalid = _raw_operation(
        "read",
        "calendar file",
        requirement="read workspace/calendar.ics",
        input_contract=_object_contract(
            "Calendar path.",
            {"filename": {"type": "string"}},
            ["filename"],
            [],
        ),
    )
    valid = _raw_operation(
        "read",
        "workspace/calendar.ics",
        requirement="read workspace/calendar.ics",
        input_contract=_object_contract(
            "Calendar path.",
            {"filename": {"type": "string"}},
            ["filename"],
            [_task_binding("filename", "calendar_file")],
        ),
    )
    client = _FakeClient([
        _response([invalid], [task_input]),
        _response([valid], [task_input]),
    ])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        ObjectiveAnalysis(objective=objective),
        client=client,
        model="mocked-planner",
    )

    assert validation.valid
    assert len(client.calls) == 2
    assert decomposition.provenance["attempt_count"] == 2
    assert decomposition.provenance["attempt_history"][0][
        "validation_outcome"
    ] == "failed"
    feedback = client.calls[1]["messages"][-1]["content"]
    assert "calendar file" in feedback
    assert "filename" in feedback
    assert "calendar_file" in feedback
    assert "Available dependency outputs: none" in feedback


@pytest.mark.asyncio
async def test_nonfunctional_constraint_is_repaired_into_execution_constraints():
    objective = "Read an input file. Preserve the original input file."
    analysis = ObjectiveAnalysis(
        objective=objective,
        constraints=["Preserve the original input file"],
    )
    misplaced = _raw_operation(
        "read",
        objective,
        requirement="Preserve the original input file",
    )
    corrected = _raw_operation(
        "read",
        objective,
        requirement="read file",
        execution_constraints=["Preserve the original input file"],
    )
    client = _FakeClient([
        _response([misplaced]),
        _response([corrected]),
    ])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    assert validation.valid
    assert len(client.calls) == 2
    assert "must be recorded in execution_constraints" in (
        client.calls[1]["messages"][-1]["content"]
    )
    assert "Remove these non-functional constraints from operation requirements" in (
        client.calls[1]["messages"][-1]["content"]
    )
    assert decomposition.subtasks[0].requirements == ["read file"]
    assert decomposition.subtasks[0].execution_constraints == [
        "Preserve the original input file"
    ]
    _mappings, capability_analysis = map_capabilities(
        objective, decomposition.subtasks
    )
    assert capability_analysis.requirements == ["read file"]


@pytest.mark.asyncio
async def test_retry_exhaustion_persists_each_attempt_diagnostic_and_hash():
    objective = "Read workspace/calendar.ics."
    invalid = _raw_operation(
        "read",
        "calendar file",
        requirement="read workspace/calendar.ics",
        input_contract=_object_contract(
            "Calendar path.",
            {"filename": {"type": "string"}},
            ["filename"],
            [],
        ),
    )
    response = _response([invalid], [
        _task_input(
            "calendar_file",
            "workspace/calendar.ics",
            data_type=TaskInputDataType.FILE_PATH,
        )
    ])
    client = _FakeClient([response])

    with pytest.raises(SemanticDecompositionError) as caught:
        await decompose_tasks_semantically(
            objective,
            ObjectiveAnalysis(objective=objective),
            client=client,
            model="mocked-planner",
        )

    history = caught.value.provenance["attempt_history"]
    assert len(history) == MAX_DECOMPOSITION_ATTEMPTS
    assert all(item["validation_outcome"] == "failed" for item in history)
    assert all(item["response_sha256"] for item in history)
    assert all(item["diagnostics"] for item in history)


def test_deterministic_computation_is_not_classified_as_model_reasoning(
    monkeypatch,
):
    monkeypatch.setattr(
        "agent_harness.capabilities.matcher.list_inventions", lambda: []
    )
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()
    local_tools.register_local_tools()
    try:
        operation = _operation(
            "calculate",
            "calculate overlap durations",
            requirements=["calculate overlap durations"],
            operation_type=OperationType.DETERMINISTIC_COMPUTATION,
            deterministic=True,
        )
        mappings, capability_analysis = map_capabilities(
            "Calculate overlap durations.", [operation]
        )

        assert mappings[0].execution_mode == "tool"
        assert mappings[0].proposed_execution_mode == "deterministic_computation"
        assert not mappings[0].verified_executable_coverage
        assert mappings[0].status == "missing"
        assert capability_analysis.gaps
    finally:
        TOOL_REGISTRY.clear()
        CAPABILITY_REGISTRY.clear()


@pytest.mark.asyncio
async def test_icalendar_planning_builds_valid_dag_and_preserves_source(
    planning_workspace,
):
    source = planning_workspace / "events.ics"
    source_text = (
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\n"
        "UID:sample\nDTSTART:20260101T100000Z\n"
        "DTEND:20260101T110000Z\nEND:VEVENT\nEND:VCALENDAR\n"
    )
    source.write_text(source_text, encoding="utf-8")
    objective = (
        "Read workspace/events.ics, parse calendar components, extract event "
        "properties, normalize time zones and timestamps, handle all-day and "
        "malformed events, compare event intervals, calculate overlap durations, "
        "and serialize normalized events plus conflicting pairs. Ensure the "
        "original ICS file is preserved."
    )
    obj = {"type": "object"}
    array = {"type": "array", "items": obj}
    operations = [
        {
            **_raw_operation(
                "read",
                "Read workspace/events.ics",
                requirement="read file",
            ),
            "input_contract": _object_contract(
                "Workspace input path.",
                {"filename": {"type": "string"}},
                ["filename"],
                [_task_binding("filename", "calendar_file")],
            ),
            "output_contract": _object_contract(
                "ICS source text.",
                {"ics_text": {"type": "string"}},
                ["ics_text"],
            ),
            "validation_requirements": [
                "Read the ICS source without modifying it."
            ],
            "source_evidence": [
                "Read workspace/events.ics",
                "Ensure the original ICS file is preserved",
            ],
        },
        {
            **_raw_operation(
                "parse",
                "parse calendar components",
                requirement="parse calendar components",
                operation_type="structured_parsing",
                dependencies=["read"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "ICS text.",
                {"ics_text": {"type": "string"}},
                ["ics_text"],
                [_output_binding("ics_text", "read", "ics_text")],
            ),
            "output_contract": _object_contract(
                "Calendar components.",
                {"calendar_components": array},
                ["calendar_components"],
            ),
        },
        {
            **_raw_operation(
                "extract",
                "extract event properties",
                requirement="extract event properties",
                operation_type="structured_parsing",
                dependencies=["parse"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Parsed components.",
                {"calendar_components": array},
                ["calendar_components"],
                [_output_binding(
                    "calendar_components", "parse", "calendar_components"
                )],
            ),
            "output_contract": _object_contract(
                "Extracted event properties.",
                {"event_properties": array},
                ["event_properties"],
            ),
        },
        {
            **_raw_operation(
                "normalize",
                "normalize time zones and timestamps",
                requirement="normalize time zones and timestamps",
                operation_type="data_transformation",
                dependencies=["extract"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Extracted event properties.",
                {"event_properties": array},
                ["event_properties"],
                [_output_binding(
                    "event_properties", "extract", "event_properties"
                )],
            ),
            "output_contract": _object_contract(
                "Normalized events.",
                {"normalized_events": array},
                ["normalized_events"],
            ),
        },
        {
            **_raw_operation(
                "handle",
                "handle all-day and malformed events",
                requirement="handle all-day and malformed events",
                operation_type="validation",
                dependencies=["extract"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Extracted event properties.",
                {"event_properties": array},
                ["event_properties"],
                [_output_binding(
                    "event_properties", "extract", "event_properties"
                )],
            ),
            "output_contract": _object_contract(
                "Validated events.",
                {"handled_events": array},
                ["handled_events"],
            ),
        },
        {
            **_raw_operation(
                "compare",
                "compare event intervals",
                requirement="compare event intervals",
                operation_type="deterministic_computation",
                dependencies=["normalize", "handle"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Normalized and validated events.",
                {
                    "normalized_events": array,
                    "handled_events": array,
                },
                ["normalized_events", "handled_events"],
                [
                    _output_binding(
                        "normalized_events", "normalize", "normalized_events"
                    ),
                    _output_binding("handled_events", "handle", "handled_events"),
                ],
            ),
            "output_contract": _object_contract(
                "Conflicting event pairs.",
                {"conflicting_pairs": array},
                ["conflicting_pairs"],
            ),
        },
        {
            **_raw_operation(
                "calculate",
                "calculate overlap durations",
                requirement="calculate overlap durations",
                operation_type="deterministic_computation",
                dependencies=["compare"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Conflicting event pairs.",
                {"conflicting_pairs": array},
                ["conflicting_pairs"],
                [_output_binding(
                    "conflicting_pairs", "compare", "conflicting_pairs"
                )],
            ),
            "output_contract": _object_contract(
                "Overlap durations.",
                {"overlap_durations": array},
                ["overlap_durations"],
            ),
        },
        {
            **_raw_operation(
                "serialize",
                "serialize normalized events plus conflicting pairs",
                requirement="serialize normalized events plus conflicting pairs",
                operation_type="data_transformation",
                dependencies=["normalize", "compare", "calculate"],
                deterministic=True,
            ),
            "input_contract": _object_contract(
                "Normalized events and conflict results.",
                {
                    "normalized_events": array,
                    "conflicting_pairs": array,
                    "overlap_durations": array,
                },
                [
                    "normalized_events",
                    "conflicting_pairs",
                    "overlap_durations",
                ],
                [
                    _output_binding(
                        "normalized_events", "normalize", "normalized_events"
                    ),
                    _output_binding(
                        "conflicting_pairs", "compare", "conflicting_pairs"
                    ),
                    _output_binding(
                        "overlap_durations", "calculate", "overlap_durations"
                    ),
                ],
            ),
            "output_contract": _object_contract(
                "Serialized calendar result.",
                {
                    "normalized_events": array,
                    "conflicting_pairs": array,
                },
                ["normalized_events", "conflicting_pairs"],
            ),
        },
    ]
    task_inputs = [
        _task_input(
            "calendar_file",
            "workspace/events.ics",
            data_type=TaskInputDataType.FILE_PATH,
            constraints={"allowed_extensions": [".ics"]},
        )
    ]
    client = _FakeClient([_response(operations, task_inputs)])

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        create_task(objective),
        client=client,
        model="mocked-planner",
    )
    insert_autonomous_plan(plan)

    assert plan.decision == "invent"
    assert plan.validation_status.value == "passed"
    assert [item.subtask_id for item in plan.subtasks] == [
        "read", "parse", "extract", "normalize", "handle", "compare",
        "calculate", "serialize",
    ]
    assert plan.analysis.task_inputs[0].input_id == "calendar_file"
    assert plan.subtasks[0].input_contract.input_bindings[0].source_id == (
        "calendar_file"
    )
    assert all(
        item.operation_type != OperationType.MODEL_REASONING
        for item in plan.subtasks
        if item.requires_deterministic_execution
    )
    assert len(plan.invention_plans) >= 5
    assert capability_analysis.gaps
    assert source.read_text(encoding="utf-8") == source_text
    persisted = fetch_invention_batch(plan.invention_batch_id)
    assert persisted is not None
    assert persisted["status"] == "planned"
    assert all(item["status"] == "planned" for item in persisted["proposals"])
    assert plan.to_dict()["decomposition_provenance"]["provider"] == "groq"
    stored = fetch_latest_autonomous_plan(plan.task_id)["plan"]
    assert stored["planning_schema_version"] == 2
    assert stored["analysis"]["task_inputs"][0]["input_id"] == "calendar_file"
    assert stored["subtasks"][1]["input_contract"]["input_bindings"][0] == (
        _output_binding("ics_text", "read", "ics_text")
    )


@pytest.mark.asyncio
async def test_exact_icalendar_prompt_repairs_and_reaches_reviewable_plan(
    planning_workspace,
):
    objective = (
        "Create a workflow that reads an iCalendar (.ics) file, extracts its "
        "calendar events into normalized JSON records, and identifies every "
        "pair of events that overlap in time. The output should contain the "
        "normalized events and a list of conflicting event pairs, including "
        "their overlap durations. Handle events with different time zones, "
        "all-day events, and events with missing or malformed fields. Preserve "
        "the original input file. Use existing capabilities wherever possible. "
        "If capabilities are missing, identify and invent what is necessary."
    )
    task_input = _task_input(
        "calendar_file",
        "an iCalendar (.ics) file",
        data_type=TaskInputDataType.FILE_PATH,
        constraints={"allowed_extensions": [".ics"]},
    )
    invalid = _raw_operation(
        "identify_overlaps",
        "Identify event conflicts.",
        requirement="detect overlapping events",
        input_contract=_object_contract(
            "The calendar file.",
            {"ics_content": {"type": "string"}},
            ["ics_content"],
            [_task_binding("file_path", "calendar_file")],
        ),
    )
    events = {"type": "array", "items": {"type": "object"}}
    valid_operations = [
        {
            **_raw_operation(
                "read_calendar",
                "Read the iCalendar (.ics) file.",
                requirement="read file",
                input_contract=_object_contract(
                    "Calendar path.",
                    {"file_path": {"type": "string", "format": "path"}},
                    ["file_path"],
                    [_task_binding("file_path", "calendar_file")],
                ),
                output_contract=_object_contract(
                    "Original calendar content.",
                    {"content": {"type": "string"}},
                    ["content"],
                ),
                execution_constraints=["Preserve the original input file"],
            ),
            "source_evidence": [
                "reads an iCalendar (.ics) file",
                "Preserve the original input file",
            ],
        },
        {
            **_raw_operation(
                "extract_normalize_events",
                "Extract calendar events into normalized JSON records.",
                requirement=(
                    "extracts its calendar events into normalized JSON records"
                ),
                operation_type="structured_parsing",
                dependencies=["read_calendar"],
                deterministic=True,
                input_contract=_object_contract(
                    "iCalendar content.",
                    {"ics_content": {"type": "string"}},
                    ["ics_content"],
                    [_output_binding("ics_content", "read_calendar", "content")],
                ),
                output_contract=_object_contract(
                    "Normalized calendar events.",
                    {"events": events},
                    ["events"],
                ),
            ),
            "source_evidence": [
                "extracts its calendar events into normalized JSON records",
                (
                    "Handle events with different time zones, all-day events, "
                    "and events with missing or malformed fields"
                ),
            ],
            "validation_requirements": [
                "Validate time zones, all-day events, and malformed fields."
            ],
        },
        {
            **_raw_operation(
                "identify_overlaps",
                "Identify every pair of events that overlap in time.",
                requirement="identify every pair of events that overlap in time",
                operation_type="deterministic_computation",
                dependencies=["extract_normalize_events"],
                deterministic=True,
                input_contract=_object_contract(
                    "Normalized events.",
                    {"events": events},
                    ["events"],
                    [_output_binding(
                        "events", "extract_normalize_events", "events"
                    )],
                ),
                output_contract=_object_contract(
                    "Conflicting event pairs.",
                    {"pairs": events},
                    ["pairs"],
                ),
            ),
            "source_evidence": [
                "identifies every pair of events that overlap in time"
            ],
        },
        {
            **_raw_operation(
                "calculate_overlap_durations",
                "Calculate overlap durations for conflicting event pairs.",
                requirement="including their overlap durations",
                operation_type="deterministic_computation",
                dependencies=["extract_normalize_events", "identify_overlaps"],
                deterministic=True,
                input_contract=_object_contract(
                    "Normalized events and overlapping pairs.",
                    {"events": events, "pairs": events},
                    ["events", "pairs"],
                    [
                        _output_binding(
                            "events", "extract_normalize_events", "events"
                        ),
                        _output_binding("pairs", "identify_overlaps", "pairs"),
                    ],
                ),
                output_contract=_object_contract(
                    "Overlapping event pairs with durations.",
                    {"pairs_with_durations": events},
                    ["pairs_with_durations"],
                ),
            ),
            "source_evidence": [
                "including their overlap durations",
                "identifies every pair of events that overlap in time",
            ],
        },
        {
            **_raw_operation(
                "return_results",
                (
                    "Return the normalized events and a list of conflicting "
                    "event pairs, including their overlap durations."
                ),
                requirement="assemble final output",
                operation_type="data_transformation",
                dependencies=[
                    "extract_normalize_events",
                    "calculate_overlap_durations",
                ],
                deterministic=True,
                input_contract=_object_contract(
                    "Normalized events and conflict results.",
                    {"events": events, "pairs": events},
                    ["events", "pairs"],
                    [
                        _output_binding(
                            "events", "extract_normalize_events", "events"
                        ),
                        _output_binding(
                            "pairs",
                            "calculate_overlap_durations",
                            "pairs_with_durations",
                        ),
                    ],
                ),
                output_contract=_object_contract(
                    "Requested normalized events and conflicting pairs.",
                    {"normalized_events": events, "conflicting_pairs": events},
                    ["normalized_events", "conflicting_pairs"],
                ),
            ),
            "source_evidence": [
                (
                    "The output should contain the normalized events and a list "
                    "of conflicting event pairs, including their overlap durations"
                )
            ],
        },
    ]
    client = _FakeClient(
        [_response([invalid], [task_input]) for _ in range(5)]
        + [_response(valid_operations, [task_input])]
    )

    plan, _capability_analysis = await build_autonomous_plan_semantic(
        objective,
        create_task(objective),
        client=client,
        model="mocked-planner",
    )
    insert_autonomous_plan(plan)

    assert len(client.calls) == MAX_DECOMPOSITION_ATTEMPTS
    repair = client.calls[1]["messages"][-1]["content"]
    assert "identify_overlaps.input_property='file_path'" in repair
    assert "requirement 'detect overlapping events' is not grounded" in repair
    assert "Requested outcome action 'reads' is not represented" in repair
    assert "Objective output is not covered by operation evidence:" in repair
    assert plan.status == "planned"
    assert plan.decision == "invent"
    assert plan.validation_status.value == "passed"
    assert [operation.subtask_id for operation in plan.subtasks] == [
        "read_calendar",
        "extract_normalize_events",
        "identify_overlaps",
        "calculate_overlap_durations",
        "return_results",
    ]
    assert plan.subtasks[0].execution_constraints == [
        "Preserve the original input file"
    ]
    assert plan.subtasks[1].dependencies == ["read_calendar"]
    assert plan.subtasks[2].input_contract.input_bindings[0].source_id == (
        "extract_normalize_events"
    )
    assert plan.subtasks[-1].requirements == [
        (
            "The output should contain the normalized events and a list of "
            "conflicting event pairs, including their overlap durations"
        )
    ]
    assert plan.decomposition_provenance["validation_outcome"] == "passed"
    assert plan.decomposition_provenance["deterministic_repairs"] == [
        {
            "operation_id": "return_results",
            "previous_requirement": "assemble final output",
            "grounded_requirement": (
                "The output should contain the normalized events and a list of "
                "conflicting event pairs, including their overlap durations"
            ),
        }
    ]
    batch = fetch_invention_batch(plan.invention_batch_id)
    assert batch is not None
    assert batch["status"] == "planned"
    assert all(proposal["status"] == "planned" for proposal in batch["proposals"])


@pytest.mark.asyncio
async def test_vcard_normalization_and_deduplication_are_planned_not_activated(
    planning_workspace,
):
    source = planning_workspace / "contacts.vcf"
    source_text = "BEGIN:VCARD\nVERSION:3.0\nFN:Example\nEND:VCARD\n"
    source.write_text(source_text, encoding="utf-8")
    objective = (
        "Read workspace/contacts.vcf, normalize contact fields, deduplicate "
        "matching contacts, and serialize canonical contacts to "
        "workspace/normalized_contacts.json while preserving the original vCard."
    )
    operations = [
        _raw_operation(
            "read",
            "Read workspace/contacts.vcf",
            requirement="read file",
        ),
        _raw_operation(
            "normalize",
            "normalize contact fields",
            requirement="normalize contact fields",
            operation_type="data_transformation",
            dependencies=["read"],
            deterministic=True,
        ),
        _raw_operation(
            "deduplicate",
            "deduplicate matching contacts",
            requirement="deduplicate matching contacts",
            operation_type="data_transformation",
            dependencies=["normalize"],
            deterministic=True,
        ),
        _raw_operation(
            "serialize",
            "serialize canonical contacts to workspace/normalized_contacts.json",
            requirement="serialize canonical contacts",
            operation_type="data_transformation",
            dependencies=["deduplicate"],
            deterministic=True,
        ),
    ]
    client = _FakeClient([_response(operations)])

    plan, _ = await build_autonomous_plan_semantic(
        objective,
        create_task(objective),
        client=client,
        model="mocked-planner",
    )
    insert_autonomous_plan(plan)

    assert plan.decision == "invent"
    assert [item.operation_type for item in plan.subtasks] == [
        OperationType.TOOL_EXECUTION,
        OperationType.DATA_TRANSFORMATION,
        OperationType.DATA_TRANSFORMATION,
        OperationType.DATA_TRANSFORMATION,
    ]
    assert source.read_text(encoding="utf-8") == source_text
    batch = fetch_invention_batch(plan.invention_batch_id)
    assert batch is not None
    assert batch["status"] == "planned"


def test_synchronous_planner_falls_back_only_for_one_simple_file_action(
    planning_workspace,
):
    simple, _ = build_autonomous_plan("Read a file", "simple-task")
    complex_plan, _ = build_autonomous_plan(
        "Read a file and write a report", "complex-task"
    )

    assert simple.decomposition_method == "regex_conservative"
    assert simple.decomposition_status.value == "fallback"
    assert simple.validation_status.value == "passed"
    assert simple.decision == "execute"
    assert complex_plan.decision == "blocked"
    assert complex_plan.gap_assessment.category.value == "invalid_plan"
    assert complex_plan.mappings == []
    assert complex_plan.invention_plans == []


@pytest.mark.asyncio
async def test_failed_semantic_validation_cannot_reach_mapping_or_invention(
    planning_workspace, monkeypatch,
):
    from agent_harness.planning import engine as planning_engine
    from agent_harness.tasks.manager import create_task

    objective = "Calculate overlap durations."
    task_id = create_task(objective)
    response = _response([])
    monkeypatch.setattr(
        planning_engine,
        "map_capabilities",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Invalid plans must not reach capability mapping.")
        ),
    )
    monkeypatch.setattr(
        planning_engine,
        "plan_inventions",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Invalid plans must not reach invention planning.")
        ),
    )

    plan, capability_analysis = await build_autonomous_plan_semantic(
        objective,
        task_id,
        client=_FakeClient([response]),
        model="mocked-planner",
    )

    assert plan.decision == "blocked"
    assert plan.validation_status.value == "failed"
    assert plan.gap_assessment.category.value == "invalid_plan"
    assert plan.planning_errors
    assert capability_analysis.requirements == []
    assert plan.mappings == []
    assert plan.invention_plans == []
    insert_autonomous_plan(plan)
    persisted = fetch_latest_autonomous_plan(plan.task_id)["plan"]
    attempts = persisted["decomposition_provenance"]["attempt_history"]
    assert len(attempts) == MAX_DECOMPOSITION_ATTEMPTS
    assert all(item["response_sha256"] for item in attempts)
    assert all(item["diagnostics"] for item in attempts)


@pytest.mark.parametrize(
    ("objective", "expected_ids"),
    [
        ("Normalize JSON records", ["normalize"]),
        (
            "Convert events into normalized JSON records",
            ["convert"],
        ),
        ("Read the normalized CSV file", ["read"]),
        ("Normalize the extracted records", ["normalize"]),
        ("Extract events and normalize them", ["extract", "normalize"]),
    ],
)
@pytest.mark.asyncio
async def test_semantic_phrase_regressions_preserve_verb_semantics(
    objective, expected_ids,
):
    analysis = ObjectiveAnalysis(objective=objective)
    operations = []
    for index, operation_id in enumerate(expected_ids):
        operations.append(_raw_operation(
            operation_id,
            objective,
            requirement=operation_id,
            operation_type="data_transformation",
            dependencies=expected_ids[:index],
            deterministic=True,
        ))
    client = _FakeClient([_response(operations)])

    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=client,
        model="test-model",
    )

    assert validation.valid
    assert [item.subtask_id for item in decomposition.subtasks] == expected_ids
