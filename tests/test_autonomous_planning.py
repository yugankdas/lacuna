import asyncio
import csv
import io
import json
import shutil
from types import SimpleNamespace
from decimal import Decimal
from pathlib import Path

import pytest

from agent_harness.capabilities.registry import CAPABILITY_REGISTRY
from agent_harness import main as cli_main
from agent_harness.planning import engine as planning_engine
from agent_harness.planning.engine import (
    build_autonomous_plan,
    build_autonomous_plan_semantic,
)
from agent_harness.planning.input_resolver import resolve_workspace_inputs
from agent_harness.planning.models import (
    CapabilityMapping,
    GapAssessment,
    GapCategory,
    ObjectiveAnalysis,
    OperationType,
    Subtask,
)
from agent_harness.planning.invention_planner import (
    plan_invention,
    plan_inventions,
)
from agent_harness.planning.objective_analyzer import analyze_objective
from agent_harness.planning.task_decomposer import (
    _regex_decompose_tasks,
    decompose_tasks_semantically,
    topological_order,
)
from agent_harness.runtime import agent
from agent_harness.invention import pipeline
from agent_harness.experimentation.sandbox import (
    SandboxStatus,
    available_container_runtime,
)
from agent_harness.approval.manager import approve
from agent_harness.invention.activation import activate_invention
from agent_harness.storage import database
from agent_harness.storage.repositories import (
    fetch_execution_traces,
    fetch_invention_batch,
    fetch_invention,
    fetch_latest_approval,
    fetch_latest_autonomous_plan,
    fetch_validation_report,
    fetch_task_status,
    insert_autonomous_plan,
    insert_plan,
    list_autonomous_plans,
    update_autonomous_plan,
)
from agent_harness.tools import local_tools
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import TOOL_REGISTRY, register_tool


class _SemanticTestClient:
    def __init__(self, response):
        self.response = response
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **_request):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=self.response)
            )]
        )


_EMPTY_INPUT_CONTRACT = {
    "description": "Closed operation input.",
    "schema": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "input_bindings": [],
}
_GENERIC_OUTPUT_CONTRACT = {
    "description": "Operation output.",
    "schema": {
        "type": "object",
        "properties": {},
        "additionalProperties": True,
    },
}
_DETERMINISTIC_ACTIONS = {
    "aggregate", "calculate", "compare", "filter", "rank", "select", "sort",
}


def _semantic_response(objective, analysis):
    operations = []
    for subtask in _regex_decompose_tasks(objective, analysis):
        reasoning = subtask.reasoning_operations
        deterministic = bool(set(reasoning) & _DETERMINISTIC_ACTIONS)
        if reasoning and deterministic:
            operation_type = OperationType.DETERMINISTIC_COMPUTATION
            requirements = [subtask.description]
        elif reasoning:
            operation_type = OperationType.MODEL_REASONING
            requirements = reasoning
        elif subtask.requirements:
            action = subtask.requirements[0].split()[0]
            operation_type = (
                OperationType.DATA_TRANSFORMATION
                if action in {"convert", "normalize", "deduplicate", "merge"}
                else OperationType.TOOL_EXECUTION
            )
            deterministic = operation_type == OperationType.DATA_TRANSFORMATION
            requirements = subtask.requirements
        else:
            operation_type = OperationType.MODEL_REASONING
            requirements = ["interpret objective"]

        input_contract = {
            **_EMPTY_INPUT_CONTRACT,
        }
        operations.append({
            "id": subtask.subtask_id,
            "description": subtask.description,
            "expected_outcome": subtask.expected_outcome,
            "operation_type": operation_type.value,
            "requirements": requirements,
            "input_contract": input_contract,
            "output_contract": _GENERIC_OUTPUT_CONTRACT,
            "requires_deterministic_execution": deterministic,
            "validation_requirements": ["Check the operation's expected outcome."],
            "source_evidence": [objective],
            "dependencies": list(subtask.dependencies),
        })
    task_inputs = []
    input_operations = []
    existing_read_operations = [
        operation for operation in operations
        if "read file" in operation["requirements"]
    ]
    for index, input_reference in enumerate(analysis.inputs):
        input_id = f"task_input_{index + 1}"
        task_inputs.append({
            "input_id": input_id,
            "description": f"External workflow input {input_reference}.",
            "data_type": "file_path",
            "required": True,
            "constraints": {},
            "source_evidence": [input_reference],
            "origin": "external",
            "resource_path": None,
        })
        input_contract = {
                "description": "Path supplied by the task environment.",
                "schema": {
                    "type": "object",
                    "properties": {"filename": {"type": "string"}},
                    "required": ["filename"],
                    "additionalProperties": False,
                },
                "input_bindings": [{
                    "input_property": "filename",
                    "source_type": "task_input",
                    "source_id": input_id,
                    "source_property": None,
                }],
            }
        output_contract = {
                "description": "Input content.",
                "schema": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                    "additionalProperties": False,
                },
            }
        if index < len(existing_read_operations):
            existing_read_operations[index]["input_contract"] = input_contract
            existing_read_operations[index]["output_contract"] = output_contract
            continue
        input_operations.append({
            "id": f"read_input_{index + 1}",
            "description": f"Read input {input_reference}.",
            "expected_outcome": f"Content from {input_reference} is available.",
            "operation_type": OperationType.TOOL_EXECUTION.value,
            "requirements": ["read file"],
            "input_contract": input_contract,
            "output_contract": output_contract,
            "requires_deterministic_execution": False,
            "validation_requirements": ["Validate that the input can be read."],
            "source_evidence": [input_reference],
            "dependencies": [],
        })
    if input_operations and operations and operations[0] not in existing_read_operations:
        operations[0]["dependencies"] = [
            item["id"] for item in input_operations
        ]
    for operation in operations:
        if "profile csv" not in operation["requirements"] or not task_inputs:
            continue
        operation["input_contract"] = {
                "description": "CSV path supplied by the task environment.",
                "schema": {
                    "type": "object",
                    "properties": {"filename": {"type": "string"}},
                    "required": ["filename"],
                    "additionalProperties": False,
                },
                "input_bindings": [{
                    "input_property": "filename",
                    "source_type": "task_input",
                    "source_id": "task_input_1",
                    "source_property": None,
                }],
            }
    return json.dumps({
        "schema_version": 2,
        "task_inputs": task_inputs,
        "operations": input_operations + operations,
    })


def _test_client_for(objective, analysis):
    return _SemanticTestClient(_semantic_response(objective, analysis))


async def _semantic_decompose(objective, analysis):
    decomposition, validation = await decompose_tasks_semantically(
        objective,
        analysis,
        client=_test_client_for(objective, analysis),
        model="mocked-planner",
    )
    assert validation.valid
    return decomposition.subtasks


@pytest.fixture
def planning_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "planning.sqlite3")
    database.initialize_database()
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()
    workspace = tmp_path / "input-resolution"
    workspace.mkdir(exist_ok=True)
    source = Path(__file__).parent.parent / "workspace" / "csv_profile_test_data.csv"
    shutil.copyfile(source, workspace / source.name)
    monkeypatch.setattr(planning_engine, "WORKSPACE", workspace)
    monkeypatch.setattr(local_tools, "WORKSPACE", workspace)
    local_tools.register_local_tools()

    async def mock_runtime_planner(objective, task_id, **kwargs):
        analysis = resolve_workspace_inputs(
            analyze_objective(objective), planning_engine.WORKSPACE
        )
        return await build_autonomous_plan_semantic(
            objective,
            task_id,
            client=_test_client_for(objective, analysis),
            model="mocked-planner",
            known_names=kwargs.get("known_names"),
            workspace=planning_engine.WORKSPACE,
        )

    monkeypatch.setattr(agent, "build_autonomous_plan_semantic", mock_runtime_planner)
    yield
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()


async def _autonomous_plan_async(objective, task_id, known_names=None):
    analysis = resolve_workspace_inputs(
        analyze_objective(objective),
        planning_engine.WORKSPACE,
    )
    return await build_autonomous_plan_semantic(
        objective,
        task_id,
        client=_test_client_for(objective, analysis),
        model="mocked-planner",
        known_names=known_names or set(),
        workspace=planning_engine.WORKSPACE,
    )


def _autonomous_plan(objective, task_id, known_names=None):
    return asyncio.run(_autonomous_plan_async(objective, task_id, known_names))


def test_inactive_inventions_do_not_count_as_known_capabilities(monkeypatch):
    monkeypatch.setattr(
        agent,
        "list_tools",
        lambda: [SimpleNamespace(name="registered_tool")],
    )
    monkeypatch.setattr(agent, "find_capabilities", lambda: [])
    monkeypatch.setattr(
        agent,
        "list_inventions",
        lambda: [
            {"name": "failed_candidate", "state": "validation_failed"},
            {"name": "pending_candidate", "state": "awaiting_approval"},
            {"name": "active_candidate", "state": "active"},
        ],
    )

    assert agent._known_capability_names() == {
        "registered_tool",
        "active_candidate",
    }


def _register_csv_profile(executor):
    return register_tool(Tool(
        name="csv_profile",
        description="Profile CSV files, columns, missing values, and duplicate rows.",
        parameters={
            "type": "object",
            "properties": {"csv_path": {"type": "string"}},
            "required": ["csv_path"],
            "additionalProperties": False,
        },
        source="invention",
        executor=executor,
        version=1,
        tags=["csv-profile-test"],
        supported_operations=["profile CSV", "identify missing values"],
        dependencies=[],
        permissions=[],
        runtime_dependencies=[],
    ))


def test_objective_analysis_extracts_goal_constraints_inputs_outputs_and_criteria():
    analysis = analyze_objective(
        "Convert the source image to grayscale without overwriting it. "
        "Input: source image file. Output: grayscale PNG. "
        "Ensure dimensions are preserved."
    )

    assert analysis.goals
    assert any("without overwriting" in item.lower() for item in analysis.constraints)
    assert analysis.inputs
    assert analysis.outputs
    assert any("dimensions are preserved" in item.lower() for item in analysis.success_criteria)
    assert not analysis.needs_clarification


def test_output_contents_are_not_misclassified_as_constraints_or_criteria():
    analysis = analyze_objective(
        "Create a workflow that reads an iCalendar (.ics) file, extracts its "
        "calendar events into normalized JSON records, and identifies every "
        "pair of events that overlap in time. The output should contain the "
        "normalized events and a list of conflicting event pairs, including "
        "their overlap durations. Handle events with different time zones, "
        "all-day events, and events with missing or malformed fields. Preserve "
        "the original input file."
    )

    assert analysis.outputs == [
        "normalized events and a list of conflicting event pairs, including "
        "their overlap durations"
    ]
    assert analysis.constraints == ["Preserve the original input file"]
    assert analysis.success_criteria == ["Preserve the original input file"]


def test_generic_file_word_is_not_resolved_as_a_workspace_path(
    planning_environment,
):
    analysis = resolve_workspace_inputs(
        analyze_objective("Read a file and preserve the original."),
        planning_engine.WORKSPACE,
    )

    assert analysis.inputs == []
    assert analysis.resolved_inputs == {}


@pytest.mark.asyncio
async def test_compound_pdf_csv_objective_extracts_each_operation_and_dependencies(
    planning_environment,
):
    objective = (
        "Create a small document-processing workflow that extracts tables from a PDF, "
        "converts them into CSV, compares the extracted data against an existing CSV "
        "dataset, and generates a discrepancy report. Use existing capabilities "
        "wherever possible, identify all genuinely missing capabilities together, "
        "and do not modify original files."
    )
    analysis = analyze_objective(objective)
    tasks = await _semantic_decompose(objective, analysis)

    requirements = [
        requirement for task in tasks for requirement in task.requirements
    ]
    assert "extract tables pdf" in requirements
    assert "convert csv" in requirements
    assert any(
        task.operation_type == OperationType.DETERMINISTIC_COMPUTATION
        and "compare" in task.description.lower()
        and task.requires_deterministic_execution
        for task in tasks
    )
    assert any(
        task.requirements == ["write file"]
        and "discrepancy report" in task.description
        for task in tasks
    )
    operation_positions = {
        task.subtask_id: index for index, task in enumerate(tasks)
    }
    assert all(
        operation_positions[dependency] < operation_positions[task.subtask_id]
        for task in tasks
        for dependency in task.dependencies
    )
    assert "do not modify original files" in " ".join(
        analysis.constraints
    ).lower()


def test_missing_workspace_input_requires_clarification_but_ambiguous_format_is_listed(
    planning_environment, tmp_path,
):
    missing_workspace = tmp_path / "missing-input"
    missing_workspace.mkdir()
    missing = resolve_workspace_inputs(
        analyze_objective("Analyze workspace/missing.csv and save a report."),
        missing_workspace,
    )
    assert missing.needs_clarification
    assert missing.inputs == ["missing.csv"]
    assert missing.resolved_inputs == {}
    assert any("couldn't find" in item
               for item in missing.clarification_questions)

    workspace = tmp_path / "ambiguous-input"
    workspace.mkdir()
    (workspace / "first.csv").write_text("value\n1\n", encoding="utf-8")
    (workspace / "second.csv").write_text("value\n2\n", encoding="utf-8")
    ambiguous = resolve_workspace_inputs(
        analyze_objective("Analyze a CSV dataset and save a report."),
        workspace,
    )
    assert not ambiguous.needs_clarification
    assert ambiguous.input_candidates["CSV dataset"] == ["first.csv", "second.csv"]


def test_workspace_input_resolution_rejects_traversal_and_symlink_escape(
    planning_environment, tmp_path,
):
    workspace = tmp_path / "input-root"
    workspace.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("value\n1\n", encoding="utf-8")
    (workspace / "escape.csv").symlink_to(outside)

    traversal = resolve_workspace_inputs(
        analyze_objective("Analyze ../outside.csv and save a report."),
        workspace,
    )
    symlink = resolve_workspace_inputs(
        analyze_objective("Analyze escape.csv and save a report."),
        workspace,
    )
    assert traversal.needs_clarification
    assert symlink.needs_clarification
    assert traversal.resolved_inputs == {}
    assert symlink.resolved_inputs == {}


def test_complex_sync_objective_is_blocked_without_claiming_missing_input(
    planning_environment, tmp_path,
):
    workspace = tmp_path / "empty-workspace"
    workspace.mkdir()
    (workspace / "first.csv").write_text("value\n1\n", encoding="utf-8")
    (workspace / "second.csv").write_text("value\n2\n", encoding="utf-8")
    objective = (
        "Create a small document-processing workflow that extracts tables from a PDF, "
        "converts them into CSV, compares the extracted data against an existing CSV "
        "dataset, and generates a discrepancy report. Use existing capabilities "
        "wherever possible, identify all genuinely missing capabilities together, "
        "and do not modify original files."
    )
    plan, _ = build_autonomous_plan(
        objective,
        "task-input-clarification",
        known_names={tool.name for tool in TOOL_REGISTRY.values()},
        workspace=workspace,
    )
    assert plan.decision == "blocked"
    assert plan.invention_batch_id is None
    assert plan.invention_plans == []
    assert plan.analysis.clarification_questions == []
    assert plan.subtasks == []
    assert plan.mappings == []
    assert plan.gap_assessment.category == GapCategory.INVALID_PLAN


def test_multiple_genuine_gaps_create_one_persisted_multi_proposal_batch(
    planning_environment,
):
    from agent_harness.tasks.manager import create_task

    objective = "Forecast quarterly revenue and translate the forecast into Spanish."
    task_id = create_task(objective)
    plan, capability_analysis = _autonomous_plan(objective, task_id)

    assert plan.decision == "invent"
    assert len(capability_analysis.gaps) == 2
    assert len(plan.invention_plans) == 2
    assert len({item.proposal_id for item in plan.invention_plans}) == 2
    insert_plan(agent._task_plan_from_autonomous(plan, task_id))
    insert_autonomous_plan(plan)
    batch = fetch_invention_batch(plan.invention_batch_id)
    assert batch is not None
    assert len(batch["proposals"]) == 2
    assert {item["requirement"] for item in batch["proposals"]} == {
        "forecast quarterly revenue",
        "translate forecast spanish",
    }


@pytest.mark.asyncio
async def test_cli_startup_uses_v82_and_authoritative_agent_persists_multi_proposal_batch(
    planning_environment, monkeypatch, tmp_path, capsys,
):
    from agent_harness.storage.repositories import list_invention_batches
    from agent_harness.storage import database as storage_database
    from agent_harness.runtime.understanding import RequestIntent

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    (workspace / "source.csv").write_text("revenue\n100\n", encoding="utf-8")
    monkeypatch.setattr(planning_engine, "WORKSPACE", workspace)
    monkeypatch.setattr(local_tools, "WORKSPACE", workspace)
    monkeypatch.setattr(cli_main, "DATABASE_FILE", database.DATABASE_FILE)
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli_main, "WORKSPACE", workspace)
    monkeypatch.setattr(cli_main, "validate_config", lambda: None)
    async def no_mcp(_stack):
        return None

    async def understand_as_execute(*_args, **_kwargs):
        return SimpleNamespace(intent=RequestIntent.EXECUTE)

    monkeypatch.setattr(cli_main, "connect_mcp", no_mcp)
    monkeypatch.setattr(cli_main, "inspect_registry", lambda: None)
    monkeypatch.setattr(cli_main, "load_active_inventions", lambda: [])
    monkeypatch.setattr(
        agent,
        "understand_request",
        understand_as_execute,
    )
    monkeypatch.setattr(agent, "client", SimpleNamespace())

    async def stop_before_generation(plan, **_kwargs):
        persisted = fetch_invention_batch(plan.invention_batch_id)
        assert persisted is not None
        assert len(persisted["proposals"]) == 2
        return persisted

    monkeypatch.setattr(agent, "process_invention_batch", stop_before_generation)
    submitted = iter([
        "   ",
        "Read workspace/source.csv, forecast quarterly revenue, and translate "
        "the forecast into Spanish.",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(submitted))

    await cli_main.async_main()

    captured = capsys.readouterr().out
    assert "[plan] " in captured
    assert "operations=" in captured
    assert "task_input_1" in captured
    assert "source_type': 'task_input'" in captured
    assert "question=''" not in captured
    assert f"database_path={database.DATABASE_FILE.resolve()}" in captured
    assert "schema_version=v8_2_autonomous_specification_design" in captured
    records = list_invention_batches()
    assert len(records) == 1
    assert len(records[0]["proposals"]) == 2
    assert storage_database.verify_v8_schema() == database.V8_MIGRATION_ID
    assert storage_database.verify_v82_schema() == database.V82_MIGRATION_ID


def test_ordinary_completion_does_not_require_invention_lifecycle_evidence(
    planning_environment,
):
    ordinary = _autonomous_plan(
        "Read a file and write a report",
        "task-no-invention-evidence",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )[0]
    assert not ordinary.invention_plans
    claims = agent._successful_lifecycle_claims(
        "The report was successfully saved.", ordinary.objective
    )
    assert agent._claims_requiring_invention_evidence(
        claims, "The report was successfully saved.", ordinary
    ) == set()

    explicit = agent._successful_lifecycle_claims(
        "The capability is awaiting human approval.", ordinary.objective
    )
    assert agent._claims_requiring_invention_evidence(
        explicit, "The capability is awaiting human approval.", ordinary
    ) == {"approval_pending"}


def test_completion_rejection_trace_preserves_exact_failure_reason(
    planning_environment,
):
    from agent_harness.storage.repositories import insert_task

    task_id = insert_task("Read a file and write a report")
    plan, _ = _autonomous_plan("Read a file and write a report", task_id)
    insert_autonomous_plan(plan)
    reason = "The exact persisted execution evidence is missing."

    agent._record_unverified_completion(
        plan.objective, task_id, plan.plan_id, reason
    )

    trace = fetch_execution_traces(task_id)[-1]
    assert trace["event_type"] == "completion_rejected"
    assert trace["details"]["reason"] == reason


def test_csv_data_quality_audit_composes_existing_capabilities_without_invention(
    planning_environment,
):
    objective = (
        "Analyze workspace/csv_profile_test_data.csv, identify potential data quality "
        "problems, distinguish critical issues from minor issues, recommend specific "
        "corrections, and save an actionable data quality audit to "
        "workspace/data_quality_audit.md."
    )
    _register_csv_profile(lambda **_arguments: "{}")

    analysis = analyze_objective(objective)
    plan, capability_analysis = _autonomous_plan(
        objective,
        "task-csv-quality-plan",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert analysis.inputs == ["csv_profile_test_data.csv"]
    assert analysis.outputs == ["data_quality_audit.md"]
    assert {
        "identify potential data quality problems",
        "distinguish critical issues from minor issues",
        "recommend specific corrections",
    } <= set(analysis.success_criteria)
    assert plan.decision == "execute"
    assert plan.invention_plan is None
    assert plan.gap_assessment.category == GapCategory.COMBINABLE_CAPABILITIES
    assert [task.requirements for task in plan.subtasks] == [
        ["profile csv"],
        ["read file"],
        [],
        [],
        [],
        ["write file"],
    ]
    assert [task.reasoning_operations for task in plan.subtasks] == [
        [],
        [],
        ["identify"],
        ["classify"],
        ["recommend"],
        [],
    ]
    assert all(
        plan.subtasks[index].dependencies == [plan.subtasks[index - 1].subtask_id]
        for index in range(1, len(plan.subtasks))
    )
    assert {
        mapping.requirement: mapping.selected[0]["name"]
        for mapping in plan.mappings
        if mapping.selected
    } == {
        "profile csv": "csv_profile",
        "read file": "read_file",
        "write file": "write_file",
    }
    assert not capability_analysis.gaps


def test_existing_capability_is_reused_without_invention(planning_environment):
    plan, capability_analysis = _autonomous_plan(
        "Read a file", "task-existing",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert plan.gap_assessment.category == GapCategory.EXISTING_CAPABILITY
    assert plan.decision == "execute"
    assert plan.invention_plan is None
    assert capability_analysis.matches["read file"].selected.name == "read_file"


def test_multiple_existing_tools_are_composed_in_dependency_order(planning_environment):
    plan, capability_analysis = _autonomous_plan(
        "Read a file, then write text to a file",
        "task-composition",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert plan.gap_assessment.category == GapCategory.COMBINABLE_CAPABILITIES
    assert [item.selected[0]["name"] for item in plan.mappings] == [
        "read_file",
        "write_file",
    ]
    assert plan.subtasks[1].dependencies == [plan.subtasks[0].subtask_id]
    assert [item.subtask_id for item in topological_order(plan.subtasks)] == [
        "step_1",
        "step_2",
    ]
    assert not capability_analysis.gaps


@pytest.mark.asyncio
async def test_conjunctions_decompose_into_dependent_existing_file_operations(
    planning_environment,
):
    objective = "Read a file and write a report"
    analysis = analyze_objective(objective)
    tasks = await _semantic_decompose(objective, analysis)
    plan, capability_analysis = await _autonomous_plan_async(
        objective, "task-conjunction"
    )

    assert [task.requirements for task in tasks] == [
        ["read file"],
        ["write file"],
    ]
    assert tasks[1].dependencies == [tasks[0].subtask_id]
    assert [mapping.selected[0]["name"] for mapping in plan.mappings] == [
        "read_file",
        "write_file",
    ]
    assert plan.decision == "execute"
    assert not capability_analysis.gaps


def test_csv_employee_ranking_requires_deterministic_capability(
    planning_environment,
):
    objective = (
        "Analyze a CSV dataset, identify the five highest-paid employees, and save "
        "a report containing their names, departments, and salaries."
    )
    plan, capability_analysis = _autonomous_plan(objective, "task-csv-ranking")

    assert plan.decision == "invent"
    assert plan.invention_plan is not None
    assert plan.gap_assessment.category == GapCategory.GENUINELY_MISSING_TOOL
    assert plan.analysis.inputs == ["CSV dataset"]
    assert plan.analysis.outputs
    assert any("highest-paid employees" in item for item in plan.analysis.success_criteria)
    assert any(
        task.operation_type == OperationType.DETERMINISTIC_COMPUTATION
        and task.requires_deterministic_execution
        for task in plan.subtasks
    )
    assert all(
        plan.subtasks[index].dependencies == [plan.subtasks[index - 1].subtask_id]
        for index in range(1, len(plan.subtasks))
    )
    selected_tools = {
        mapping.requirement: mapping.selected[0]["name"]
        for mapping in plan.mappings
        if mapping.selected
    }
    assert selected_tools == {
        "read file": "read_file",
        "write file": "write_file",
    }
    assert all(
        mapping.execution_mode != "model_reasoning"
        for mapping in plan.mappings
        if mapping.operation_type == OperationType.DETERMINISTIC_COMPUTATION
    )
    assert capability_analysis.gaps


@pytest.mark.parametrize(
    ("objective", "expected_operations"),
    [
        ("Filter the CSV rows by department", ["filter"]),
        ("Sort the CSV rows by salary", ["sort"]),
        ("Rank the CSV employees by salary", ["rank"]),
        ("Aggregate salary totals by department in the CSV dataset", ["aggregate"]),
        ("Select the top five CSV records", ["rank", "select"]),
    ],
)
def test_deterministic_data_operations_are_not_bounded_reasoning(
    planning_environment, objective, expected_operations
):
    plan, capability_analysis = _autonomous_plan(objective, f"task-{objective}")

    assert plan.decision == "invent"
    assert plan.invention_plan is not None
    assert any(
        item.operation_type == OperationType.DETERMINISTIC_COMPUTATION
        and item.requires_deterministic_execution
        for item in plan.subtasks
    )
    assert all(
        item.execution_mode != "model_reasoning"
        for item in plan.mappings
        if item.operation_type == OperationType.DETERMINISTIC_COMPUTATION
    )
    assert capability_analysis.gaps


def test_genuine_capability_gap_produces_a_minimal_invention_plan(planning_environment):
    plan, _ = _autonomous_plan(
        "Transcribe the audio recording into a text transcript",
        "task-gap",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert plan.gap_assessment.category == GapCategory.GENUINELY_MISSING_TOOL
    assert plan.decision == "invent"
    assert plan.invention_plan is not None
    assert plan.invention_plan.tool_name == "transcribe_audio_recording"
    assert plan.invention_plan.estimated_value >= 0.65


def test_invention_name_uses_the_semantic_operation_id(planning_environment):
    objective = (
        "Parse a plain-text server log file and count occurrences by log level."
    )
    requirement = objective
    subtask = Subtask(
        "parse_and_analyze_log",
        objective,
        "Log levels are counted.",
        [requirement],
        operation_type=OperationType.DETERMINISTIC_COMPUTATION,
        requires_deterministic_execution=True,
    )
    assessment = GapAssessment(
        category=GapCategory.GENUINELY_MISSING_TOOL,
        requirements=[requirement],
        rationale="No registered capability covers the operation.",
        confidence=0.9,
        invention_warranted=True,
    )

    _, proposals = plan_inventions(
        objective,
        "task-log-name",
        ObjectiveAnalysis(
            objective=objective,
            goals=[objective],
            confidence=0.9,
        ),
        [subtask],
        [CapabilityMapping(requirement, subtask_id=subtask.subtask_id)],
        assessment,
    )

    assert len(proposals) == 1
    assert proposals[0].tool_name == "parse_and_analyze_log"


@pytest.mark.asyncio
async def test_csv_employee_ranking_requires_pending_deterministic_capability(
    planning_environment,
):
    from agent_harness.storage.repositories import fetch_invention_batch
    from agent_harness.tasks.manager import create_task

    objective = (
        "Analyze a CSV dataset, identify the five highest-paid employees, and save "
        "a report containing their names, departments, and salaries."
    )
    task_id = create_task(objective)
    workspace_input = planning_engine.WORKSPACE / "csv_profile_test_data.csv"
    original_bytes = workspace_input.read_bytes()

    plan, capability_analysis = await _autonomous_plan_async(objective, task_id)
    insert_autonomous_plan(plan)

    deterministic = [
        item for item in plan.subtasks
        if item.operation_type == OperationType.DETERMINISTIC_COMPUTATION
    ]
    assert plan.decision == "invent"
    assert deterministic
    assert all(item.requires_deterministic_execution for item in deterministic)
    assert not any(
        item.execution_mode == "model_reasoning"
        and item.operation_type == OperationType.DETERMINISTIC_COMPUTATION
        for item in plan.mappings
    )
    assert capability_analysis.gaps
    batch = fetch_invention_batch(plan.invention_batch_id)
    assert batch is not None
    assert batch["status"] == "planned"
    assert all(item["status"] == "planned" for item in batch["proposals"])
    assert workspace_input.read_bytes() == original_bytes


@pytest.mark.asyncio
async def test_csv_data_quality_objective_executes_and_verifies_audit(
    planning_environment, monkeypatch, tmp_path
):
    from agent_harness.tasks.manager import create_task

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    source = Path(__file__).parent.parent / "workspace" / "csv_profile_test_data.csv"
    shutil.copyfile(source, workspace / source.name)
    source_bytes = source.read_bytes()
    monkeypatch.setattr(local_tools, "WORKSPACE", workspace)

    def profile_csv(csv_path):
        with local_tools._workspace_path(csv_path).open(
            newline="", encoding="utf-8"
        ) as stream:
            rows = list(csv.DictReader(stream))
        columns = list(rows[0]) if rows else []
        missing = {
            column: sum(not row.get(column, "").strip() for row in rows)
            for column in columns
        }
        seen = set()
        duplicate_count = 0
        for row in rows:
            values = tuple(row.get(column, "") for column in columns)
            if values in seen:
                duplicate_count += 1
            seen.add(values)
        return json.dumps({
            "row_count": len(rows),
            "columns": columns,
            "missing_values": missing,
            "duplicate_rows": duplicate_count,
        })

    _register_csv_profile(profile_csv)

    async def execute_intent(*_args, **_kwargs):
        return SimpleNamespace(intent=agent.RequestIntent.EXECUTE)

    async def invention_is_not_expected(*_args, **_kwargs):
        raise AssertionError("A composable data-quality audit must not invent a tool.")

    monkeypatch.setattr(agent, "understand_request", execute_intent)
    monkeypatch.setattr(agent, "invent_tool", invention_is_not_expected)

    calls = []

    def tool_call(call_id, name, arguments):
        calls.append(name)
        return SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
        )

    class Completions:
        def __init__(self):
            self.round = 0

        async def create(self, **kwargs):
            messages = kwargs["messages"]
            if self.round == 0:
                message = SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call(
                        "profile-csv",
                        "csv_profile",
                        {"csv_path": source.name},
                    )],
                )
            elif self.round == 1:
                profile_result = next(
                    item["content"] for item in reversed(messages)
                    if item.get("role") == "tool"
                )
                assert json.loads(profile_result)["row_count"] == 9
                message = SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call(
                        "read-csv",
                        "read_file",
                        {"filename": source.name},
                    )],
                )
            elif self.round == 2:
                source_text = next(
                    item["content"] for item in reversed(messages)
                    if item.get("role") == "tool"
                )
                rows = list(csv.DictReader(io.StringIO(source_text)))
                duplicate_rows = []
                seen = set()
                for row in rows:
                    values = tuple(row.values())
                    if values in seen:
                        duplicate_rows.append(row)
                    seen.add(values)
                missing = {
                    column: [
                        row["name"] for row in rows
                        if not row.get(column, "").strip()
                    ]
                    for column in rows[0]
                    if any(not row.get(column, "").strip() for row in rows)
                }
                report_lines = [
                    "# Data Quality Audit",
                    "",
                    "## Critical issues",
                    "- Missing salary for Tara Iyer: verify the source payroll record "
                    "and populate only after confirmation.",
                ]
                report_lines.extend(
                    f"- Duplicate employee row for {row['name']} (ID {row['id']}): "
                    "verify the employee key, then remove the duplicate."
                    for row in duplicate_rows
                )
                report_lines.extend([
                    "",
                    "## Minor issues",
                    "- Missing age for Anaya Das: confirm against the source record "
                    "before updating.",
                    "- Missing city for Zoya Khan: confirm the location with the "
                    "responsible data owner.",
                    "",
                    "## Evidence and recommended corrections",
                    f"- Missing-value evidence: {json.dumps(missing, sort_keys=True)}",
                    "- Review the source system for blank values; do not infer salary, "
                    "age, or location.",
                    "- Confirm the repeated full row before retaining one copy.",
                ])
                message = SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call(
                        "write-audit",
                        "write_file",
                        {
                            "filename": "data_quality_audit.md",
                            "content": "\n".join(report_lines) + "\n",
                        },
                    )],
                )
            else:
                message = SimpleNamespace(
                    content="The data quality audit was saved and verified.",
                    tool_calls=None,
                )
            self.round += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    objective = (
        "Analyze workspace/csv_profile_test_data.csv, identify potential data quality "
        "problems, distinguish critical issues from minor issues, recommend specific "
        "corrections, and save an actionable data quality audit to "
        "workspace/data_quality_audit.md."
    )
    task_id = create_task(objective)

    answer = await agent.run_agent(objective, task_id=task_id)

    destination = workspace / "data_quality_audit.md"
    assert answer == "The data quality audit was saved and verified."
    assert calls == ["csv_profile", "read_file", "write_file"]
    assert destination.is_file()
    report = destination.read_text(encoding="utf-8")
    assert "Critical issues" in report
    assert "Minor issues" in report
    assert "Tara Iyer" in report and "salary" in report
    assert "Anaya Das" in report and "age" in report
    assert "Zoya Khan" in report and "city" in report
    assert "Mira Shah (ID 2)" in report
    with source.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    missing_by_column = {
        column: [
            row["name"] for row in source_rows if not row[column].strip()
        ]
        for column in source_rows[0]
        if any(not row[column].strip() for row in source_rows)
    }
    assert missing_by_column == {
        "age": ["Anaya Das"],
        "salary": ["Tara Iyer"],
        "city": ["Zoya Khan"],
    }
    assert sum(
        1 for index, row in enumerate(source_rows)
        if row in source_rows[:index]
    ) == 1
    assert source.read_bytes() == source_bytes

    record = fetch_latest_autonomous_plan(task_id)
    assert record["plan"]["decision"] == "execute"
    assert record["plan"]["invention_plan"] is None
    assert fetch_task_status(task_id) == "completed"
    assert [
        trace["details"]["tool_name"]
        for trace in fetch_execution_traces(task_id)
        if trace["event_type"] == "tool_execution"
    ] == calls


def test_unfamiliar_objective_is_planned_without_user_named_tools_or_steps(
    planning_environment,
):
    objective = (
        "Deduplicate repeated customer records across two CSV files and produce "
        "a clean dataset"
    )
    plan, _ = _autonomous_plan(
        objective,
        "task-unfamiliar",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert plan.decision == "invent"
    assert plan.invention_plan is not None
    assert "deduplicate" in plan.invention_plan.tool_name
    assert not plan.analysis.needs_clarification


def test_known_capability_name_prevents_duplicate_invention(planning_environment):
    analysis = ObjectiveAnalysis(
        objective="Profile CSV",
        goals=["Profile CSV"],
        confidence=0.9,
    )
    assessment = GapAssessment(
        category=GapCategory.GENUINELY_MISSING_TOOL,
        requirements=["profile csv"],
        rationale="No enabled capability covers this operation.",
        confidence=0.9,
        invention_warranted=True,
    )
    plan = plan_invention(
        "Profile CSV",
        analysis,
        [Subtask("step_1", "Profile CSV", "Profile exists.", ["profile csv"])],
        [CapabilityMapping("profile csv")],
        assessment,
        known_names={"csv_profile"},
    )

    assert plan is None


def test_same_batch_name_collision_is_disambiguated_without_dropping_proposals():
    objective = "Create a recurring workflow to parse and normalize calendar events."
    parse_requirement = "extracts its calendar events"
    normalize_requirement = (
        "extracts its calendar events into normalized JSON records"
    )
    subtasks = [
        Subtask(
            "parse_ics",
            "Extract calendar events.",
            "Calendar events are parsed.",
            [parse_requirement],
        ),
        Subtask(
            "normalize_events",
            "Normalize extracted calendar events.",
            "Calendar events are normalized.",
            [normalize_requirement],
            dependencies=["parse_ics"],
        ),
    ]
    mappings = [
        CapabilityMapping(parse_requirement, subtask_id="parse_ics"),
        CapabilityMapping(normalize_requirement, subtask_id="normalize_events"),
    ]
    analysis = ObjectiveAnalysis(
        objective=objective,
        goals=[objective],
        confidence=0.9,
    )
    assessment = GapAssessment(
        category=GapCategory.GENUINELY_MISSING_TOOL,
        requirements=[parse_requirement, normalize_requirement],
        rationale="Both distinct operations need capabilities.",
        confidence=0.9,
        invention_warranted=True,
    )

    batch_id, proposals = plan_inventions(
        objective,
        "calendar-task",
        analysis,
        subtasks,
        mappings,
        assessment,
    )

    assert batch_id is not None
    assert len(proposals) == 2
    assert len({proposal.tool_name for proposal in proposals}) == 2
    assert proposals[0].tool_name == "parse_ics"
    assert proposals[1].tool_name == "normalize_events"
    assert proposals[1].dependency_refs == [
        {"kind": "proposal", "id": proposals[0].proposal_id}
    ]


def test_active_reusable_strategy_avoids_invention_when_workflow_is_composable(
    planning_environment,
):
    from agent_harness.strategies.models import Strategy
    from agent_harness.strategies.registry import register_strategy

    register_strategy(Strategy(
        name="Report generation workflow",
        description="Generate a report using existing file capabilities.",
        applicable_problem_types=["generate report"],
        required_capabilities=["read_file", "write_file"],
        steps=["Read the source", "Write the report"],
        state="active",
    ))

    plan, _ = _autonomous_plan(
        "Generate a report", "task-workflow",
        {tool.name for tool in TOOL_REGISTRY.values()},
    )

    assert plan.gap_assessment.category == GapCategory.EXISTING_CAPABILITY
    assert plan.decision == "execute"
    assert plan.invention_plan is None
    assert plan.mappings[0].strategies


def test_cycle_in_dependency_graph_is_rejected():
    tasks = [
        Subtask("a", "first", "first complete", dependencies=["b"]),
        Subtask("b", "second", "second complete", dependencies=["a"]),
    ]

    with pytest.raises(ValueError, match="Circular"):
        topological_order(tasks)


def test_underspecified_objective_requests_clarification(planning_environment):
    plan, _ = _autonomous_plan("Fix it", "task-ambiguous")

    assert analyze_objective("Fix it").needs_clarification
    assert plan.decision == "clarify"
    assert plan.gap_assessment.category == GapCategory.AMBIGUOUS_OBJECTIVE


def test_v9_plan_metadata_is_persisted_and_legacy_json_gets_safe_defaults(
    planning_environment,
):
    from agent_harness.tasks.manager import create_task

    task_id = create_task("Read a file")
    legacy_task_id = create_task("Read another file")
    plan, _ = _autonomous_plan("Read a file", task_id)
    insert_autonomous_plan(plan)
    insert_plan(agent._task_plan_from_autonomous(plan, task_id))

    with database.get_connection() as connection:
        task_plan_row = connection.execute(
            "SELECT plan_json FROM plans WHERE plan_id = ?", (plan.plan_id,)
        ).fetchone()
        assert task_plan_row is not None
        task_plan_data = json.loads(task_plan_row[0])
        assert task_plan_data["steps"][0]["operation_type"] == "tool_execution"
        assert task_plan_data["steps"][0]["input_contract"]["schema"]

        legacy_plan_id = "legacy-plan-v1"
        connection.execute(
            """INSERT INTO autonomous_plans
               (plan_id, task_id, objective, decision, status, plan_json,
                created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                legacy_plan_id,
                legacy_task_id,
                "Read another file",
                "execute",
                "planned",
                json.dumps({
                    "subtasks": [{
                        "subtask_id": "step_1",
                        "description": "Read a file",
                        "expected_outcome": "File content is available.",
                        "requirements": ["read file"],
                        "dependencies": [],
                        "reasoning_operations": [],
                    }],
                    "mappings": [{
                        "requirement": "read file",
                        "selected": [{"name": "read_file"}],
                        "status": "available",
                        "execution_mode": "tool",
                    }],
                    "gap_assessment": {"category": "existing_capability"},
                }),
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )

    legacy = fetch_latest_autonomous_plan(legacy_task_id)
    assert legacy["plan"]["decomposition_method"] == "legacy_regex"
    assert legacy["plan"]["validation_status"] == "not_run"
    assert legacy["plan"]["subtasks"][0]["operation_type"] == "tool_execution"
    assert legacy["plan"]["subtasks"][0]["input_contract"]["schema"] == {}
    assert legacy["plan"]["mappings"][0]["verified_executable_coverage"] is True
    with database.get_connection() as connection:
        stored_json = connection.execute(
            "SELECT plan_json FROM autonomous_plans WHERE plan_id = ?",
            (legacy_plan_id,),
        ).fetchone()[0]
    assert "decomposition_method" not in json.loads(stored_json)


def _transcription_specification_design():
    return {
        "description": "Transcribe an audio recording into text.",
        "purpose": "Transcribe the supplied audio file.",
        "inputs": {
            "type": "object",
            "description": "Audio input.",
            "properties": {
                "source_path": {
                    "type": "string",
                    "description": "Path to an audio file.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
            },
            "required": ["source_path"],
            "additionalProperties": False,
        },
        "outputs": {"type": "string", "description": "Transcript text."},
        "functional_requirements": ["Transcribe audio to text."],
        "validation_requirements": ["Return a transcript for valid audio."],
        "error_handling_requirements": ["Reject missing and invalid audio files."],
        "dependencies": [],
        "test_cases": [
            {
                "category": "normal",
                "inputs": {"source_path": "speech.wav"},
                "files": {
                    "speech.wav": {"encoding": "base64", "content": "aGVsbG8="},
                },
                "expected_output": "hello",
            },
            {
                "category": "boundary",
                "inputs": {"source_path": "silent.wav"},
                "files": {
                    "silent.wav": {"encoding": "base64", "content": ""},
                },
                "expected_output": "",
            },
            {
                "category": "malformed",
                "inputs": {"source_path": 5},
                "expected_error": "source_path must be a path string",
            },
            {
                "category": "adversarial",
                "inputs": {"source_path": ["/outside.wav"]},
                "expected_error": "invalid path",
            },
        ],
    }


@pytest.mark.asyncio
async def test_failed_autonomous_invention_is_traced_and_not_claimed_successfully(
    planning_environment, monkeypatch
):
    task_ids = []
    from agent_harness.storage.repositories import insert_task

    def create_persisted_task(text):
        task_id = insert_task(text)
        task_ids.append(task_id)
        return task_id

    monkeypatch.setattr(agent, "create_task", create_persisted_task)
    monkeypatch.setattr(agent, "client", SimpleNamespace())
    from agent_harness.invention import batches

    async def return_specification(*_args, **_kwargs):
        return _transcription_specification_design(), {
            "component": "test_specification_designer",
            "model": "test-model",
        }

    monkeypatch.setattr(
        batches, "generate_specification_design", return_specification
    )

    async def fail_invention(*_args, **_kwargs):
        from agent_harness.invention.tool_generator import ToolGenerationError
        raise ToolGenerationError("controlled generation failure", stage="generation")

    monkeypatch.setattr(batches, "invent_tool", fail_invention)

    answer = await agent.run_agent(
        "Transcribe the audio recording into a text transcript"
    )

    assert "generation:ToolGenerationError" in answer
    assert "awaiting human approval" not in answer
    assert fetch_task_status(task_ids[0]) == "blocked"
    record = fetch_latest_autonomous_plan(task_ids[0])
    assert record["status"] == "batch_blocked"
    assert [trace["event_type"] for trace in fetch_execution_traces(task_ids[0])] == [
        "planning_completed",
        "invention_batch_updated",
    ]


@pytest.mark.asyncio
async def test_autonomous_proposal_uses_real_sandbox_and_waits_for_human_approval(
    planning_environment, monkeypatch
):
    if available_container_runtime() is None:
        pytest.skip("Docker or Podman is unavailable; sandbox fails closed.")

    from agent_harness.tasks.manager import create_task

    objective = "Deduplicate repeated integer values"
    tool_name = "deduplicate_repeated_integer_values"
    specification_design = {
        "description": "Remove duplicate integers from a list.",
        "purpose": "Return sorted unique integers from a list.",
        "inputs": {
            "type": "object",
            "description": "Integer values to deduplicate.",
            "properties": {
                "values": {
                    "type": "array",
                    "description": "Input integer values.",
                    "items": {"type": "integer"},
                },
            },
            "required": ["values"],
            "additionalProperties": False,
        },
        "outputs": {
            "type": "array",
            "description": "Unique integer values in sorted order.",
            "items": {"type": "integer"},
        },
        "functional_requirements": ["Return sorted unique integer values."],
        "validation_requirements": [
            "Preserve all unique values and remove duplicates."
        ],
        "error_handling_requirements": ["Reject non-list input."],
        "dependencies": [],
        "test_cases": [
            {
                "category": "normal",
                "inputs": {"values": [2, 1, 2]},
                "expected_output": [1, 2],
            },
            {
                "category": "boundary",
                "inputs": {"values": []},
                "expected_output": [],
            },
            {
                "category": "malformed",
                "inputs": {"values": "2,1"},
                "expected_error": "values must be a list",
            },
            {
                "category": "adversarial",
                "inputs": {"values": [2147483648, -2147483648, 2147483648]},
                "expected_output": [-2147483648, 2147483648],
            },
        ],
    }
    source = (
        "def run(values):\n"
        "    if not isinstance(values, list):\n"
        "        raise ValueError('values must be a list')\n"
        "    return sorted(set(values))\n"
    )
    supplementary_tests = (
        "from tool import run\n"
        "def test_duplicates_are_removed():\n"
        "    assert run(values=[3, 1, 3]) == [1, 3]\n"
    )

    async def generation_stub(*_args, **_kwargs):
        return source, supplementary_tests

    from agent_harness.invention import batches

    async def specification_stub(*_args, **_kwargs):
        return specification_design, {
            "component": "test_specification_designer",
            "model": "test-model",
        }

    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(
        batches, "generate_specification_design", specification_stub
    )
    monkeypatch.setattr(pipeline, "generate_tool_artifacts", generation_stub)
    task_id = create_task(objective)

    answer = await agent.run_agent(objective, task_id=task_id)

    assert "awaiting human approval" in answer
    assert "Nothing was activated" in answer
    record = fetch_latest_autonomous_plan(task_id)
    assert record["status"] == "awaiting_approval"
    invention_id = record["plan"]["invention_ref"]["invention_id"]
    version = record["plan"]["invention_ref"]["version"]
    invention = pipeline.fetch_invention(invention_id, version)
    report = fetch_validation_report(invention_id, version)
    approval = fetch_latest_approval(invention_id, version)
    assert invention["state"] == "awaiting_approval"
    assert report["overall_assessment"] == "passed"
    assert report["source_sha256"] == invention["artifact_sha256"]
    assert approval["decision"] == "pending"
    assert fetch_task_status(task_id) == "awaiting_approval"
    assert tool_name not in TOOL_REGISTRY
    assert report["test_results"]["status"] == SandboxStatus.PASSED.value
    assert "TRUSTED_TESTS_PASSED=" in report["test_results"]["stdout"]
    assert "GENERATED_TESTS_PASSED=" in report["test_results"]["stdout"]
    design_metadata = report["performance"]["specification_design"]
    assert design_metadata["specification_sha256"]
    assert design_metadata["oracle_sha256"]
    assert invention["specification"]["test_cases"][0]["category"] == "normal"
    assert invention["specification"]["test_cases"][-1]["category"] == "adversarial"

    approved = approve(invention_id, "Approved by the test's explicit human action.")
    assert approved.decision.value == "approved"
    activated_tool = activate_invention(invention_id, version)
    assert activated_tool.name == tool_name
    assert activated_tool.name in TOOL_REGISTRY

    class Completions:
        def __init__(self):
            self.responses = [
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        id="deduplicate-1",
                        function=SimpleNamespace(
                            name=tool_name,
                            arguments='{"values":[3,1,3]}',
                        ),
                    )],
                ))]),
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content="Duplicate values are removed.",
                    tool_calls=None,
                ))]),
            ]

        async def create(self, **_kwargs):
            return self.responses.pop(0)

    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    continued = await agent.run_agent(
        objective,
        task_id=task_id,
        resume=True,
    )
    assert continued == "Duplicate values are removed."
    assert fetch_task_status(task_id) == "completed"
    assert fetch_invention(invention_id, version)["state"] == "active"
    trace_types = [item["event_type"] for item in fetch_execution_traces(task_id)]
    assert "invention_batch_activated" in trace_types
    assert "tool_execution" in trace_types
    assert "execution_completed" in trace_types


@pytest.mark.asyncio
async def test_rejected_invention_cannot_resume_original_objective(
    planning_environment, monkeypatch
):
    from agent_harness.tasks.manager import create_task

    task_id = create_task("Transcribe the audio recording")
    plan, _ = await _autonomous_plan_async(
        "Transcribe the audio recording", task_id,
    )
    insert_autonomous_plan(plan)
    update_autonomous_plan(
        plan.plan_id,
        status="awaiting_approval",
        invention_id="rejected-invention",
        invention_version=1,
    )
    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(
        agent,
        "fetch_invention",
        lambda *_args: {
            "name": "transcribe_audio_recording",
            "state": "rejected",
            "version": 1,
        },
    )
    monkeypatch.setattr(
        agent,
        "fetch_latest_approval",
        lambda *_args: {"decision": "rejected"},
    )

    answer = await agent.run_agent(
        "Transcribe the audio recording",
        task_id=task_id,
        resume=True,
    )

    assert "was not approved" in answer
    assert fetch_task_status(task_id) == "blocked"
    assert fetch_latest_autonomous_plan(task_id)["status"] == "rejected"


@pytest.mark.parametrize(
    ("invention_state", "decision", "expected", "task_status"),
    [
        ("awaiting_approval", "pending", "awaiting human approval", "awaiting_approval"),
        ("approved", "approved", "approved but not active", "awaiting_approval"),
        (
            "modification_requested",
            "modification_requested",
            "Modifications were requested",
            "blocked",
        ),
    ],
)
@pytest.mark.asyncio
async def test_resume_never_bypasses_pending_approval_or_activation(
    planning_environment, monkeypatch, invention_state, decision, expected, task_status
):
    from agent_harness.tasks.manager import create_task, update_task_status

    task_id = create_task("Transcribe the audio recording")
    plan, _ = await _autonomous_plan_async(
        "Transcribe the audio recording", task_id
    )
    insert_autonomous_plan(plan)
    update_autonomous_plan(
        plan.plan_id,
        status="awaiting_approval",
        invention_id="held-invention",
        invention_version=1,
    )
    update_task_status(task_id, "awaiting_approval")
    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(
        agent,
        "fetch_invention",
        lambda *_args: {
            "name": "transcribe_audio_recording",
            "state": invention_state,
            "version": 1,
        },
    )
    monkeypatch.setattr(
        agent,
        "fetch_latest_approval",
        lambda *_args: {"decision": decision},
    )

    answer = await agent.run_agent(
        "Transcribe the audio recording",
        task_id=task_id,
        resume=True,
    )

    assert expected in answer
    assert fetch_latest_autonomous_plan(task_id)["plan_id"] == plan.plan_id
    assert fetch_task_status(task_id) == task_status


@pytest.mark.asyncio
async def test_explicitly_activated_capability_resumes_original_objective(
    planning_environment, monkeypatch
):
    from agent_harness.tasks.manager import create_task

    objective = "Transcribe the audio recording into a text transcript"
    task_id = create_task(objective)
    prior, _ = await _autonomous_plan_async(objective, task_id)
    insert_autonomous_plan(prior)
    update_autonomous_plan(
        prior.plan_id,
        status="awaiting_approval",
        invention_id="approved-invention",
        invention_version=1,
    )
    tool = Tool(
        name="transcribe_audio_recording",
        description="Transcribe the audio recording into a text transcript.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        source="invention",
        executor=lambda: "transcript",
        supported_operations=["transcribe audio recording"],
        version=1,
        tags=["approved-invention"],
        artifact_sha256="expected-hash",
    )
    register_tool(tool)
    monkeypatch.setattr(
        agent,
        "fetch_invention",
        lambda *_args: {
            "name": tool.name,
            "state": "active",
            "version": 1,
            "implementation": "def run():\n    return 'transcript'\n",
            "artifact_sha256": "expected-hash",
        },
    )
    monkeypatch.setattr(
        agent, "_persisted_lifecycle_state", lambda *_args: "approved"
    )
    monkeypatch.setattr(
        agent,
        "fetch_latest_approval",
        lambda *_args: {"decision": "approved"},
    )

    class Completions:
        def __init__(self):
            self.responses = [
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        id="transcribe-1",
                        function=SimpleNamespace(
                            name=tool.name, arguments="{}"
                        ),
                    )],
                ))]),
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content="Transcript is available.",
                    tool_calls=None,
                ))]),
            ]

        async def create(self, **_kwargs):
            return self.responses.pop(0)

    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )

    answer = await agent.run_agent(
        objective,
        task_id=task_id,
        resume=True,
    )

    assert answer == "Transcript is available."
    assert fetch_task_status(task_id) == "completed"
    latest = fetch_latest_autonomous_plan(task_id)
    assert latest["status"] == "completed"
    prior_record = next(
        item for item in list_autonomous_plans(task_id, limit=10)
        if item["plan_id"] == prior.plan_id
    )
    assert prior_record["status"] == "capability_activated"
    trace_types = [item["event_type"] for item in fetch_execution_traces(task_id)]
    assert "tool_execution" in trace_types
    assert "execution_completed" in trace_types
    assert "approved_capability_activated" in trace_types


@pytest.mark.asyncio
async def test_cli_inspects_persisted_plans_and_execution_traces(
    planning_environment, monkeypatch, capsys
):
    import builtins

    from agent_harness import main
    from agent_harness.storage.repositories import (
        insert_execution_trace,
    )
    from agent_harness.tasks.manager import create_task

    task_id = create_task("Read a file")
    plan, _ = await _autonomous_plan_async(
        "Read a file", task_id,
        {tool.name for tool in TOOL_REGISTRY.values()},
    )
    insert_autonomous_plan(plan)
    insert_execution_trace(
        plan.plan_id, task_id, "planning_completed", {"decision": "execute"}
    )

    commands = iter(["/plans", f"/traces {task_id}", "/batches", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda _prompt: next(commands))
    monkeypatch.setattr(main, "validate_config", lambda: None)
    monkeypatch.setattr(main, "register_local_tools", lambda: None)
    monkeypatch.setattr(main, "load_active_inventions", lambda: [])
    monkeypatch.setattr(main, "inspect_registry", lambda: None)

    async def no_mcp(_stack):
        return None

    monkeypatch.setattr(main, "connect_mcp", no_mcp)

    await main.async_main()

    output = capsys.readouterr().out
    assert plan.plan_id in output
    assert task_id in output
    assert "planning_completed" in output
    assert '"decision": "execute"' in output
    assert "--- INVENTION BATCHES ---" in output
