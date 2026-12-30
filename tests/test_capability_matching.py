import pytest

from agent_harness.capabilities.gap_detector import detect_gaps
from agent_harness.capabilities.matcher import analyze_capabilities, extract_requirements
from agent_harness.capabilities.models import Capability, CapabilityState
from agent_harness.capabilities.registry import CAPABILITY_REGISTRY
from agent_harness.capabilities.registry import register_capability
from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY
from agent_harness.runtime.orchestrator import orchestrate_objective
from agent_harness.tools import executor, local_tools
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import TOOL_REGISTRY, register_tool


@pytest.fixture
def registered_local_tools(monkeypatch):
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()
    monkeypatch.setattr(
        "agent_harness.capabilities.matcher.list_inventions", lambda: []
    )
    local_tools.register_local_tools()
    yield
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()


@pytest.mark.parametrize(
    ("objective", "expected_requirement", "expected_tool"),
    [
        ("Create a file named notes.txt", "write file", "write_file"),
        ("Save text to a file", "write file", "write_file"),
        ("Read a file", "read file", "read_file"),
        ("List files in the workspace", "list files", "list_files"),
    ],
)
def test_common_file_intents_match_registered_tools(
    registered_local_tools, objective, expected_requirement, expected_tool
):
    analysis = analyze_capabilities(objective)

    assert analysis.requirements == [expected_requirement]
    assert analysis.matches[expected_requirement].selected.name == expected_tool
    assert analysis.gaps == []


def test_unknown_specialized_operation_is_a_genuine_gap(registered_local_tools):
    analysis = analyze_capabilities("Transcribe the audio recording")

    assert analysis.requirements == ["transcribe audio recording"]
    assert len(analysis.gaps) == 1
    assert analysis.gaps[0].gap_type == "missing tool"


def test_disabled_tool_is_reported_as_unavailable_not_missing(registered_local_tools):
    TOOL_REGISTRY["write_file"].enabled = False

    analysis = analyze_capabilities("Create a text file")
    match = analysis.matches["write file"]

    assert match.selected is None
    assert match.status == "disabled"
    assert analysis.gaps[0].gap_type == "capability unavailable"
    assert analysis.gaps[0].existing_candidates == ["write_file"]


def test_disabled_execution_policy_is_a_permission_gap(registered_local_tools):
    TOOL_REGISTRY["write_file"].execution_policy = "disabled"

    analysis = analyze_capabilities("Save text to a file")

    assert analysis.matches["write file"].status == "insufficient_permission"
    assert analysis.gaps[0].gap_type == "insufficient permission"


@pytest.mark.asyncio
async def test_execution_failure_does_not_create_capability_gap(
    registered_local_tools, monkeypatch
):
    TOOL_REGISTRY["write_file"].executor = lambda **_kwargs: (_ for _ in ()).throw(
        OSError("workspace is read-only")
    )
    monkeypatch.setattr(executor, "insert_execution", lambda *_args: None)

    result = await executor.call_tool(
        "write_file", {"filename": "failed.txt", "content": "text"}
    )
    analysis = analyze_capabilities("Write text to a file")

    assert result.success is False
    assert analysis.gaps == []
    assert analysis.matches["write file"].selected.name == "write_file"


def test_missing_dependency_is_not_mislabeled_as_missing_tool(registered_local_tools):
    TOOL_REGISTRY["write_file"].dependencies = ["text-storage"]

    analysis = analyze_capabilities("Create a file")

    assert analysis.matches["write file"].status == "missing_dependency"
    assert analysis.gaps[0].gap_type == "missing dependency"
    assert analysis.gaps[0].existing_candidates == ["write_file"]


def _register_png_dependency_tool(runtime_dependencies=None, dependencies=None):
    register_tool(Tool(
        name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        parameters={"type": "object", "properties": {}},
        source="invention",
        executor=lambda **_kwargs: "converted",
        supported_operations=["Convert the PNG to grayscale."],
        dependencies=dependencies or [],
        runtime_dependencies=runtime_dependencies,
        tags=["verification:png_grayscale"],
    ))


def test_pinned_sandbox_dependency_is_available_to_matcher(registered_local_tools):
    _register_png_dependency_tool(runtime_dependencies=[PILLOW_DEPENDENCY])

    match = analyze_capabilities("Convert the PNG to grayscale").matches[
        "convert png grayscale"
    ]

    assert match.selected.name == "png_to_grayscale"
    assert match.status == "available"


def test_unavailable_sandbox_dependency_is_reported_as_missing(registered_local_tools):
    _register_png_dependency_tool(runtime_dependencies=["Pillow==0.0.0"])

    match = analyze_capabilities("Convert the PNG to grayscale").matches[
        "convert png grayscale"
    ]

    assert match.selected is None
    assert match.status == "missing_dependency"


def test_legacy_package_metadata_is_stale_but_not_a_missing_dependency(
    registered_local_tools,
):
    _register_png_dependency_tool(dependencies=[PILLOW_DEPENDENCY])

    analysis = analyze_capabilities("Convert the PNG to grayscale")
    match = analysis.matches["convert png grayscale"]

    assert match.selected.name == "png_to_grayscale"
    assert match.status == "stale_metadata"
    assert "legacy capability dependency field" in match.selected.reason
    assert analysis.gaps == []


def test_unactivated_invention_is_matched_from_its_persisted_specification(
    registered_local_tools, monkeypatch
):
    monkeypatch.setattr(
        "agent_harness.capabilities.matcher.list_inventions",
        lambda: [{
            "invention_id": "log-parser-id",
            "name": "parse_and_aggregate_log",
            "rationale": "Parse and summarize server logs.",
            "state": "awaiting_approval",
            "specification": {
                "description": (
                    "Parse plain-text server log files, count occurrences by "
                    "log level, and extract the most frequent error message."
                ),
                "functional_requirements": [
                    "Parse plain-text server log files.",
                    "Count occurrences by log level.",
                ],
            },
        }],
    )

    analysis = analyze_capabilities(
        "Parse a plain-text server log file and count occurrences by log level.",
        requirements=["parse plain-text server log file", "count log level occurrences"],
    )
    matches = list(analysis.matches.values())

    assert all(match.selected is None for match in matches)
    assert all(match.status == "not_active" for match in matches)
    assert all(
        match.candidates[0].name == "parse_and_aggregate_log"
        for match in matches
    )
    assert all(gap.gap_type == "capability unavailable" for gap in analysis.gaps)


def test_log_parser_matches_filename_and_pluralized_analysis_requirements(
    registered_local_tools,
):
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

    analysis = analyze_capabilities(
        "Parse sample_log.txt, count log level occurrences, and extract "
        "the top 5 error messages.",
        requirements=[
            "parse sample_log.txt",
            "count log level occurrences",
            "extract top 5 error messages",
        ],
    )

    assert analysis.gaps == []
    assert {
        requirement: match.selected.name
        for requirement, match in analysis.matches.items()
    } == {
        "parse sample_log.txt": "parse_and_aggregate_log",
        "count log level occurrences": "parse_and_aggregate_log",
        "extract top 5 error messages": "parse_and_aggregate_log",
    }


def test_generic_terms_do_not_create_requirements_or_gaps(registered_local_tools):
    objective = "I have a test for a general file operation."

    assert extract_requirements(objective) == []
    assert detect_gaps(objective) == []


def test_workflow_test_validation_and_approval_actions_are_not_missing_tools(
    registered_local_tools,
):
    objective = (
        "Generate independent tests, validate the capability in the sandbox, "
        "and request human approval."
    )

    analysis = analyze_capabilities(objective)

    assert analysis.requirements == []
    assert analysis.gaps == []


def test_generate_operation_for_a_real_artifact_remains_matchable(
    registered_local_tools,
):
    assert extract_requirements("Generate a monthly CSV report") == [
        "generate monthly csv report"
    ]


def test_analysis_handles_explicit_permissions(registered_local_tools):
    TOOL_REGISTRY["write_file"].permissions = ["workspace:write"]

    denied = analyze_capabilities("Create a file")
    allowed = analyze_capabilities(
        "Create a file", available_permissions={"workspace:write"}
    )

    assert denied.gaps[0].gap_type == "insufficient permission"
    assert allowed.gaps == []
    assert allowed.matches["write file"].selected.name == "write_file"


def test_capability_metadata_and_supported_operations_are_matched(registered_local_tools):
    capability = Capability(
        name="Text persistence",
        description="A store for working artifacts.",
        category="storage",
        input_requirements={"filename": "file path", "content": "text"},
        output_expectations={"result": "file saved"},
        supported_operations=["create text file", "write file"],
        state=CapabilityState.ACTIVE,
    )
    register_capability(capability)

    analysis = analyze_capabilities("Create a text file")

    assert analysis.gaps == []
    assert any(
        candidate.name == "Text persistence" and candidate.available
        for candidate in analysis.matches["write file"].candidates
    )


@pytest.mark.asyncio
async def test_orchestrator_uses_discovery_analysis_before_execution(
    registered_local_tools, monkeypatch
):
    monkeypatch.setattr(
        "agent_harness.runtime.orchestrator.record_experience",
        lambda experience: experience,
    )

    async def execute(_plan, gaps):
        assert gaps == []
        return "write succeeded"

    result = await orchestrate_objective("Create test1.txt and write text", execute)

    assert result["capability_analysis"].matches["write file"].selected.name == "write_file"
    assert result["gaps"] == []
