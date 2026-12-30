import ast
import hashlib
import json
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import httpx
import tiktoken
from jsonschema import ValidationError as JSONSchemaValidationError, validate as validate_json
from groq import BadRequestError, RateLimitError
from pydantic import ValidationError

from agent_harness.approval.manager import (
    ApprovalDecision,
    approve,
    list_approval_queue,
    reject,
    request_modifications,
    submit_for_approval,
)
from agent_harness.capabilities.matcher import match_capabilities
from agent_harness.invention import activation, pipeline
from agent_harness.invention.activation import activate_invention, deactivate_invention
from agent_harness.invention import groq_retry
from agent_harness.invention.models import Invention
from agent_harness.invention.specification import (
    ToolSpecification,
    ToolSpecificationError,
    closed_error_response_schema,
    path_access_for_schema,
)
from agent_harness.invention.tool_generator import (
    MAX_COMPLETION_TOKENS,
    ToolGenerationError,
    generate_tool_artifacts,
    generate_tool_specification,
    validate_generated_artifacts,
)
from agent_harness.runtime.understanding import (
    RequestIntent,
    classify_intent,
    understand_request,
)
from agent_harness.storage import database
from agent_harness.storage.repositories import (
    fetch_invention,
    fetch_latest_approval,
    fetch_validation_report,
    insert_invention,
    insert_validation_report,
    set_invention_state,
)
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import TOOL_REGISTRY, register_tool
from agent_harness.experimentation.sandbox import (
    SandboxResult,
    SandboxStatus,
    available_container_runtime,
)
from agent_harness.runtime import agent as agent_runtime
from agent_harness.validation.contract_test_factory import (
    generate_validation_tests,
    make_csv_tests_sandbox_compatible,
)
from agent_harness.validation.validator import validate_invention
from agent_harness.experimentation.evaluator import evaluate_sandbox_result
from agent_harness.experimentation.runner import run_experiment
from agent_harness.invention.tool_generator import static_security_check


class MockCompletions:
    def __init__(self, content):
        self.content = content
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=self.content))
            ]
        )


class SequencedCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        content, finish_reason = outcome
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ]
        )


@pytest.fixture
def persistent_store(monkeypatch, tmp_path):
    database_path = tmp_path / "inventions.db"
    monkeypatch.setattr(database, "DATABASE_FILE", database_path)
    database.initialize_database()
    TOOL_REGISTRY.clear()
    yield database_path
    TOOL_REGISTRY.clear()


def _echo_specification() -> ToolSpecification:
    return ToolSpecification(
        tool_name="echo_text",
        description="Return the provided text.",
        purpose="Return the provided text without changes.",
        inputs={
            "type": "object",
            "description": "Text to return.",
            "properties": {
                "text": {"type": "string", "description": "Text to return."},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        outputs={"type": "string", "description": "The original text."},
        functional_requirements=["Return the input text unchanged."],
        validation_requirements=["A text example returns the same text."],
        error_handling_requirements=["Reject non-string input."],
        test_cases=[
            {"inputs": {"text": "hello"}, "expected_output": "hello"}
        ],
        original_request_reference="Create a test tool that returns text.",
    )


def _csv_profile_specification(invention_id="csv-profile-validation"):
    output_properties = {
        name: {"type": "object" if name in {
            "data_types", "missing_counts", "missing_percentages",
            "numeric_descriptive_statistics",
        } else "array" if name == "column_names" else "integer",
            "description": f"Expected {name}.",
        }
        for name in (
            "row_count", "column_count", "column_names", "data_types",
            "missing_counts", "missing_percentages", "duplicate_row_count",
            "numeric_descriptive_statistics",
        )
    }
    return ToolSpecification(
        invention_id=invention_id,
        tool_name="csv_profile",
        description="Build a structured profile of CSV contents.",
        purpose="Profile a CSV file.",
        inputs={
            "type": "object",
            "description": "CSV source path.",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
            },
            "required": ["csv_path"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "Structured CSV profile.",
            "properties": output_properties,
            "required": list(output_properties),
            "additionalProperties": False,
        },
        functional_requirements=["Profile CSV rows and columns."],
        validation_requirements=["Validate profile values against the CSV data."],
        error_handling_requirements=["Reject inaccessible and malformed CSV files."],
        original_request_reference="Test trusted CSV validation profile.",
    )


def _insert_awaiting_approval_invention(invention_id: str) -> None:
    invention = Invention(
        kind="tool",
        name="approval_test",
        rationale="Test approval lifecycle.",
        specification={},
        implementation="def run():\n    return 'ok'\n",
        state="awaiting_approval",
        invention_id=invention_id,
    )
    insert_invention(invention)
    report = validate_invention(
        invention_id,
        invention.version,
        invention.implementation,
        {"passed": True},
        [],
    )
    insert_validation_report(report)


def _insert_task_record(task_id: str) -> None:
    with database.get_connection() as connection:
        connection.execute(
            """INSERT INTO tasks
               (task_id, description, status, created_at, updated_at)
               VALUES (?, ?, 'running', 'test', 'test')""",
            (task_id, task_id),
        )


def _png_specification(
    source_access: str = "read",
    destination_access: str = "write",
) -> ToolSpecification:
    return ToolSpecification(
        tool_name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        purpose="Convert a PNG image to grayscale.",
        inputs={
            "type": "object",
            "description": "PNG source and destination paths.",
            "properties": {
                "source_path": {
                    "type": "string",
                    "description": "Source PNG.",
                    "format": "path",
                    "x-lacuna-path-access": source_access,
                },
                "destination_path": {
                    "type": "string",
                    "description": "Destination PNG.",
                    "format": "path",
                    "x-lacuna-path-access": destination_access,
                },
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "Converted image path.",
            "properties": {
                "output_path": {
                    "type": "string",
                    "description": "Generated PNG path.",
                },
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
        functional_requirements=["Convert the PNG to grayscale."],
        validation_requirements=["Verify valid grayscale PNG output."],
        error_handling_requirements=["Reject invalid paths and PNG data."],
        original_request_reference="Test persisted PNG activation contract.",
        verification_profile="png_grayscale",
    )


def _insert_validated_png_invention(
    invention_id: str,
    specification=None,
    implementation: str | None = None,
    *,
    version: int = 1,
) -> None:
    specification_data = (specification or _png_specification()).model_dump(
        mode="json"
    )
    specification_data.update(invention_id=invention_id, version=version)
    specification = ToolSpecification.model_validate(specification_data)
    fixture_path = Path(__file__).parent / "fixtures" / "png_to_grayscale_v3.py"
    invention = Invention(
        kind="tool",
        name=specification.tool_name,
        rationale=specification.original_request_reference,
        specification=specification.model_dump(mode="json"),
        implementation=implementation or fixture_path.read_text(encoding="utf-8"),
        tests=(
            "from tool import run\n"
            "def test_png_contract():\n"
            "    result = run(source_path='source.png', "
            "destination_path='destination.png')\n"
            "    assert result['output_path'] == 'destination.png'\n"
        ),
        state="awaiting_approval",
        version=version,
        invention_id=invention_id,
    )
    insert_invention(invention)
    report = validate_invention(
        invention_id,
        invention.version,
        invention.implementation,
        {"passed": True},
        [],
    )
    insert_validation_report(report)


def test_tool_specification_requires_complete_json_schemas_and_identifier():
    specification = _echo_specification()
    assert specification.inputs["type"] == "object"
    assert specification.inputs["properties"]["text"]["type"] == "string"
    assert specification.inputs["properties"]["text"]["description"]
    assert specification.inputs["required"] == ["text"]
    assert specification.inputs["additionalProperties"] is False
    assert specification.outputs["description"]

    malformed = specification.model_dump()
    malformed["inputs"].pop("properties")
    with pytest.raises(ValidationError) as error:
        ToolSpecification.model_validate(malformed)
    assert "inputs" in {str(item["loc"][0]) for item in error.value.errors()}

    with pytest.raises(ValidationError) as error:
        ToolSpecification.model_validate({
            **specification.model_dump(), "tool_name": "bad-name",
        })
    assert error.value.errors()[0]["loc"] == ("tool_name",)

    with pytest.raises(ValidationError) as error:
        ToolSpecification.model_validate({
            **specification.model_dump(), "purpose": "",
        })
    assert error.value.errors()[0]["loc"] == ("purpose",)

    invalid_input_names = specification.model_dump(mode="json")
    invalid_input_names["inputs"]["properties"]["not-valid"] = (
        invalid_input_names["inputs"]["properties"].pop("text")
    )
    invalid_input_names["inputs"]["required"] = ["not-valid"]
    with pytest.raises(ValidationError, match="valid Python identifiers"):
        ToolSpecification.model_validate(invalid_input_names)


def test_csv_profile_has_independent_deterministic_trusted_fixtures():
    specification = _csv_profile_specification()
    trusted_tests = generate_validation_tests(specification)

    assert trusted_tests is not None
    ast.parse(trusted_tests)
    for required_case in (
        "test_numeric_string_missing_and_duplicate_expectations",
        "test_empty_file_has_zero_counts_and_empty_metadata",
        "test_header_only_file_has_columns_and_no_rows",
        "test_malformed_csv_is_rejected_without_partial_profile",
        "test_missing_file_is_rejected",
        "test_path_traversal_outside_workspace_is_rejected",
    ):
        assert f"def {required_case}(" in trusted_tests
    assert '"std": 0.816496580927726' in trusted_tests
    assert "pytest" not in trusted_tests
    assert "from tool import run" in trusted_tests
    validate_generated_artifacts(
        "def run(csv_path):\n    return {'error': 'not found'}\n",
        trusted_tests,
        specification,
    )


def test_csv_error_schema_accepts_only_closed_success_or_error_objects():
    schema = closed_error_response_schema(_csv_profile_specification().outputs)
    closed_specification = ToolSpecification.model_validate({
        **_csv_profile_specification().model_dump(mode="json"),
        "outputs": schema,
    })
    assert closed_error_response_schema(closed_specification.outputs) == schema

    validate_json(
        instance={
            "row_count": 0,
            "column_count": 0,
            "column_names": [],
            "data_types": {},
            "missing_counts": {},
            "missing_percentages": {},
            "duplicate_row_count": 0,
            "numeric_descriptive_statistics": {},
        },
        schema=schema,
    )
    validate_json(instance={"error": "CSV file does not exist."}, schema=schema)
    with pytest.raises(JSONSchemaValidationError):
        validate_json(
            instance={"error": "CSV file does not exist.", "debug": "not permitted"},
            schema=schema,
        )


def test_persisted_csv_supplementary_tests_convert_without_pytest():
    source = (
        "import pytest\n"
        "from tool import run\n"
        "def test_profile():\n"
        "    result = run(csv_path='x')\n"
        '    assert result["missing_percentages"]["age"] == pytest.approx(25.0)\n'
        '    age_stats = result["numeric_descriptive_statistics"]["age"]\n'
        '    assert age_stats["mean"] == pytest.approx((30 + 25 + 30) / 3)\n'
    )

    converted = make_csv_tests_sandbox_compatible(source)

    assert "import pytest" not in converted
    assert "pytest.approx" not in converted
    assert "math.isclose" in converted
    validate_generated_artifacts(
        "def run(csv_path):\n    return {'error': csv_path}\n",
        converted,
        _csv_profile_specification(),
    )
    with pytest.raises(ValueError, match="changed"):
        make_csv_tests_sandbox_compatible(
            "import pytest\n"
            "from tool import run\n"
            "def test_profile():\n"
            "    assert pytest.approx(1.0) == 1.0\n"
        )

    duplicate_case = (
        "import pytest\n"
        "from tool import run\n"
        "def test_basic_profile():\n"
        "    csv_content = (\n"
        '        "4,Alice,30,70000,TRUE\\n"  # duplicate of row 1\n'
        "    )\n"
        '    assert result["missing_percentages"]["age"] == pytest.approx(25.0)\n'
        '    age_stats = result["numeric_descriptive_statistics"]["age"]\n'
        '    assert age_stats["count"] == 3\n'
        '    assert age_stats["mean"] == pytest.approx((30 + 25 + 30) / 3)\n'
    )
    converted_duplicate_case = make_csv_tests_sandbox_compatible(duplicate_case)
    assert '"1,Alice,30,70000,TRUE\\n"' in converted_duplicate_case
    assert 'age_stats["count"] == 3' in converted_duplicate_case
    assert "(30 + 25 + 30) / 3" in converted_duplicate_case


def test_png_verification_profile_pins_pillow_sandbox_dependency():
    specification_data = _echo_specification().model_dump(mode="json")
    specification_data.update({
        "verification_profile": "png_grayscale",
        "dependencies": [],
        "inputs": {
            "type": "object",
            "description": "PNG source and destination.",
            "properties": {
                "source_path": {
                    "type": "string",
                    "description": "Source PNG.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
                "destination_path": {
                    "type": "string",
                    "description": "Destination PNG.",
                    "format": "path",
                    "x-lacuna-path-access": "write",
                },
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
    })

    specification = ToolSpecification.model_validate(specification_data)

    assert specification.dependencies == ["Pillow==13.0.0"]
    specification_data["dependencies"] = ["Pillow>=12"]
    with pytest.raises(ValidationError, match="pinned dependency"):
        ToolSpecification.model_validate(specification_data)


def test_path_permissions_are_declared_per_input_and_checked_separately():
    specification = _png_specification()
    assert path_access_for_schema(specification.inputs) == {
        "source_path": "read",
        "destination_path": "write",
    }

    for field in ("source_path", "destination_path"):
        malformed = specification.model_dump(mode="json")
        malformed["inputs"]["properties"][field].pop("x-lacuna-path-access")
        with pytest.raises(ValidationError, match="requires x-lacuna-path-access"):
            ToolSpecification.model_validate(malformed)

    malformed = specification.model_dump(mode="json")
    malformed["permissions"] = ["filesystem_read", "filesystem_write"]
    with pytest.raises(ValidationError, match="Global filesystem permissions are not supported"):
        ToolSpecification.model_validate(malformed)

    malformed = specification.model_dump(mode="json")
    malformed["filesystem_requirements"] = {
        "source_path": "write",
        "destination_path": "read",
    }
    with pytest.raises(ValidationError, match="filesystem_requirements is not an access grant"):
        ToolSpecification.model_validate(malformed)


def test_generated_implementation_accepts_one_exact_run_contract():
    specification = _echo_specification()
    validate_generated_artifacts(
        "def run(text):\n    return text\n",
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run(text='hello') == 'hello'\n",
        specification,
    )


@pytest.mark.asyncio
async def test_generator_prompt_and_output_follow_the_run_contract():
    specification = _echo_specification()
    implementation = "def run(text):\n    return text\n"
    tests = (
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run(text='hello') == 'hello'\n"
    )
    completions = MockCompletions(json.dumps({
        "implementation": implementation,
        "tests": tests,
    }))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    generated_implementation, generated_tests = await generate_tool_artifacts(
        specification, client, "test-model"
    )

    assert generated_implementation == implementation
    assert generated_tests == tests
    prompt = completions.requests[0]["messages"][1]["content"]
    assert "exactly one synchronous, top-level function named run" in prompt
    assert "Tests must import run from tool" in prompt
    request = completions.requests[0]
    tokenizer = tiktoken.get_encoding("o200k_base")
    request_tokens = (
        sum(
            len(tokenizer.encode(message["content"]))
            for message in request["messages"]
        )
        + len(tokenizer.encode(json.dumps(request["response_format"], sort_keys=True)))
        + request["max_completion_tokens"]
        + 64
    )
    assert request["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    assert request_tokens < 8_000


@pytest.mark.asyncio
async def test_generator_repairs_groq_json_validate_failed_response():
    malformed = (
        '{"implementation": "from typing import Dict, Any\\n'
        'numeric_stats: Dict[str, Dict[str, Any]] = {}}'
    )
    error = BadRequestError(
        "json_validate_failed",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={
            "error": {
                "code": "json_validate_failed",
                "message": "Generated response is not valid JSON.",
                "failed_generation": malformed,
            }
        },
    )
    implementation = "def run(text):\n    return text\n"
    tests = (
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run(text='hello') == 'hello'\n"
    )
    completions = SequencedCompletions([
        error,
        (json.dumps({"implementation": implementation, "tests": tests}), "stop"),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = await generate_tool_artifacts(_echo_specification(), client, "test-model")

    assert result == (implementation, tests)
    assert len(completions.requests) == 2
    repair = completions.requests[1]["messages"][-1]["content"]
    assert "json_validate_failed" in repair
    assert "complete valid JSON object" in repair
    assert "numeric_stats" not in repair


@pytest.mark.asyncio
async def test_generator_retries_transient_rate_limit(monkeypatch):
    implementation = "def run(text):\n    return text\n"
    tests = (
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run(text='hello') == 'hello'\n"
    )
    rate_limit_error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "0.25"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    completions = SequencedCompletions([
        rate_limit_error,
        (json.dumps({"implementation": implementation, "tests": tests}), "stop"),
    ])
    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = await generate_tool_artifacts(_echo_specification(), client, "test-model")

    assert result == (implementation, tests)
    assert len(completions.requests) == 2
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_generator_detects_truncated_json_and_repairs_before_returning():
    truncated = (
        '{"implementation": "from typing import Dict, Any\\n'
        'numeric_stats: Dict[str, Dict[str, Any]] = {}}'
    )
    implementation = "def run(text):\n    return text\n"
    tests = (
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run(text='hello') == 'hello'\n"
    )
    completions = SequencedCompletions([
        (truncated, "length"),
        (json.dumps({"implementation": implementation, "tests": tests}), "stop"),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = await generate_tool_artifacts(_echo_specification(), client, "test-model")

    assert result == (implementation, tests)
    assert len(completions.requests) == 2
    retry_messages = completions.requests[1]["messages"]
    assert retry_messages[-2]["content"] == truncated
    assert "truncated" in retry_messages[-1]["content"]


@pytest.mark.asyncio
async def test_incomplete_generation_is_never_persisted_or_validated(
    persistent_store, monkeypatch
):
    malformed = (
        '{"implementation": "from typing import Dict, Any\\n'
        'numeric_stats: Dict[str, Dict[str, Any]] = {}}'
    )
    error = BadRequestError(
        "json_validate_failed",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={
            "error": {
                "code": "json_validate_failed",
                "failed_generation": malformed,
            }
        },
    )
    completions = SequencedCompletions([error, error, error])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    run_calls = []
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: run_calls.append("called"),
    )
    specification = _echo_specification()

    with pytest.raises(ToolGenerationError, match="after 3 attempts"):
        await pipeline.invent_tool(specification, client, "test-model")

    invention = fetch_invention(specification.invention_id)
    assert invention["state"] == "generation_failed"
    assert not invention["implementation"]
    assert fetch_validation_report(specification.invention_id, 1) is None
    assert run_calls == []
    assert len(completions.requests) == 3


@pytest.mark.asyncio
async def test_generator_returns_structured_error_when_run_is_missing():
    completions = MockCompletions(json.dumps({
        "implementation": "def helper(text):\n    return text\n",
        "tests": (
            "from tool import run\n"
            "def test_echo():\n"
            "    assert run(text='hello') == 'hello'\n"
        ),
    }))
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    with pytest.raises(ToolGenerationError, match="exactly one top-level") as error:
        await generate_tool_artifacts(_echo_specification(), client, "test-model")
    assert error.value.stage == "generation"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def helper(text):\n    return text\n", "exactly one top-level"),
        (
            "def run(text):\n    return text\n"
            "def run(text):\n    return text.upper()\n",
            "exactly one top-level",
        ),
        (
            "def helper():\n"
            "    def run(text):\n"
            "        return text\n"
            "    return run\n",
            "defined at module scope",
        ),
        (
            "def run(value):\n    return value\n",
            r"missing=\['text'\]",
        ),
        (
            "def run(text='hello'):\n    return text\n",
            r"required inputs with defaults=\['text'\]",
        ),
        (
            "def run(**kwargs):\n    return kwargs\n",
            r"\*args and \*\*kwargs",
        ),
        (
            "async def run(text):\n    return text\n",
            "synchronous function",
        ),
        (
            "def run(text):\n    return text\n"
            "run = lambda text: text\n",
            "rebind or dynamically create",
        ),
        (
            "import sys\n"
            "def run(text):\n"
            "    return text\n"
            "sys.modules[__name__].run = lambda text: text\n",
            "rebind or dynamically create",
        ),
        (
            "def run(text):\n"
            "    return text\n"
            "del run\n",
            "rebind or dynamically create",
        ),
    ],
)
def test_generated_implementation_rejects_invalid_run_contract(source, message):
    with pytest.raises(ToolGenerationError, match=message) as error:
        validate_generated_artifacts(
            source,
            "from tool import run\n"
            "def test_echo():\n"
            "    assert run(text='hello') == 'hello'\n",
            _echo_specification(),
        )
    assert error.value.stage == "generation"


@pytest.mark.parametrize(
    "tests",
    [
        "def test_echo():\n    assert True\n",
        "from tool import run\n"
        "def test_echo():\n"
        "    assert run() == 'hello'\n",
    ],
)
def test_generated_tests_must_call_run_with_specified_inputs(tests):
    with pytest.raises(ToolGenerationError, match="Generated tests"):
        validate_generated_artifacts(
            "def run(text):\n    return text\n",
            tests,
            _echo_specification(),
        )


def test_specification_builder_does_not_default_missing_fields_to_empty_objects():
    specification = generate_tool_specification(
        "new_tool", "A test tool", "Original request",
        purpose="Return the provided value.",
        inputs={
            "type": "object",
            "description": "Input contract.",
            "properties": {
                "value": {"type": "string", "description": "Value to return."},
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        outputs={"type": "string", "description": "Returned value."},
        functional_requirements=["Return the value unchanged."],
        validation_requirements=["Verify the returned value."],
        error_handling_requirements=["Reject invalid values."],
    )
    assert specification.inputs["properties"]["value"]["type"] == "string"

    with pytest.raises(ToolSpecificationError) as error:
        generate_tool_specification(
            "new_tool", "A test tool", "Original request",
            purpose="Do the requested operation",
            inputs={},
            outputs={"type": "string", "description": "Result."},
            functional_requirements=["Do the operation."],
            validation_requirements=["Verify the result."],
            error_handling_requirements=["Reject invalid input."],
        )
    assert "inputs" in error.value.invalid_fields


@pytest.mark.asyncio
async def test_fully_specified_invention_request_is_preserved_and_complete():
    request_text = """I need a new capability to convert PNG images to grayscale.
Inspect the existing tools and identify the missing functionality.
Design a new tool called png_to_grayscale with:
- Input: source PNG file path
- Input: destination PNG file path
- Output: confirmation of successful conversion
Proper validation for missing or invalid files.
Generate the tool, but do not activate it yet.
Submit it for validation and human approval."""
    request = await understand_request(request_text)

    assert request.intent == RequestIntent.INVENT
    assert request.original_request == request_text
    assert request.clarification_requirements == []
    assert request.tool_specification is not None
    assert request.tool_specification.tool_name == "png_to_grayscale"
    assert request.tool_specification.original_request_reference == request_text
    assert request.tool_specification.inputs["required"] == [
        "source_png_file_path", "destination_png_file_path",
    ]
    assert request.activation_requested is False
    ast.parse(generate_validation_tests(request.tool_specification))


@pytest.mark.asyncio
async def test_specification_extraction_completes_explicit_input_schema_metadata():
    request_text = """Create a new tool called png_to_grayscale to convert PNG images to grayscale.
Input: source PNG file path
Input: destination PNG file path
Output: confirmation of successful conversion
Validate missing and invalid files."""
    client = SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions(
        json.dumps({
            "tool_name": "png_to_grayscale",
            "description": "Convert PNG images to grayscale.",
            "purpose": "Convert PNG images to grayscale.",
            "inputs": {"type": "object", "properties": {}},
            "outputs": {"type": "string", "description": "Confirmation."},
            "functional_requirements": ["Convert the image."],
            "validation_requirements": ["Validate the files."],
            "error_handling_requirements": ["Report invalid files."],
        })
    )))

    request = await understand_request(request_text, client, "test-model")

    assert request.tool_specification is not None
    inputs = request.tool_specification.inputs
    assert inputs["type"] == "object"
    assert inputs["description"]
    assert inputs["properties"]["source_png_file_path"]["description"]
    assert inputs["properties"]["destination_png_file_path"]["description"]
    assert inputs["required"] == [
        "source_png_file_path", "destination_png_file_path",
    ]
    assert inputs["additionalProperties"] is False
    assert request.tool_specification.original_request_reference == request_text


@pytest.mark.asyncio
async def test_specification_extraction_normalizes_schema_metadata():
    request_text = "Create a new tool called uppercase_text to convert text to uppercase."
    client = SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions(
        json.dumps({
            "tool_name": "uppercase_text",
            "description": "Convert text to uppercase.",
            "purpose": "Convert text to uppercase.",
            "inputs": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
            "outputs": {"type": "string"},
            "functional_requirements": ["Return the text in uppercase."],
            "validation_requirements": ["Verify the output is uppercase."],
            "error_handling_requirements": ["Reject non-string input."],
        })
    )))

    request = await understand_request(request_text, client, "test-model")

    specification = request.tool_specification
    assert specification is not None
    assert specification.inputs["description"]
    assert specification.inputs["properties"]["text"]["description"]
    assert specification.inputs["required"] == ["text"]
    assert specification.inputs["additionalProperties"] is False
    assert specification.outputs["description"]


def test_request_intent_distinguishes_execute_discover_invent_and_improve():
    assert classify_intent("Read notes.txt") == RequestIntent.EXECUTE
    assert classify_intent("List existing tools") == RequestIntent.DISCOVER
    assert classify_intent("Generate a new tool for image conversion") == RequestIntent.INVENT
    assert classify_intent(
        "Create a reusable capability called `csv_profile`."
    ) == RequestIntent.INVENT
    assert classify_intent(
        "Develop a named reusable tool for CSV profiling."
    ) == RequestIntent.INVENT
    assert classify_intent("Improve the existing image converter") == RequestIntent.IMPROVE


@pytest.mark.asyncio
async def test_csv_profile_invention_request_is_incomplete_not_execution():
    request_text = (
        "Create a reusable capability called `csv_profile` that accepts a CSV "
        "file path and returns a profile. Generate independent tests, validate "
        "in the sandbox, then request human approval."
    )

    request = await understand_request(request_text)

    assert request.intent == RequestIntent.INVENT
    assert request.tool_specification is None
    assert request.clarification_requirements


@pytest.mark.asyncio
async def test_incomplete_invention_asks_only_for_missing_contract(persistent_store):
    request = await understand_request("Generate a new tool.")

    assert request.intent == RequestIntent.INVENT
    assert request.tool_specification is None
    assert request.clarification_requirements


@pytest.mark.asyncio
async def test_invention_validation_approval_and_activation_are_separate(
    persistent_store, monkeypatch, tmp_path
):
    specification = _echo_specification()
    code = "def run(text):\n    return text\n"
    completions = MockCompletions(json.dumps({
        "implementation": code,
        "tests": (
            "from tool import run\n"
            "def test_echo():\n"
            "    assert run(text='hello') == 'hello'\n"
        ),
    }))
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    run_calls = []

    def passed_experiment(source, tests, **kwargs):
        run_calls.append((source, tests, kwargs))
        return SandboxResult(SandboxStatus.PASSED, stdout="TRUSTED_TESTS_PASSED=1")

    monkeypatch.setattr(pipeline, "run_experiment", passed_experiment)
    result = await pipeline.invent_tool(specification, client, "test-model")

    invention_id = specification.invention_id
    assert result["invention"].state == "awaiting_approval"
    assert result["report"].overall_assessment == "passed"
    trusted_source = generate_validation_tests(specification)
    trusted_hash = hashlib.sha256(trusted_source.encode("utf-8")).hexdigest()
    assert result["report"].performance["trusted_test_source_sha256"] == trusted_hash
    assert result["report"].performance["trusted_test_source"] == trusted_source
    assert result["report"].performance["trusted_test_source_provenance"].startswith(
        "Generated by the host-owned contract test factory"
    )
    assert result["approval"].decision == ApprovalDecision.PENDING
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"
    assert len(run_calls) == 1
    assert len(list_approval_queue()) == 1
    assert list_approval_queue()[0].decision == ApprovalDecision.PENDING
    assert fetch_invention(invention_id)["specification"]["original_request_reference"] == (
        specification.original_request_reference
    )
    assert fetch_validation_report(
        invention_id, 1
    )["performance"]["trusted_test_source_sha256"] == trusted_hash
    assert fetch_validation_report(
        invention_id, 1
    )["performance"]["trusted_test_source"] == trusted_source
    assert "echo_text" not in TOOL_REGISTRY
    with pytest.raises(ValueError, match="human approval"):
        activate_invention(invention_id)

    approve(invention_id, "Reviewed")
    assert fetch_invention(invention_id)["state"] == "approved"
    assert "echo_text" not in TOOL_REGISTRY
    monkeypatch.setattr(activation, "available_container_runtime", lambda: None)
    with pytest.raises(ValueError, match="Docker or Podman"):
        activate_invention(invention_id)

    monkeypatch.setattr(activation, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(
        activation,
        "execute_approved_tool",
        lambda source, arguments, *_args, **_kwargs: arguments["text"],
    )
    tool = activate_invention(invention_id)
    assert tool.source == "invention"
    assert tool.executor(text="still sandboxed") == "still sandboxed"
    assert fetch_invention(invention_id)["state"] == "active"

    deactivate_invention(invention_id)
    assert fetch_invention(invention_id)["state"] == "disabled"
    assert TOOL_REGISTRY["echo_text"].enabled is False


def test_submission_persists_pending_and_rejects_duplicates(
    persistent_store
):
    invention_id = "approval-pending"
    _insert_awaiting_approval_invention(invention_id)

    record = submit_for_approval(invention_id, 1)

    assert record.decision == ApprovalDecision.PENDING
    assert fetch_invention(invention_id)["state"] == "awaiting_approval"
    assert fetch_validation_report(invention_id, 1)["overall_assessment"] == "passed"
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"
    assert list_approval_queue() == [record]

    database.initialize_database()

    assert list_approval_queue()[0].decision == ApprovalDecision.PENDING
    with pytest.raises(ValueError, match="already exists"):
        submit_for_approval(invention_id, 1)


@pytest.mark.asyncio
async def test_pipeline_does_not_overwrite_an_existing_pending_invention(
    persistent_store
):
    invention_id = "preserve-existing-invention"
    _insert_awaiting_approval_invention(invention_id)
    submit_for_approval(invention_id, 1)
    specification = _echo_specification()
    specification.invention_id = invention_id
    before = fetch_invention(invention_id)
    report_before = fetch_validation_report(invention_id, 1)

    with pytest.raises(pipeline.InventionWorkflowError, match="already has a record"):
        await pipeline.invent_tool(specification, None, "test-model")

    assert fetch_invention(invention_id) == before
    assert fetch_validation_report(invention_id, 1) == report_before
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"


def _insert_blocked_csv_invention(invention_id: str) -> tuple[dict, str]:
    specification = _csv_profile_specification(invention_id)
    source = (
        "def run(csv_path):\n"
        "    if not csv_path:\n"
        "        return {'error': 'missing path'}\n"
        "    return {'error': str(csv_path)}\n"
    )
    supplementary_tests = (
        "from tool import run\n"
        "def test_supplementary_error_result():\n"
        "    assert run(csv_path='candidate.csv') == "
        "{'error': 'candidate.csv'}\n"
    )
    invention = Invention(
        kind="tool",
        name=specification.tool_name,
        rationale=specification.original_request_reference,
        specification=specification.model_dump(mode="json"),
        implementation=source,
        tests=supplementary_tests,
        state="validation_blocked",
        version=1,
        invention_id=invention_id,
    )
    insert_invention(invention)
    failed_report = validate_invention(
        invention_id,
        1,
        source,
        {"passed": False, "status": "blocked"},
        [],
    )
    insert_validation_report(failed_report)
    return fetch_invention(invention_id, 1), source


def test_existing_csv_artifact_is_revalidated_without_regeneration_and_queued_on_pass(
    persistent_store, monkeypatch
):
    invention_id = "csv-profile-revalidate-pass"
    before, source = _insert_blocked_csv_invention(invention_id)
    set_invention_state(invention_id, "awaiting_approval", version=1)
    initial_report = validate_invention(
        invention_id, 1, source, {"passed": True}, []
    )
    insert_validation_report(initial_report)
    initial_approval = submit_for_approval(invention_id, 1)
    before = fetch_invention(invention_id, 1)
    calls = []

    def passed_experiment(test_source, supplementary_tests, **kwargs):
        calls.append((test_source, supplementary_tests, kwargs))
        return SandboxResult(
            SandboxStatus.PASSED,
            stdout="TRUSTED_TESTS_PASSED=6",
            exit_code=0,
        )

    monkeypatch.setattr(pipeline, "run_experiment", passed_experiment)
    monkeypatch.setattr(
        pipeline,
        "generate_tool_artifacts",
        lambda *_args, **_kwargs: pytest.fail("validation must not regenerate code"),
    )

    result = pipeline.validate_existing_invention(invention_id)

    after = fetch_invention(invention_id, 1)
    latest_report = fetch_validation_report(invention_id, 1)
    assert result["report"].overall_assessment == "passed"
    assert result["approval"].decision == ApprovalDecision.PENDING
    assert result["invention"]["state"] == "awaiting_approval"
    assert after["version"] == before["version"] == 1
    assert after["implementation"] == before["implementation"] == source
    assert after["artifact_sha256"] == before["artifact_sha256"]
    assert latest_report["source_sha256"] == before["artifact_sha256"]
    assert latest_report["overall_assessment"] == "passed"
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"
    assert fetch_latest_approval(invention_id, 1)["decision_id"] == (
        initial_approval.decision_id
    )
    assert calls[0][0] == source
    assert calls[0][1] == before["tests"]
    assert calls[0][2]["trusted_tests"].count("def test_") == 6
    assert "pytest" not in calls[0][2]["trusted_tests"]
    assert after["specification"]["outputs"]["oneOf"]
    assert "csv_profile" not in TOOL_REGISTRY
    assert "csv_profile" not in TOOL_REGISTRY


def test_existing_csv_artifact_is_not_queued_when_trusted_tests_fail(
    persistent_store, monkeypatch
):
    invention_id = "csv-profile-revalidate-fail"
    before, source = _insert_blocked_csv_invention(invention_id)
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(
            SandboxStatus.FUNCTIONAL_FAILURE,
            detail="trusted CSV case failed",
            exit_code=20,
        ),
    )

    result = pipeline.validate_existing_invention(invention_id)

    after = fetch_invention(invention_id, 1)
    latest_report = fetch_validation_report(invention_id, 1)
    assert result["approval"] is None
    assert after["state"] == "validation_failed"
    assert after["implementation"] == source
    assert after["artifact_sha256"] == before["artifact_sha256"]
    assert latest_report["overall_assessment"] == "failed"
    assert latest_report["source_sha256"] == before["artifact_sha256"]
    assert fetch_latest_approval(invention_id, 1) is None


def test_revalidation_of_disabled_approved_csv_requires_a_new_human_decision(
    persistent_store, monkeypatch
):
    invention_id = "csv-profile-approved-revalidation"
    before, source = _insert_blocked_csv_invention(invention_id)
    set_invention_state(invention_id, "awaiting_approval", version=1)
    passing_report = validate_invention(
        invention_id, 1, source, {"passed": True}, []
    )
    insert_validation_report(passing_report)
    submit_for_approval(invention_id, 1)
    prior_approval = approve(invention_id, "Reviewed the original contract.")
    set_invention_state(invention_id, "disabled", version=1)
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(
            SandboxStatus.PASSED,
            stdout="TRUSTED_TESTS_PASSED=6\nGENERATED_TESTS_PASSED=3",
            exit_code=0,
        ),
    )

    result = pipeline.validate_existing_invention(invention_id)

    assert result["report"].overall_assessment == "passed"
    assert result["invention"]["state"] == "awaiting_approval"
    assert result["invention"]["artifact_sha256"] == before["artifact_sha256"]
    assert result["invention"]["implementation"] == source
    assert result["approval"].decision == ApprovalDecision.PENDING
    assert result["approval"].decision_id != prior_approval.decision_id
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"
    assert [item.decision for item in list_approval_queue()] == [
        ApprovalDecision.PENDING,
    ]
    assert "csv_profile" not in TOOL_REGISTRY


def test_modification_request_requires_explicit_review_and_closes_pending_item(
    persistent_store
):
    invention_id = "approval-modifications"
    _insert_awaiting_approval_invention(invention_id)
    pending = submit_for_approval(invention_id, 1)
    assert pending.decision == ApprovalDecision.PENDING

    with pytest.raises(ValueError, match="reason is required"):
        request_modifications(invention_id, "")
    decision = request_modifications(invention_id, "Clarify the error handling.")

    assert decision.decision == ApprovalDecision.MODIFICATION_REQUESTED
    assert fetch_latest_approval(invention_id, 1)["decision"] == "modification_requested"
    assert fetch_invention(invention_id)["state"] == "modification_requested"
    assert list_approval_queue() == []
    with pytest.raises(ValueError, match="not awaiting human approval"):
        approve(invention_id)
    database.initialize_database()
    assert fetch_latest_approval(invention_id, 1)["decision"] == "modification_requested"


def test_rejection_is_persisted_and_cannot_be_reversed(
    persistent_store
):
    invention_id = "approval-rejected"
    _insert_awaiting_approval_invention(invention_id)
    submit_for_approval(invention_id, 1)

    decision = reject(invention_id, "Does not meet requirements.")

    assert decision.decision == ApprovalDecision.REJECTED
    assert fetch_latest_approval(invention_id, 1)["decision"] == "rejected"
    assert fetch_invention(invention_id)["state"] == "rejected"
    assert list_approval_queue() == []
    with pytest.raises(ValueError, match="not awaiting human approval"):
        approve(invention_id)
    with pytest.raises(ValueError, match="not awaiting human approval"):
        reject(invention_id)


def test_approval_is_persisted_and_duplicate_review_is_rejected(
    persistent_store
):
    invention_id = "approval-approved"
    _insert_awaiting_approval_invention(invention_id)
    submit_for_approval(invention_id, 1)

    decision = approve(invention_id, "Validated and approved.")

    assert decision.decision == ApprovalDecision.APPROVED
    assert fetch_latest_approval(invention_id, 1)["decision"] == "approved"
    assert fetch_invention(invention_id)["state"] == "approved"
    assert list_approval_queue() == []
    with pytest.raises(ValueError, match="not awaiting human approval"):
        approve(invention_id)


def test_legacy_automatic_modification_status_migrates_to_pending(
    persistent_store
):
    from agent_harness.storage.database import get_connection

    invention_id = "approval-legacy"
    _insert_awaiting_approval_invention(invention_id)
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO approval_decisions
               (decision_id, invention_id, version, decision, reason, approver, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                "legacy-approval",
                invention_id,
                1,
                "modification_requested",
                "Awaiting human review",
                "human",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        invention_before = connection.execute(
            "SELECT * FROM inventions WHERE invention_id = ?", (invention_id,)
        ).fetchone()
        report_before = connection.execute(
            "SELECT * FROM validation_reports WHERE invention_id = ?",
            (invention_id,),
        ).fetchone()

    database.initialize_database()

    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"
    with get_connection() as connection:
        assert connection.execute(
            "SELECT * FROM inventions WHERE invention_id = ?", (invention_id,)
        ).fetchone() == invention_before
        assert connection.execute(
            "SELECT * FROM validation_reports WHERE invention_id = ?",
            (invention_id,),
        ).fetchone() == report_before
        assert connection.execute(
            """SELECT decision_id, decision FROM approval_decisions
               WHERE decision_id = 'legacy-approval'"""
        ).fetchone() == ("legacy-approval", "pending")

    database.initialize_database()
    assert fetch_latest_approval(invention_id, 1)["decision"] == "pending"


def test_activation_requires_passing_report_and_explicit_approval(
    persistent_store, monkeypatch
):
    invention_id = "approval-activation-gate"
    _insert_awaiting_approval_invention(invention_id)
    submit_for_approval(invention_id, 1)

    with pytest.raises(ValueError, match="explicit human approval"):
        activate_invention(invention_id)

    approve(invention_id)
    monkeypatch.setattr(activation, "available_container_runtime", lambda: None)
    with pytest.raises(ValueError, match="Stored invention specification is invalid"):
        activate_invention(invention_id)


def test_approved_png_activation_uses_persisted_scoped_permissions(
    persistent_store, monkeypatch
):
    invention_id = "approved-png-scoped-paths"
    specification = _png_specification()
    _insert_validated_png_invention(invention_id, specification)
    submit_for_approval(invention_id, 1)
    approve(invention_id)
    database.initialize_database()
    monkeypatch.setattr(activation, "available_container_runtime", lambda: "/fake/docker")

    tool = activate_invention(invention_id)

    persisted = fetch_invention(invention_id)
    assert persisted["version"] == 1
    assert persisted["state"] == "active"
    assert persisted["specification"]["permissions"] == []
    assert path_access_for_schema(persisted["specification"]["inputs"]) == {
        "source_path": "read",
        "destination_path": "write",
    }
    assert tool.permissions == []
    assert tool.dependencies == []
    assert tool.runtime_dependencies == ["Pillow==13.0.0"]
    assert tool.version == 1
    assert tool.artifact_sha256 == hashlib.sha256(
        persisted["implementation"].encode("utf-8")
    ).hexdigest()
    matched = match_capabilities(["Convert the PNG to grayscale"])
    assert matched["Convert the PNG to grayscale"].selected.name == "png_to_grayscale"
    assert matched["Convert the PNG to grayscale"].status == "available"


def test_fetch_url_requirement_matches_registered_fetch_tool(persistent_store):
    register_tool(Tool(
        name="fetch",
        description="Fetches a URL from the internet and extracts contents as markdown.",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
            "additionalProperties": False,
        },
        source="mcp:fetch",
        executor=lambda url: url,
    ))

    match = match_capabilities(
        ["fetch the webpage https://dsu.edu.in"]
    )["fetch the webpage https://dsu.edu.in"]

    assert match.selected is not None
    assert match.selected.name == "fetch"
    assert match.selected.status == "available"


def test_approved_png_with_mismatched_path_permissions_cannot_activate(
    persistent_store
):
    invention_id = "approved-png-mismatched-paths"
    specification = _png_specification(
        source_access="write",
        destination_access="read",
    )
    _insert_validated_png_invention(invention_id, specification)
    submit_for_approval(invention_id, 1)
    approve(invention_id)

    with pytest.raises(ValueError, match="source_path read and destination_path write"):
        activate_invention(invention_id)

    assert fetch_latest_approval(invention_id, 1)["decision"] == "approved"
    assert fetch_invention(invention_id)["state"] == "approved"
    assert "png_to_grayscale" not in TOOL_REGISTRY


def test_png_activation_rejects_unapproved_persisted_invention(persistent_store):
    invention_id = "pending-png-invention"
    _insert_validated_png_invention(invention_id)
    submit_for_approval(invention_id, 1)

    with pytest.raises(ValueError, match="explicit human approval"):
        activate_invention(invention_id)

    assert fetch_invention(invention_id)["state"] == "awaiting_approval"
    assert "png_to_grayscale" not in TOOL_REGISTRY


def test_activation_switches_to_validated_registered_invention_version(
    persistent_store, monkeypatch
):
    invention_id = "stale-registered-png"
    invention = {
        "invention_id": invention_id,
        "name": "png_to_grayscale",
        "version": 2,
        "implementation": "approved v2",
    }
    stale_tool = Tool(
        name="png_to_grayscale",
        description="Old PNG implementation.",
        parameters={},
        source="invention",
        executor=lambda: None,
        version=1,
        enabled=False,
        tags=["generated", invention_id],
        artifact_sha256="old-artifact-hash",
    )
    new_tool = Tool(
        name="png_to_grayscale",
        description="Validated PNG implementation.",
        parameters={},
        source="invention",
        executor=lambda: None,
        version=2,
        tags=["generated", invention_id],
        artifact_sha256=hashlib.sha256(
            invention["implementation"].encode("utf-8")
        ).hexdigest(),
    )
    register_tool(stale_tool)
    approved_versions = []
    switched_versions = []
    monkeypatch.setattr(
        activation,
        "_tool_for",
        lambda value: new_tool,
    )
    monkeypatch.setattr(
        activation,
        "activate_invention_version",
        lambda current_id, version: switched_versions.append((current_id, version)),
    )

    monkeypatch.setattr(
        activation,
        "_require_approved",
        lambda current_id, version=None: (
            approved_versions.append((current_id, version)) or invention
        ),
    )
    activated = activate_invention(invention_id)

    assert activated is new_tool
    assert TOOL_REGISTRY["png_to_grayscale"] is new_tool
    assert approved_versions == [(invention_id, None)]
    assert switched_versions == [(invention_id, 2)]


def test_active_registry_reload_rejects_mismatched_artifact_hash(
    persistent_store, monkeypatch
):
    invention_id = "active-registry-hash-mismatch"
    invention = {
        "invention_id": invention_id,
        "name": "png_to_grayscale",
        "version": 2,
        "implementation": "def run():\n    return 'persisted v2'\n",
        "artifact_sha256": hashlib.sha256(
            b"def run():\n    return 'persisted v2'\n"
        ).hexdigest(),
    }
    registered_tool = Tool(
        name="png_to_grayscale",
        description="Different implementation at the same version.",
        parameters={},
        source="invention",
        executor=lambda: None,
        version=2,
        tags=["generated", invention_id],
        artifact_sha256="different-artifact-hash",
    )
    register_tool(registered_tool)
    monkeypatch.setattr(
        activation, "list_active_inventions", lambda: [invention]
    )
    artifact_sha256 = hashlib.sha256(
        invention["implementation"].encode("utf-8")
    ).hexdigest()
    monkeypatch.setattr(
        activation,
        "fetch_validation_report",
        lambda *_args: {
            "overall_assessment": "passed",
            "test_results": {"passed": True},
            "security_results": {"findings": []},
            "source_sha256": artifact_sha256,
        },
    )
    monkeypatch.setattr(
        activation,
        "fetch_latest_approval",
        lambda *_args: {"decision": "approved"},
    )

    with pytest.raises(ValueError, match="differs from the persisted version"):
        activation.load_active_inventions()

    assert TOOL_REGISTRY["png_to_grayscale"] is registered_tool


def test_generic_contract_tests_call_run_with_explicit_input_keywords():
    specification = _echo_specification()
    tests = generate_validation_tests(specification)

    validate_generated_artifacts(
        "def run(*, text):\n    return text\n",
        tests,
        specification,
    )


def test_generic_file_contract_uses_relative_fixture_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    specification = ToolSpecification(
        tool_name="summarize_log",
        description="Summarize a plain-text log file.",
        purpose="Count log entries.",
        inputs={
            "type": "object",
            "description": "Path to the log file.",
            "properties": {
                "log_path": {
                    "type": "string",
                    "description": "Workspace-relative log path.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
            },
            "required": ["log_path"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "Read log content.",
            "properties": {
                "result": {
                    "type": "string",
                    "description": "Log content.",
                },
            },
            "required": ["result"],
            "additionalProperties": False,
        },
        functional_requirements=["Read the selected log file."],
        validation_requirements=["Return the log content."],
        error_handling_requirements=["Reject missing log files."],
        test_cases=[{
            "category": "normal",
            "inputs": {"log_path": "normal.log"},
            "files": {"normal.log": "[INFO] Started\n"},
            "expected_output": {"result": "[INFO] Started\n"},
        }],
        original_request_reference="Read a workspace log file.",
    )
    tests = generate_validation_tests(specification)
    assert tests is not None
    tests = tests.replace("/work/data", str(tmp_path))

    def read_log(*, log_path):
        assert not Path(log_path).is_absolute()
        return {"result": (tmp_path / log_path).read_text(encoding="utf-8")}

    module = ModuleType("tool")
    module.run = read_log
    monkeypatch.setitem(sys.modules, "tool", module)
    namespace = {}
    exec(tests, namespace)
    namespace["test_specified_cases"]()


def test_path_inputs_must_be_required():
    specification = _csv_profile_specification()
    invalid = specification.model_dump(mode="json")
    invalid["inputs"]["required"] = []

    with pytest.raises(ValidationError, match="path properties must be required"):
        ToolSpecification.model_validate(invalid)


def test_generic_contract_tests_support_json_booleans_and_nullable_output(
    monkeypatch,
):
    specification_data = _echo_specification().model_dump(mode="json")
    specification_data["outputs"] = {
        "type": "object",
        "description": "A result with a status and optional message.",
        "properties": {
            "ok": {"type": "boolean", "description": "Whether the operation succeeded."},
            "message": {"type": ["string", "null"], "description": "Optional message."},
        },
        "required": ["ok", "message"],
        "additionalProperties": False,
    }
    specification_data["test_cases"] = [{
        "category": "normal",
        "inputs": {"text": "hello"},
        "expected_output": {"ok": True, "message": None},
    }]
    specification = ToolSpecification.model_validate(specification_data)
    test_module = ModuleType("tool")
    test_module.run = lambda *, text: {"ok": text == "hello", "message": None}
    monkeypatch.setitem(sys.modules, "tool", test_module)
    namespace = {}

    exec(generate_validation_tests(specification), namespace)
    namespace["test_specified_cases"]()


def test_v2_png_improvement_validates_approves_and_executes_in_sandbox(
    persistent_store, monkeypatch, tmp_path
):
    runtime = available_container_runtime()
    if runtime is None:
        pytest.skip("Docker or Podman is not installed.")
    try:
        runtime_info = subprocess.run(
            [runtime, "info"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("Docker or Podman daemon is unavailable.")
    if runtime_info.returncode != 0:
        pytest.skip("Docker or Podman daemon is unavailable.")

    from PIL import Image

    invention_id = "d76813f0-943f-4b8b-801e-f4900e62c247"
    fixture_path = Path(__file__).parent / "fixtures" / "png_to_grayscale_v3.py"
    source = fixture_path.read_text(encoding="utf-8")
    v1_source = (
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "WORKSPACE_ROOT = Path('/work/data')\n"
        "def run(*, source_path, destination_path):\n"
        "    with Image.open(source_path) as image:\n"
        "        image.convert('L').save(destination_path, format='PNG')\n"
        "    return {'output_path': destination_path}\n"
    )
    _insert_validated_png_invention(invention_id, implementation=v1_source)
    submit_for_approval(invention_id, 1)
    approve(invention_id)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(activation, "WORKSPACE", workspace)
    monkeypatch.setattr(
        activation, "available_container_runtime", lambda: "/fake/docker"
    )
    tool_v1 = activate_invention(invention_id, version=1)
    v1_hash = hashlib.sha256(v1_source.encode("utf-8")).hexdigest()
    assert tool_v1.version == 1
    assert tool_v1.artifact_sha256 == v1_hash

    rounding_image = Image.new("RGB", (1, 1), (255, 233, 206))
    rounding_bytes = BytesIO()
    rounding_image.save(rounding_bytes, format="PNG")
    rounding_fixture = rounding_bytes.getvalue()
    revised_specification = _png_specification().model_dump(mode="json")
    revised_specification["description"] = "Convert PNG images to grayscale."
    improvement = pipeline.create_versioned_improvement(
        invention_id,
        source,
        "Preserve alpha channels while producing grayscale PNG output.",
        revised_specification=revised_specification,
        additional_validation_tests='''from pathlib import Path
from PIL import Image
from tool import run

def test_additional_rounding_boundary_fixture():
    source = Path("/work/data/rounding.png")
    destination = Path("/work/data/rounding-output.png")
    before = source.read_bytes()
    run(source_path=str(source), destination_path=str(destination))
    with Image.open(destination) as output:
        output.load()
        assert output.format == "PNG"
        assert output.mode == "L"
        assert output.size == (1, 1)
        assert output.getpixel((0, 0)) == 237
    assert source.read_bytes() == before
''',
        validation_files={"rounding.png": rounding_fixture},
    )
    assert improvement["sandbox"].status == SandboxStatus.PASSED
    assert improvement["report"].overall_assessment == "passed"
    assert improvement["report"].source_sha256 == hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()
    assert improvement["invention"]["version"] == 2
    assert improvement["invention"]["parent_version"] == 1
    assert improvement["invention"]["improvement_reason"]
    assert improvement["invention"]["specification"]["description"] == (
        "Convert PNG images to grayscale."
    )
    assert improvement["approval"].decision == ApprovalDecision.PENDING
    assert improvement["report"].performance["additional_validation"]["status"] == "passed"
    assert improvement["report"].performance["additional_validation"][
        "workspace_files_sha256"
    ]["rounding.png"] == hashlib.sha256(rounding_fixture).hexdigest()
    assert fetch_invention(invention_id)["version"] == 1
    assert fetch_invention(invention_id)["state"] == "active"
    assert fetch_invention(invention_id, 1)["implementation"] == v1_source
    assert fetch_invention(invention_id, 2)["implementation"] == source
    assert TOOL_REGISTRY["png_to_grayscale"] is tool_v1


    approve(
        invention_id,
        "Approved tested PNG transparency improvement.",
        version=2,
    )
    assert fetch_invention(invention_id)["version"] == 1
    assert fetch_invention(invention_id)["state"] == "active"
    tool = activate_invention(invention_id, version=2)
    assert tool.runtime_dependencies == ["Pillow==13.0.0"]
    assert tool.version == 2
    assert tool.artifact_sha256 == hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()
    match = match_capabilities(["Convert the PNG to grayscale"])
    assert match["Convert the PNG to grayscale"].selected.name == "png_to_grayscale"
    assert match["Convert the PNG to grayscale"].status == "available"

    image = Image.new("RGBA", (3, 2))
    pixels = [
        (200, 100, 50, 0), (255, 0, 0, 1), (0, 255, 0, 64),
        (0, 0, 255, 128), (20, 40, 60, 200), (240, 180, 90, 255),
    ]
    image.putdata(pixels)
    source_path = workspace / "source.png"
    destination_path = workspace / "grayscale.png"
    image.save(source_path, format="PNG")
    source_bytes = source_path.read_bytes()

    result = json.loads(tool.executor(
        source_path=str(source_path),
        destination_path=str(destination_path),
    ))
    assert result["output_path"].endswith("/work/data/grayscale.png")
    assert source_path.read_bytes() == source_bytes
    with Image.open(destination_path) as output:
        output.load()
        assert output.format == "PNG"
        assert output.mode == "LA"
        assert output.size == (3, 2)
        assert list(output.getchannel("A").get_flattened_data()) == [
            alpha for _, _, _, alpha in pixels
        ]
        assert fetch_invention(invention_id)["state"] == "active"
        assert fetch_invention(invention_id)["version"] == 2
        assert fetch_invention(invention_id, 1)["state"] == "disabled"
        assert fetch_invention(invention_id, 2)["state"] == "active"
        assert fetch_latest_approval(invention_id, 2)["decision"] == "approved"

        rollback_tool = activate_invention(invention_id, version=1)
        assert rollback_tool.version == 1
        assert rollback_tool.artifact_sha256 == v1_hash
        assert TOOL_REGISTRY["png_to_grayscale"] is rollback_tool
        assert fetch_invention(invention_id)["version"] == 1
        assert fetch_invention(invention_id)["state"] == "active"
        assert fetch_invention(invention_id, 2)["state"] == "disabled"


def test_versioned_improvement_persists_revised_specification_for_approval(
    persistent_store, monkeypatch
):
    invention_id = "versioned-contract-improvement"
    source = (
        Path(__file__).parent / "fixtures" / "png_to_grayscale_v3.py"
    ).read_text(encoding="utf-8")
    _insert_validated_png_invention(invention_id)
    submit_for_approval(invention_id, 1)
    approve(invention_id, 1)
    monkeypatch.setattr(activation, "available_container_runtime", lambda: "/fake/docker")
    activate_invention(invention_id, version=1)
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(
            SandboxStatus.PASSED,
            stdout="TRUSTED_TESTS_PASSED=4",
            exit_code=0,
        ),
    )
    revised_specification = _png_specification().model_dump(mode="json")
    revised_specification["description"] = "Convert PNG images to grayscale."

    improvement = pipeline.create_versioned_improvement(
        invention_id,
        source,
        "Clarify the public contract without replacing the active version.",
        revised_specification=revised_specification,
    )

    assert improvement["report"].overall_assessment == "passed"
    assert improvement["invention"]["version"] == 2
    assert improvement["invention"]["specification"]["description"] == (
        "Convert PNG images to grayscale."
    )
    assert improvement["approval"].decision == ApprovalDecision.PENDING
    assert fetch_invention(invention_id)["version"] == 1
    assert fetch_invention(invention_id)["state"] == "active"


def test_failed_versioned_improvement_is_not_submitted_or_activated(
        persistent_store, monkeypatch
):
        invention_id = "failed-png-improvement"
        _insert_validated_png_invention(invention_id)
        submit_for_approval(invention_id, 1)
        approve(invention_id)
        monkeypatch.setattr(activation, "available_container_runtime", lambda: "/fake/docker")
        activate_invention(invention_id, version=1)

        failed = pipeline.create_versioned_improvement(
            invention_id,
            "import os\n\ndef run(*, source_path, destination_path):\n    return None\n",
            "Attempt a rejected insecure implementation.",
        )

        assert failed["report"].overall_assessment == "failed"
        assert failed["failure_stage"] == "security"
        assert failed["invention"]["state"] == "validation_failed"
        assert fetch_latest_approval(invention_id, 2) is None
        assert fetch_invention(invention_id)["version"] == 1
        assert fetch_invention(invention_id)["state"] == "active"
        assert TOOL_REGISTRY["png_to_grayscale"].version == 1


@pytest.mark.asyncio
async def test_missing_sandbox_blocks_approval_and_activation(
    persistent_store, monkeypatch
):
    specification = _echo_specification()
    code = "def run(text):\n    return text\n"
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=MockCompletions(json.dumps({
            "implementation": code,
            "tests": (
                "from tool import run\n"
                "def test_echo():\n"
                "    assert run(text='hello') == 'hello'\n"
            ),
        })))
    )
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(
            SandboxStatus.UNSUPPORTED,
            detail="No Docker or Podman runtime is available.",
            failure_kind="sandbox_unavailable",
        ),
    )

    result = await pipeline.invent_tool(specification, client, "test-model")

    assert result["invention"].state == "validation_blocked"
    assert result["report"].overall_assessment == "failed"
    assert result["approval"] is None
    assert list_approval_queue() == []
    with pytest.raises(ValueError, match="passing validation"):
        approve(specification.invention_id)


@pytest.mark.asyncio
async def test_generation_failure_is_persisted_and_never_approved(
    persistent_store, monkeypatch
):
    specification = _echo_specification()
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=MockCompletions(json.dumps({"implementation": "def run(text): return text"}))
        )
    )

    with pytest.raises(ToolGenerationError):
        await pipeline.invent_tool(specification, client, "test-model")

    assert fetch_invention(specification.invention_id)["state"] == "generation_failed"
    assert list_approval_queue() == []


@pytest.mark.asyncio
async def test_sandbox_exception_records_stage_and_does_not_submit_approval(
    persistent_store, monkeypatch
):
    specification = _echo_specification()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=MockCompletions(json.dumps({
            "implementation": "def run(text):\n    return text\n",
            "tests": (
                "from tool import run\n"
                "def test_echo():\n"
                "    assert run(text='hello') == 'hello'\n"
            ),
        })))
    )

    def fail_sandbox(*_args, **_kwargs):
        raise RuntimeError("container launch failed")

    monkeypatch.setattr(pipeline, "run_experiment", fail_sandbox)
    result = await pipeline.invent_tool(specification, client, "test-model")

    assert result["failure_stage"] == "sandbox"
    assert result["invention"].state == "validation_failed"
    assert "container launch failed" in result["sandbox"].detail
    assert result["approval"] is None
    assert list_approval_queue() == []


@pytest.mark.asyncio
async def test_agent_routes_explicit_request_through_invention_pipeline(
    persistent_store, monkeypatch
):
    specification = _echo_specification()
    request_text = (
        "Create a reusable capability called `echo_text` that returns text unchanged."
    )
    extraction = specification.model_dump(mode="json")
    completions = MockCompletions(json.dumps(extraction))
    code = "def run(text):\n    return text\n"

    async def create(**kwargs):
        completions.requests.append(kwargs)
        if len(completions.requests) == 1:
            content = json.dumps(extraction)
        else:
            content = json.dumps({
                "implementation": code,
                "tests": (
                    "from tool import run\n"
                    "def test_echo():\n"
                    "    assert run(text='hello') == 'hello'\n"
                ),
            })
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    completions.create = create
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    statuses = []
    monkeypatch.setattr(agent_runtime, "client", client)
    _insert_task_record("invention-task")
    monkeypatch.setattr(agent_runtime, "create_task", lambda _text: "invention-task")
    monkeypatch.setattr(
        agent_runtime, "update_task_status",
        lambda _task, status: statuses.append(status),
    )
    monkeypatch.setattr(agent_runtime, "insert_plan", lambda _plan: None)
    monkeypatch.setattr(agent_runtime, "analyze_capabilities", lambda _text: SimpleNamespace(
        matches={}, gaps=[],
    ))
    monkeypatch.setattr("agent_harness.runtime.orchestrator.record_experience", lambda exp: exp)
    monkeypatch.setattr(
        pipeline,
        "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(SandboxStatus.PASSED),
    )

    answer = await agent_runtime.run_agent(request_text)

    assert "awaiting human approval" in answer
    assert "It is not active" in answer
    assert len(completions.requests) == 2
    assert statuses[-1] == "completed"
    assert "echo_text" not in TOOL_REGISTRY
    persisted = fetch_invention(specification.invention_id)
    assert persisted["rationale"] == request_text


@pytest.mark.asyncio
async def test_agent_does_not_fall_back_to_file_tools_after_groq_specification_failure(
    persistent_store, monkeypatch
):
    request_text = "Create a reusable capability called `csv_profile`."
    error = BadRequestError(
        "malformed tool call",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={"error": {"message": "malformed tool call"}},
    )

    class FailingCompletions:
        calls = 0

        async def create(self, **_kwargs):
            self.calls += 1
            raise error

    completions = FailingCompletions()
    statuses = []
    monkeypatch.setattr(
        agent_runtime, "client",
        SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    monkeypatch.setattr(agent_runtime, "create_task", lambda _text: "csv-task")
    monkeypatch.setattr(
        agent_runtime, "update_task_status",
        lambda _task, status: statuses.append(status),
    )
    monkeypatch.setattr(
        agent_runtime, "analyze_capabilities",
        lambda _text: pytest.fail("A failed specification request must not execute."),
    )

    with pytest.raises(agent_runtime.AgentExecutionError, match="Could not extract"):
        await agent_runtime.run_agent(request_text)

    assert completions.calls == 1
    assert statuses[-1] == "failed"
    assert fetch_invention("csv_profile") is None


def test_persisted_claim_evidence_requires_exact_artifact_hash_and_approval(
    persistent_store,
):
    invention_id = "claim-evidence"
    _insert_awaiting_approval_invention(invention_id)
    submit_for_approval(invention_id, 1)
    invention = fetch_invention(invention_id, 1)

    assert agent_runtime._persisted_lifecycle_state(
        invention_id, 1, invention["implementation"]
    ) == "pending"
    assert agent_runtime._persisted_lifecycle_state(
        invention_id, 1, invention["implementation"] + "# changed"
    ) is None

    approve(invention_id)

    assert agent_runtime._persisted_lifecycle_state(
        invention_id, 1, invention["implementation"]
    ) == "approved"


def test_persisted_claim_check_preserves_png_v3_artifact_and_lifecycle(
    persistent_store,
):
    invention_id = "claim-guard-png-v3"
    _insert_validated_png_invention(invention_id, version=3)
    submit_for_approval(invention_id, 3)
    approve(invention_id, version=3)
    set_invention_state(invention_id, "active", version=3)
    before = fetch_invention(invention_id, 3)

    assert agent_runtime._persisted_lifecycle_state(
        invention_id, 3, before["implementation"]
    ) == "approved"
    assert agent_runtime._persisted_lifecycle_state(
        invention_id, 3, before["implementation"] + "# altered"
    ) is None

    after = fetch_invention(invention_id, 3)
    assert after["version"] == 3
    assert after["state"] == "active"
    assert after["artifact_sha256"] == before["artifact_sha256"]
