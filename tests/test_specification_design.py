import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
import tiktoken
from groq import BadRequestError, RateLimitError

from agent_harness.invention import groq_retry
from agent_harness.experimentation.sandbox import (
    SandboxStatus,
    available_container_runtime,
    run_in_sandbox,
)
from agent_harness.invention.oracle_generator import generate_trusted_oracle
from agent_harness.invention.specification_designer import (
    MAX_SPECIFICATION_COMPLETION_TOKENS,
    MAX_SPECIFICATION_DESIGN_ATTEMPTS,
    SpecificationDesignError,
    generate_specification_design,
)
from agent_harness.invention.specification import _validate_schema
from agent_harness.validation.specification_design import validate_specification_design


def _design() -> dict:
    return {
        "description": "Return sorted unique integer values.",
        "purpose": "Remove duplicates from integer values.",
        "inputs": {
            "type": "object",
            "description": "Integer values to deduplicate.",
            "properties": {
                "values": {
                    "type": "array",
                    "description": "Values to deduplicate.",
                    "items": {"type": "integer"},
                },
            },
            "required": ["values"],
            "additionalProperties": False,
        },
        "outputs": {
            "type": "array",
            "description": "Sorted unique integer values.",
            "items": {"type": "integer"},
        },
        "functional_requirements": ["Return sorted unique values."],
        "validation_requirements": ["Return values in ascending order."],
        "error_handling_requirements": ["Reject values that are not integer lists."],
        "dependencies": [],
        "test_cases": [
            {
                "category": "normal",
                "inputs": {"values": [3, 1, 3]},
                "expected_output": [1, 3],
            },
            {
                "category": "boundary",
                "inputs": {"values": []},
                "expected_output": [],
            },
            {
                "category": "malformed",
                "inputs": {"values": "3,1"},
                "expected_error": "values must be a list",
            },
            {
                "category": "adversarial",
                "inputs": {"values": [-2147483648, 2147483647, -2147483648]},
                "expected_output": [-2147483648, 2147483647],
            },
        ],
    }


def _overlap_operation_contracts() -> tuple[dict, dict]:
    input_contract = {
        "description": "Normalized events to compare for time overlaps.",
        "schema": {
            "type": "object",
            "description": "Inputs for comparing event intervals.",
            "properties": {
                "events": {
                    "type": "array",
                    "description": "Normalized events produced by the prior operation.",
                    "items": {
                        "type": "object",
                        "description": "One normalized event interval.",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "Unique event identifier.",
                            },
                            "start": {
                                "type": "string",
                                "format": "date-time",
                                "description": "UTC start timestamp.",
                            },
                            "end": {
                                "type": "string",
                                "format": "date-time",
                                "description": "UTC end timestamp.",
                            },
                        },
                        "required": ["id", "start", "end"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["events"],
            "additionalProperties": False,
        },
    }
    output_contract = {
        "description": "Conflicting event pairs and their overlap durations.",
        "schema": {
            "type": "object",
            "description": "Overlap results for the assigned operation.",
            "properties": {
                "conflicts": {
                    "type": "array",
                    "description": "Pairs of events with positive-duration overlaps.",
                    "items": {
                        "type": "object",
                        "description": "One overlapping event pair.",
                        "properties": {
                            "event1_id": {
                                "type": "string",
                                "description": "Identifier of the first event.",
                            },
                            "event2_id": {
                                "type": "string",
                                "description": "Identifier of the second event.",
                            },
                            "overlap_seconds": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Overlap duration in seconds.",
                            },
                        },
                        "required": [
                            "event1_id",
                            "event2_id",
                            "overlap_seconds",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["conflicts"],
            "additionalProperties": False,
        },
    }
    return input_contract, output_contract


def test_schema_validation_checks_nested_item_property_descriptions():
    schema = {
        "type": "object",
        "description": "Input records.",
        "properties": {
            "records": {
                "type": "array",
                "description": "Records to inspect.",
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                        },
                    },
                },
            },
        },
        "required": ["records"],
        "additionalProperties": False,
    }

    with pytest.raises(
        ValueError,
        match=(
            r"inputs\.properties\.records\.items\.items\.properties\."
            r"name\.description"
        ),
    ):
        _validate_schema(schema, "inputs")


def _overlap_design() -> dict:
    inputs = {
        "type": "object",
        "description": "Normalized events to compare.",
        "properties": {
            "events": {
                "type": "array",
                "description": "Normalized event intervals.",
                "items": {
                    "type": "object",
                    "description": "One event interval.",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Event identifier.",
                        },
                        "start": {
                            "type": "string",
                            "format": "date-time",
                            "description": "UTC start timestamp.",
                        },
                        "end": {
                            "type": "string",
                            "format": "date-time",
                            "description": "UTC end timestamp.",
                        },
                    },
                    "required": ["id", "start", "end"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["events"],
        "additionalProperties": False,
    }
    outputs = {
        "type": "object",
        "description": "Conflicting event pairs only.",
        "properties": {
            "conflicts": {
                "type": "array",
                "description": "Pairs of events with positive-duration overlaps.",
                "items": {
                    "type": "object",
                    "description": "One overlapping event pair.",
                    "properties": {
                        "event1_id": {
                            "type": "string",
                            "description": "Identifier of the first event.",
                        },
                        "event2_id": {
                            "type": "string",
                            "description": "Identifier of the second event.",
                        },
                        "overlap_seconds": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Overlap duration in seconds.",
                        },
                    },
                    "required": [
                        "event1_id",
                        "event2_id",
                        "overlap_seconds",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["conflicts"],
        "additionalProperties": False,
    }
    return {
        "description": "Identify overlapping event intervals.",
        "purpose": "Return every pair of overlapping events and its overlap duration.",
        "inputs": inputs,
        "outputs": outputs,
        "functional_requirements": [
            "Identify every pair of event intervals that overlap.",
            "Calculate each overlap duration in seconds.",
        ],
        "validation_requirements": [
            "Return one conflict record for every overlapping pair.",
            "Exclude intervals that do not overlap.",
        ],
        "error_handling_requirements": [
            "Reject a missing events input.",
        ],
        "dependencies": [],
        "test_cases": [
            {
                "category": "normal",
                "inputs": {"events": [
                    {
                        "id": "a",
                        "start": "2026-01-01T09:00:00Z",
                        "end": "2026-01-01T10:00:00Z",
                    },
                    {
                        "id": "b",
                        "start": "2026-01-01T09:30:00Z",
                        "end": "2026-01-01T10:30:00Z",
                    },
                ]},
                "expected_output": {
                    "conflicts": [{
                        "event1_id": "a",
                        "event2_id": "b",
                        "overlap_seconds": 1800,
                    }],
                },
            },
            {
                "category": "boundary",
                "inputs": {"events": [
                    {
                        "id": "a",
                        "start": "2026-01-01T09:00:00Z",
                        "end": "2026-01-01T10:00:00Z",
                    },
                    {
                        "id": "b",
                        "start": "2026-01-01T10:00:00Z",
                        "end": "2026-01-01T11:00:00Z",
                    },
                ]},
                "expected_output": {"conflicts": []},
            },
            {
                "category": "malformed",
                "inputs": {},
                "expected_error": "events",
            },
            {
                "category": "adversarial",
                "inputs": {"events": [
                    {
                        "id": "long",
                        "start": "2026-01-01T00:00:00Z",
                        "end": "2026-01-02T00:00:00Z",
                    },
                    {
                        "id": "inside",
                        "start": "2026-01-01T12:00:00Z",
                        "end": "2026-01-01T13:00:00Z",
                    },
                ]},
                "expected_output": {
                    "conflicts": [{
                        "event1_id": "long",
                        "event2_id": "inside",
                        "overlap_seconds": 3600,
                    }],
                },
            },
        ],
    }


def _validated_design(generated=None):
    return validate_specification_design(
        generated or _design(),
        invention_id="test-invention",
        version=1,
        tool_name="deduplicate_values",
        objective="Deduplicate integer values.",
        dependency_refs=[],
    )


def test_specification_validator_requires_every_case_category():
    incomplete = _design()
    incomplete["test_cases"].pop()

    with pytest.raises(
        SpecificationDesignError,
        match="missing_categories:adversarial",
    ) as caught:
        _validated_design(incomplete)

    assert caught.value.invalid_fields == ("missing_categories:adversarial",)


def test_log_fixture_rejects_miscalculated_level_counts():
    design = _design()
    design["inputs"] = {
        "type": "object",
        "description": "Path to a log file.",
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
    }
    count_properties = {
        level: {"type": "integer", "description": f"{level} line count."}
        for level in ("INFO", "WARN", "ERROR")
    }
    design["outputs"] = {
        "type": "object",
        "description": "Log summary.",
        "properties": {
            "counts": {
                "type": "object",
                "description": "Counts by level.",
                "properties": count_properties,
                "required": list(count_properties),
                "additionalProperties": False,
            },
            "top_errors": {
                "type": "array",
                "description": "Most frequent errors.",
                "items": {"type": "string", "description": "Error message."},
                "maxItems": 5,
            },
        },
        "required": ["counts", "top_errors"],
        "additionalProperties": False,
    }
    design["test_cases"] = [
        {
            "category": "normal",
            "inputs": {"log_path": "normal.log"},
            "files": {
                "normal.log": (
                    "[INFO] Started\n[ERROR] Failed\n[ERROR] Failed\n"
                ),
            },
            "expected_output": {
                "counts": {"INFO": 1, "WARN": 0, "ERROR": 1},
                "top_errors": ["Failed"],
            },
        },
        {
            "category": "boundary",
            "inputs": {"log_path": "empty.log"},
            "files": {"empty.log": ""},
            "expected_output": {
                "counts": {"INFO": 0, "WARN": 0, "ERROR": 0},
                "top_errors": [],
            },
        },
        {
            "category": "malformed",
            "inputs": {},
            "expected_error": "log_path",
        },
        {
            "category": "adversarial",
            "inputs": {"log_path": "warnings.log"},
            "files": {"warnings.log": "[WARN] Disk space low\n"},
            "expected_output": {
                "counts": {"INFO": 0, "WARN": 1, "ERROR": 0},
                "top_errors": [],
            },
        },
    ]

    with pytest.raises(
        SpecificationDesignError,
        match="log_level_counts_mismatch:ERROR",
    ) as caught:
        _validated_design(design)

    assert "test_cases[0].log_level_counts_mismatch:ERROR" in (
        caught.value.invalid_fields
    )


def test_specification_validator_rejects_schema_contradictions():
    contradictory = _design()
    contradictory["test_cases"].append({
        "category": "boundary",
        "inputs": {"values": [3, 1, 3]},
        "expected_output": [3, 1, 3],
    })

    with pytest.raises(SpecificationDesignError, match="contradictory_expectation"):
        _validated_design(contradictory)


def test_specification_validator_requires_malformed_inputs_to_violate_schema():
    invalid = _design()
    invalid["test_cases"][2]["inputs"] = {"values": [3, 1]}

    with pytest.raises(SpecificationDesignError, match="malformed_inputs") as caught:
        _validated_design(invalid)

    assert caught.value.invalid_fields == ("test_cases[2].malformed_inputs",)


def test_specification_validator_rejects_incompatible_runtime_dependencies():
    incompatible = _design()
    incompatible["dependencies"] = ["unreviewed-package>=1"]

    with pytest.raises(SpecificationDesignError, match="unsupported sandbox dependencies"):
        _validated_design(incompatible)


def test_specification_validator_requires_safe_fixtures_for_read_path_cases():
    design = _design()
    design["inputs"] = {
        "type": "object",
        "description": "Path to a text file.",
        "properties": {
            "source_path": {
                "type": "string",
                "description": "Input file path.",
                "format": "path",
                "x-lacuna-path-access": "read",
            },
        },
        "required": ["source_path"],
        "additionalProperties": False,
    }
    design["test_cases"] = [
        {
            "category": "normal",
            "inputs": {"source_path": "fixtures/normal.txt"},
            "files": {"fixtures/normal.txt": "normal"},
            "expected_output": [1],
        },
        {
            "category": "boundary",
            "inputs": {"source_path": "empty.txt"},
            "files": {"empty.txt": ""},
            "expected_output": [],
        },
        {
            "category": "malformed",
            "inputs": {},
            "expected_error": "source_path",
        },
        {
            "category": "adversarial",
            "inputs": {"source_path": "large.txt"},
            "files": {"large.txt": "edge"},
            "expected_output": [2],
        },
    ]

    _validated_design(design)

    missing_fixture = _design_from_path(design)
    missing_fixture["test_cases"][0].pop("files")
    with pytest.raises(
        SpecificationDesignError,
        match="missing_read_file_fixture:source_path",
    ):
        _validated_design(missing_fixture)

    unsafe_fixture = _design_from_path(design)
    unsafe_fixture["test_cases"][0]["files"] = {"../outside.txt": "no"}
    with pytest.raises(SpecificationDesignError, match=r"test_cases\[0\]\.files"):
        _validated_design(unsafe_fixture)

    invalid_binary_fixture = _design_from_path(design)
    invalid_binary_fixture["test_cases"][0]["files"] = {
        "fixtures/normal.txt": {"encoding": "base64", "content": "not-base64"},
    }
    with pytest.raises(SpecificationDesignError, match=r"test_cases\[0\]\.files"):
        _validated_design(invalid_binary_fixture)

    undeclared_path = _design_from_path(design)
    undeclared_path["inputs"]["properties"]["source_path"].pop("format")
    undeclared_path["inputs"]["properties"]["source_path"].pop(
        "x-lacuna-path-access"
    )
    with pytest.raises(
        SpecificationDesignError,
        match="fixture_input_not_declared_path:source_path",
    ):
        _validated_design(undeclared_path)


def _design_from_path(design):
    return {
        **design,
        "inputs": design["inputs"],
        "outputs": design["outputs"],
        "test_cases": [dict(case) for case in design["test_cases"]],
    }


def test_oracle_is_compiled_from_cases_without_implementation_source():
    specification, validation = _validated_design()
    oracle, provenance = generate_trusted_oracle(specification)

    assert validation["status"] == "passed"
    assert provenance["component"] == "host_structured_case_oracle_compiler"
    assert "from tool import run" in oracle
    assert "def run(" not in oracle
    for category in ("normal", "boundary", "malformed", "adversarial"):
        assert f"def test_{category}_" in oracle


@pytest.mark.asyncio
async def test_specification_generation_is_a_separate_structured_call():
    generated = _design()
    generated["inputs"] = json.dumps(generated["inputs"])
    generated["outputs"] = json.dumps(generated["outputs"])
    generated["test_cases"] = json.dumps(generated["test_cases"])

    class Completions:
        def __init__(self):
            self.request = None

        async def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(generated)),
            )])

    completions = Completions()
    result, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [{"kind": "capability", "id": "integer_reader"}],
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        ),
        model="openai/gpt-oss-120b",
    )

    prompt = completions.request["messages"][1]["content"]
    response_format = completions.request["response_format"]
    assert result["tool_name"] == "deduplicate_values"
    assert result["original_request_reference"] == "Deduplicate integer values."
    assert "Do not write Python code, tests, or an oracle." in prompt
    assert "integer_reader" in prompt
    assert "prefer one compact representative case per category" in prompt
    assert "calculate the exact result from its inputs" in prompt
    assert "use that parameter name because Python may raise" in prompt
    assert provenance["component"] == "model_specification_designer"
    assert provenance["prompt_sha256"]
    assert provenance["response_sha256"]
    assert provenance["attempt_count"] == 1
    assert provenance["attempt_history"][0]["validation_outcome"] == "passed"
    assert response_format == {"type": "json_object"}
    assert (
        completions.request["max_completion_tokens"]
        == MAX_SPECIFICATION_COMPLETION_TOKENS
    )
    assert '"inputs": {"type": "object"}' in prompt
    assert '"outputs": {"type": "object"}' in prompt
    assert '"test_cases": {"type": "array"}' in prompt
    assert isinstance(result["inputs"], dict)
    assert isinstance(result["outputs"], dict)
    assert isinstance(result["test_cases"], list)


@pytest.mark.asyncio
async def test_specification_generation_repairs_missing_schema_fields():
    incomplete = _design()
    incomplete.pop("inputs")
    incomplete.pop("outputs")

    class Completions:
        def __init__(self):
            self.responses = iter([incomplete, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(next(self.responses))),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    assert len(completions.requests) == 2
    assert "Missing or invalid fields: inputs, outputs" in repair
    assert "`inputs` must be a JSON Schema object" in repair
    assert '"additionalProperties":false' in repair
    assert "`outputs` must be a JSON Schema object" in repair
    assert "schema root must have a non-empty `description`" in repair
    assert "test values only inside `test_cases`" in repair
    assert "Response envelope JSON Schema" in (
        completions.requests[0]["messages"][1]["content"]
    )
    retry_messages = completions.requests[1]["messages"]
    assert [message["role"] for message in retry_messages] == [
        "system",
        "user",
        "user",
    ]
    assert generated["inputs"]["properties"]["values"]["type"] == "array"
    assert provenance["attempt_count"] == 2
    assert [item["validation_outcome"] for item in provenance["attempt_history"]] == [
        "failed",
        "passed",
    ]
    assert provenance["attempt_history"][0]["invalid_fields"] == [
        "inputs",
        "outputs",
    ]


@pytest.mark.asyncio
async def test_specification_generation_repairs_missing_schema_descriptions():
    incomplete = _design()
    incomplete["inputs"].pop("description")
    incomplete["outputs"].pop("description")

    class Completions:
        def __init__(self):
            self.responses = iter([incomplete, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(next(self.responses))),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    initial_prompt = completions.requests[0]["messages"][1]["content"]
    repair = completions.requests[1]["messages"][-1]["content"]
    assert "root of both `inputs` and `outputs`" in initial_prompt
    assert "schema root must have a non-empty `description`" in repair
    assert "Every property at every nesting level" in repair
    assert provenance["attempt_count"] == 2
    assert provenance["attempt_history"][0]["invalid_fields"] == [
        "inputs",
        "outputs",
    ]
    assert generated["inputs"]["description"]
    assert generated["outputs"]["description"]


@pytest.mark.asyncio
async def test_specification_generation_scopes_overlap_operation_to_its_contracts():
    input_contract, output_contract = _overlap_operation_contracts()
    objective = (
        "Read an iCalendar file, normalize its events, and identify every "
        "overlapping event pair."
    )
    design = _overlap_design()

    class Completions:
        def __init__(self):
            self.request = None

        async def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(design))
                    )
                ]
            )

    completions = Completions()
    generated, _ = await generate_specification_design(
        "identify every pair of events that overlap",
        objective,
        "identify_overlapping_events",
        [{"kind": "proposal", "id": "normalize_events"}],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
        input_contract=input_contract,
        output_contract=output_contract,
    )

    prompt = completions.request["messages"][1]["content"]
    output_contract_line = next(
        line for line in prompt.splitlines()
        if line.startswith("Assigned operation output_contract:")
    )
    scoped_output = json.loads(output_contract_line.split(": ", 1)[1])

    def assert_property_descriptions(schema):
        for property_schema in schema.get("properties", {}).values():
            assert property_schema.get("description", "").strip()
            assert_property_descriptions(property_schema)
        items = schema.get("items")
        if isinstance(items, dict):
            assert_property_descriptions(items)

    assert "only the current proposal's assigned operation" in prompt
    assert "Objective (workflow context only" in prompt
    assert "Current proposal requirement: identify every pair of events that overlap" in prompt
    assert "Do not add their inputs or outputs." in prompt
    assert "Every property at every nesting level" in prompt
    assert scoped_output["schema"]["properties"].keys() == {"conflicts"}
    assert generated["inputs"]["properties"].keys() == {"events"}
    assert generated["outputs"]["properties"].keys() == {"conflicts"}
    assert_property_descriptions(generated["inputs"])
    assert_property_descriptions(generated["outputs"])


@pytest.mark.asyncio
async def test_specification_repairs_nested_output_description_at_exact_path():
    incomplete = _design()
    incomplete["outputs"] = {
        "type": "object",
        "description": "Normalized event results.",
        "properties": {
            "events": {
                "type": "array",
                "items": {"type": "object"},
            },
        },
        "required": ["events"],
        "additionalProperties": False,
    }

    class Completions:
        def __init__(self):
            self.responses = iter([incomplete, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(next(self.responses)))
                    )
                ]
            )

    completions = Completions()
    _, provenance = await generate_specification_design(
        "extract calendar events",
        "Read and extract events.",
        "extract_events",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    assert "outputs.properties.events.description" in repair
    assert "Add a non-empty `description` string at each exact schema path" in repair
    assert provenance["attempt_history"][0]["invalid_fields"] == ["outputs"]
    assert (
        "outputs.properties.events.description must be non-empty"
        in provenance["attempt_history"][0]["diagnostics"][0]
    )


@pytest.mark.asyncio
async def test_icalendar_specification_request_fits_8k_tpm_budget():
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

    class Completions:
        def __init__(self):
            self.request = None

        async def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(_overlap_design()))
                    )
                ]
            )

    completions = Completions()
    input_contract, output_contract = _overlap_operation_contracts()
    await generate_specification_design(
        "identify every pair of events that overlap",
        objective,
        "identify_overlapping_events",
        [{"kind": "capability", "id": "read_file"}],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="openai/gpt-oss-120b",
        input_contract=input_contract,
        output_contract=output_contract,
    )

    request = completions.request
    tokenizer = tiktoken.get_encoding("o200k_base")
    prompt_tokens = sum(
        len(tokenizer.encode(message["content"]))
        for message in request["messages"]
    )
    schema_tokens = len(
        tokenizer.encode(json.dumps(request["response_format"], sort_keys=True))
    )
    assert request["max_completion_tokens"] == MAX_SPECIFICATION_COMPLETION_TOKENS
    assert (
        prompt_tokens
        + schema_tokens
        + request["max_completion_tokens"]
        + 64
        < 8_000
    )


@pytest.mark.asyncio
async def test_specification_generation_repairs_missing_path_fixtures():
    design = _design()
    design["inputs"] = {
        "type": "object",
        "description": "Path to a text file.",
        "properties": {
            "source_path": {
                "type": "string",
                "description": "Input file path.",
                "format": "path",
                "x-lacuna-path-access": "read",
            },
        },
        "required": ["source_path"],
        "additionalProperties": False,
    }

    def cases(with_fixture):
        normal = {
            "category": "normal",
            "inputs": {"source_path": "normal.txt"},
            "expected_output": [1],
        }
        if with_fixture:
            normal["files"] = {"normal.txt": "sample"}
        return [
            normal,
            {
                "category": "boundary",
                "inputs": {"source_path": "empty.txt"},
                "files": {"empty.txt": ""},
                "expected_output": [],
            },
            {
                "category": "malformed",
                "inputs": {},
                "expected_error": "source_path",
            },
            {
                "category": "adversarial",
                "inputs": {"source_path": "edge.txt"},
                "files": {"edge.txt": "edge"},
                "expected_output": [2],
            },
        ]

    def serialize(test_cases):
        return {
            **design,
            "inputs": json.dumps(design["inputs"]),
            "outputs": json.dumps(design["outputs"]),
            "test_cases": json.dumps(test_cases),
        }

    class Completions:
        def __init__(self):
            self.responses = iter([
                serialize(cases(False)),
                serialize(cases(True)),
            ])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(next(self.responses))),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "read a text file",
        "Read a text file and return its contents.",
        "read_text_file",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    assert provenance["attempt_count"] == 2
    assert (
        "test_cases[0].missing_read_file_fixture:source_path"
        in provenance["attempt_history"][0]["invalid_fields"]
    )
    assert "safe relative paths to UTF-8 text or to objects" in repair
    assert "`\"format\":\"path\"`" in repair
    assert "must not be declared as an ordinary string" in repair
    assert generated["test_cases"][0]["files"] == {"normal.txt": "sample"}


@pytest.mark.asyncio
async def test_specification_generation_exposes_nested_input_schema_error():
    invalid = _design()
    invalid["inputs"]["properties"]["values"].pop("description")

    class Completions:
        def __init__(self):
            self.responses = iter([invalid, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            generated = next(self.responses)
            generated = dict(generated)
            generated["inputs"] = json.dumps(generated["inputs"])
            generated["outputs"] = json.dumps(generated["outputs"])
            generated["test_cases"] = json.dumps(generated["test_cases"])
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(generated)),
            )])

    completions = Completions()
    _, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    first_attempt = provenance["attempt_history"][0]
    assert len(completions.requests) == 2
    assert "inputs.properties.values.description must be non-empty" in repair
    assert first_attempt["invalid_fields"] == ["inputs"]
    assert "inputs.properties.values.description must be non-empty" in (
        first_attempt["diagnostics"][0]
    )


@pytest.mark.asyncio
async def test_specification_generation_retries_groq_json_validate_failed():
    incomplete = _design()
    incomplete.pop("inputs")
    incomplete.pop("outputs")
    malformed = '{"tool_name":"extract_events","test_cases":['
    groq_error = BadRequestError(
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

    class Completions:
        def __init__(self):
            self.responses = iter([incomplete, groq_error, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            response = next(self.responses)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(response)),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "extract calendar events",
        "Read and extract events.",
        "extract_events",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    retry = completions.requests[2]["messages"][-1]["content"]
    assert len(completions.requests) == 3
    assert "json_validate_failed" in retry
    assert "do not truncate it" in retry
    assert f"max_completion_tokens={MAX_SPECIFICATION_COMPLETION_TOKENS}" in retry
    assert "omit the other key entirely instead of setting it to null" in retry
    assert "use one concise representative case per required category" in retry
    assert "`inputs` must be a JSON Schema object" in retry
    assert "`outputs` must be a JSON Schema object" in retry
    assert malformed not in retry
    assert [message["role"] for message in completions.requests[2]["messages"]] == [
        "system",
        "user",
        "user",
    ]
    history = provenance["attempt_history"]
    assert [item["validation_outcome"] for item in history] == [
        "failed",
        "failed",
        "passed",
    ]
    assert history[1]["response_sha256"] == hashlib.sha256(
        malformed.encode("utf-8")
    ).hexdigest()
    assert history[1]["invalid_fields"] == ["response"]
    assert history[1]["diagnostics"] == [
        "Groq rejected the completion with json_validate_failed; "
        "the generated JSON was malformed or truncated."
    ]
    assert generated["inputs"]["type"] == "object"


@pytest.mark.asyncio
async def test_specification_retries_when_completion_hits_token_limit():
    truncated = json.dumps({
        "description": "Incomplete response.",
        "purpose": "Incomplete response.",
    })

    class Completions:
        def __init__(self):
            self.responses = iter([
                SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=truncated),
                        finish_reason="length",
                    )]
                ),
                SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(_design())),
                        finish_reason="stop",
                    )]
                ),
            ])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            return next(self.responses)

    completions = Completions()
    _, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="openai/gpt-oss-120b",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    assert len(completions.requests) == 2
    assert (
        completions.requests[0]["max_completion_tokens"]
        == MAX_SPECIFICATION_COMPLETION_TOKENS
    )
    assert f"truncated at max_completion_tokens={MAX_SPECIFICATION_COMPLETION_TOKENS}" in (
        repair
    )
    assert "one compact representative case per required category" in repair
    assert [item["validation_outcome"] for item in provenance["attempt_history"]] == [
        "failed",
        "passed",
    ]


@pytest.mark.asyncio
async def test_initial_json_error_repair_includes_required_schemas():
    malformed = '{"description":"Extract events",'
    groq_error = BadRequestError(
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

    class Completions:
        def __init__(self):
            self.responses = iter([groq_error, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            response = next(self.responses)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(response)),
            )])

    completions = Completions()
    _, provenance = await generate_specification_design(
        "extract calendar events",
        "Read and extract events.",
        "extract_events",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[1]["messages"][-1]["content"]
    assert "`inputs` must be a JSON Schema object" in repair
    assert "`outputs` must be a JSON Schema object" in repair
    assert "`test_cases` must be a JSON array" in repair
    assert malformed not in repair
    assert provenance["attempt_history"][0]["invalid_fields"] == ["response"]


@pytest.mark.asyncio
async def test_specification_design_retries_transient_rate_limit(monkeypatch):
    rate_limit_error = RateLimitError(
        "Rate limit reached. Please try again in 2.9025s.",
        response=httpx.Response(
            429, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={
            "error": {
                "message": "Rate limit reached. Please try again in 2.9025s.",
                "code": "rate_limit_exceeded",
            }
        },
    )

    class Completions:
        def __init__(self):
            self.responses = iter([rate_limit_error, _design()])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            response = next(self.responses)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(response))
                    )
                ]
            )

    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)
    completions = Completions()
    _, provenance = await generate_specification_design(
        "deduplicate integers",
        "Deduplicate integer values.",
        "deduplicate_values",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    assert len(completions.requests) == 2
    assert delays == [2.9025]
    assert provenance["attempt_count"] == 1
    assert provenance["attempt_history"][0]["validation_outcome"] == "passed"


@pytest.mark.asyncio
async def test_specification_retries_capability_name_as_sandbox_dependency():
    incomplete_both = _design()
    incomplete_both.pop("inputs")
    incomplete_both.pop("outputs")
    incomplete_input = _design()
    incomplete_input.pop("inputs")
    unsupported_dependency = _design()
    unsupported_dependency["dependencies"] = ["read_file"]

    class Completions:
        def __init__(self):
            self.responses = iter([
                incomplete_both,
                incomplete_input,
                unsupported_dependency,
                _design(),
            ])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            response = next(self.responses)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(response)),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "extract calendar events",
        "Read and extract events.",
        "extract_calendar_events",
        [{"kind": "capability", "id": "read_file"}],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="test-model",
    )

    repair = completions.requests[3]["messages"][-1]["content"]
    history = provenance["attempt_history"]
    assert len(completions.requests) == 4
    assert "dependencies" in repair
    assert "sandbox runtime packages only" in repair
    assert "must not be copied here" in repair
    assert generated["dependencies"] == []
    assert generated["activation_constraint"] == "inactive_until_explicit"
    assert [item["invalid_fields"] for item in history] == [
        ["inputs", "outputs"],
        ["inputs"],
        ["dependencies"],
        [],
    ]


@pytest.mark.asyncio
async def test_specification_retries_invalid_malformed_case_after_four_attempts():
    invalid_json = '{"description":"Extract calendar events",'
    malformed_json_error = BadRequestError(
        "json_validate_failed",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={
            "error": {
                "code": "json_validate_failed",
                "message": "Generated response is not valid JSON.",
                "failed_generation": invalid_json,
            }
        },
    )
    missing_input = _design()
    missing_input.pop("inputs")
    valid_input_in_malformed_case = _design()
    valid_input_in_malformed_case["test_cases"][2]["inputs"] = {
        "values": [3, 1],
    }

    class Completions:
        def __init__(self):
            self.responses = iter([
                malformed_json_error,
                malformed_json_error,
                missing_input,
                valid_input_in_malformed_case,
                _design(),
            ])
            self.requests = []

        async def create(self, **kwargs):
            self.requests.append(kwargs)
            response = next(self.responses)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(response)),
            )])

    completions = Completions()
    generated, provenance = await generate_specification_design(
        "extract calendar events",
        "Read and extract events.",
        "extract_calendar_events",
        [],
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        model="openai/gpt-oss-120b",
    )

    repair = completions.requests[4]["messages"][-1]["content"]
    history = provenance["attempt_history"]
    assert len(completions.requests) == 5
    assert (
        "currently pass the parsed `inputs` JSON Schema" in repair
    )
    assert "provide a non-empty `expected_error`" in repair
    assert "test_cases[2].malformed_inputs" in history[3]["invalid_fields"]
    assert [item["invalid_fields"] for item in history] == [
        ["response"],
        ["response"],
        ["inputs"],
        ["test_cases[2].malformed_inputs"],
        [],
    ]
    assert generated["test_cases"][2]["inputs"] == {"values": "3,1"}


@pytest.mark.asyncio
async def test_specification_generation_persists_bounded_failure_diagnostics():
    incomplete = _design()
    incomplete.pop("inputs")
    incomplete.pop("outputs")

    class Completions:
        async def create(self, **_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(incomplete)),
            )])

    with pytest.raises(SpecificationDesignError) as caught:
        await generate_specification_design(
            "deduplicate integers",
            "Deduplicate integer values.",
            "deduplicate_values",
            [],
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=Completions())
            ),
            model="test-model",
        )

    assert caught.value.invalid_fields == ("inputs", "outputs")
    assert caught.value.provenance["attempt_count"] == (
        MAX_SPECIFICATION_DESIGN_ATTEMPTS
    )
    assert len(caught.value.provenance["attempt_history"]) == (
        MAX_SPECIFICATION_DESIGN_ATTEMPTS
    )
    assert all(
        item["invalid_fields"] == ["inputs", "outputs"]
        for item in caught.value.provenance["attempt_history"]
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    available_container_runtime() is None,
    reason="Docker or Podman is unavailable; sandbox validation fails closed.",
)
async def test_wrong_implementation_fails_independently_generated_oracle():
    specification, _ = _validated_design()
    oracle, _ = generate_trusted_oracle(specification)
    incorrect_implementation = (
        "def run(values):\n"
        "    if not isinstance(values, list):\n"
        "        raise ValueError('values must be a list')\n"
        "    return values\n"
    )

    result = await asyncio.to_thread(
        run_in_sandbox,
        incorrect_implementation,
        "",
        trusted_test_source=oracle,
        run_generated_tests=False,
    )

    assert result.status == SandboxStatus.FUNCTIONAL_FAILURE
    assert result.failure_kind == "functional_failure"
    assert result.exit_code == 20
    assert "AssertionError" in result.stderr
