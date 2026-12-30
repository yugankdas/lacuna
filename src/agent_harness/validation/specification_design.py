"""Completeness, consistency, coverage and dependency gates for V8.2 designs."""
from collections.abc import Mapping
import base64
import binascii
import hashlib
import json
from pathlib import PurePosixPath
import re

from jsonschema import Draft202012Validator, ValidationError as JSONSchemaValidationError
from pydantic import ValidationError

from agent_harness.experimentation.dependencies import SUPPORTED_SANDBOX_DEPENDENCIES
from agent_harness.invention.specification import (
    ToolSpecification,
    path_access_for_schema,
)
from agent_harness.invention.specification_designer import SpecificationDesignError


_CASE_CATEGORIES = {"normal", "boundary", "malformed", "adversarial"}
_LOG_LINE = re.compile(r"^\[(INFO|WARN|ERROR)\]\s?(.*)$")


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _valid_fixture_content(value: object) -> bool:
    if isinstance(value, str):
        return True
    if (
        not isinstance(value, dict)
        or set(value) != {"encoding", "content"}
        or value.get("encoding") != "base64"
        or not isinstance(value.get("content"), str)
    ):
        return False
    try:
        base64.b64decode(value["content"], validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _log_fixture_diagnostics(
    index: int,
    case: dict,
    specification: ToolSpecification,
    read_path_fields: list[str],
) -> list[str]:
    output = case.get("expected_output")
    output_properties = specification.outputs.get("properties", {})
    counts_schema = output_properties.get("counts")
    level_names = {"INFO", "WARN", "ERROR"}
    if (
        not isinstance(output, dict)
        or not isinstance(counts_schema, dict)
        or not level_names <= set(counts_schema.get("properties", {}))
    ):
        return []

    lines = []
    files = case.get("files", {})
    for field in read_path_fields:
        fixture = files.get(case["inputs"].get(field))
        if isinstance(fixture, str):
            lines.extend(fixture.splitlines())
        elif isinstance(fixture, dict):
            try:
                decoded = base64.b64decode(
                    fixture["content"], validate=True
                ).decode("utf-8")
            except UnicodeDecodeError:
                return []
            lines.extend(decoded.splitlines())
    if not lines:
        return []

    parsed = []
    for line in lines:
        match = _LOG_LINE.fullmatch(line)
        if match is None:
            return []
        parsed.append(match)
    actual_counts = {level: 0 for level in level_names}
    error_messages = []
    for match in parsed:
        level, message = match.groups()
        actual_counts[level] += 1
        if level == "ERROR":
            error_messages.append(message)

    diagnostics = []
    expected_counts = output.get("counts")
    if isinstance(expected_counts, dict):
        diagnostics.extend(
            f"test_cases[{index}].log_level_counts_mismatch:{level}"
            for level in sorted(level_names)
            if expected_counts.get(level) != actual_counts[level]
        )
    expected_errors = output.get("top_errors")
    if isinstance(expected_errors, list):
        frequencies = {}
        for position, message in enumerate(error_messages):
            count, first_position = frequencies.get(message, (0, position))
            frequencies[message] = (count + 1, first_position)
        ranked = sorted(
            frequencies,
            key=lambda message: (
                -frequencies[message][0],
                frequencies[message][1],
            ),
        )
        error_schema = output_properties.get("top_errors", {})
        limit = error_schema.get("maxItems", len(expected_errors))
        if expected_errors != ranked[:limit]:
            diagnostics.append(f"test_cases[{index}].log_top_errors_mismatch")
    return diagnostics


def validate_specification_design(
    generated: Mapping,
    *,
    invention_id: str,
    version: int,
    tool_name: str,
    objective: str,
    dependency_refs: list[dict[str, str]],
) -> tuple[ToolSpecification, dict]:
    """Reject incomplete or inconsistent contracts before any implementation call."""
    if not isinstance(generated, Mapping):
        raise SpecificationDesignError("The generated specification must be an object.")
    data = dict(generated)
    data.update({
        "invention_id": invention_id,
        "version": version,
        "tool_name": tool_name,
        "original_request_reference": objective,
        "activation_constraint": "inactive_until_explicit",
    })
    try:
        specification = ToolSpecification.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        fields = sorted({
            ".".join(str(item) for item in error["loc"]) or "specification"
            for error in errors
        })
        details = [
            f"{'.'.join(str(item) for item in error['loc']) or 'specification'}: "
            f"{error['msg']}"
            for error in errors
        ]
        raise SpecificationDesignError(
            "Generated specification is incomplete or invalid: "
            + "; ".join(details),
            invalid_fields=tuple(fields),
        ) from exc

    missing = specification.missing_information()
    if missing:
        raise SpecificationDesignError(
            "Generated specification is incomplete: " + ", ".join(missing),
            invalid_fields=tuple(missing),
        )
    unsupported_dependencies = set(specification.dependencies) - set(
        SUPPORTED_SANDBOX_DEPENDENCIES
    )
    if unsupported_dependencies:
        raise SpecificationDesignError(
            "Specification declares unsupported sandbox dependencies: "
            + ", ".join(sorted(unsupported_dependencies)),
            invalid_fields=("dependencies",),
        )
    if len(specification.dependencies) != len(set(specification.dependencies)):
        raise SpecificationDesignError(
            "Specification dependencies must be unique.",
            invalid_fields=("dependencies",),
        )

    if not isinstance(dependency_refs, list) or any(
        not isinstance(dependency, dict) for dependency in dependency_refs
    ):
        raise SpecificationDesignError("Capability dependencies must be objects.")
    refs = [(dependency.get("kind"), dependency.get("id")) for dependency in dependency_refs]
    if any(
        kind not in {"proposal", "capability"} or not isinstance(reference, str) or not reference
        for kind, reference in refs
    ):
        raise SpecificationDesignError("The proposal has an invalid capability dependency.")
    if len(refs) != len(set(refs)):
        raise SpecificationDesignError("Capability dependencies must be unique.")

    cases = specification.test_cases
    if not isinstance(cases, list) or not cases:
        raise SpecificationDesignError("Specification must contain categorized test cases.")
    seen_categories: set[str] = set()
    outcomes_by_input: dict[str, str] = {}
    input_validator = Draft202012Validator(specification.inputs)
    output_validator = Draft202012Validator(specification.outputs)
    path_access = path_access_for_schema(specification.inputs)
    read_path_fields = [
        name for name, mode in path_access.items()
        if mode == "read"
    ]
    errors = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"test_cases[{index}]")
            continue
        category = case.get("category")
        inputs = case.get("inputs")
        files = case.get("files", {})
        if (
            not isinstance(category, str)
            or category not in _CASE_CATEGORIES
            or not isinstance(inputs, dict)
            or set(case) - {
                "category", "inputs", "expected_output", "expected_error", "files"
            }
        ):
            errors.append(f"test_cases[{index}]")
            continue
        if not isinstance(files, dict) or any(
            not isinstance(name, str)
            or not name
            or "\\" in name
            or "\x00" in name
            or PurePosixPath(name).is_absolute()
            or not PurePosixPath(name).parts
            or ".." in PurePosixPath(name).parts
            or not _valid_fixture_content(content)
            for name, content in files.items()
        ):
            errors.append(f"test_cases[{index}].files")
            continue
        seen_categories.add(category)
        for field, value in inputs.items():
            if isinstance(value, str) and value in files and field not in path_access:
                errors.append(
                    f"test_cases[{index}].fixture_input_not_declared_path:{field}"
                )
        has_expected_output = "expected_output" in case
        expected_error = case.get("expected_error")
        has_expected_error = (
            isinstance(expected_error, str) and bool(expected_error.strip())
        )
        valid_input = input_validator.is_valid(inputs)
        if category == "malformed":
            if has_expected_output:
                errors.append(f"test_cases[{index}].malformed_expected_output")
            if not has_expected_error:
                errors.append(f"test_cases[{index}].expected_error")
            if valid_input:
                errors.append(f"test_cases[{index}].malformed_inputs")
            if has_expected_output or not has_expected_error or valid_input:
                continue
        elif has_expected_output == has_expected_error:
            errors.append(f"test_cases[{index}].expected_result")
            continue
        if category in {"normal", "boundary"} and (
            not valid_input or not has_expected_output
        ):
            errors.append(f"test_cases[{index}].{category}_contract")
            continue
        if category == "adversarial" and (
            has_expected_output != valid_input
            or not (has_expected_output or has_expected_error)
        ):
            errors.append(f"test_cases[{index}].adversarial_contract")
            continue
        if has_expected_output:
            try:
                output_validator.validate(case["expected_output"])
            except JSONSchemaValidationError:
                errors.append(f"test_cases[{index}].expected_output")
                continue
            for field in read_path_fields:
                path_value = inputs.get(field)
                if path_value is not None and path_value not in files:
                    errors.append(
                        f"test_cases[{index}].missing_read_file_fixture:{field}"
                    )
            errors.extend(
                _log_fixture_diagnostics(
                    index,
                    case,
                    specification,
                    read_path_fields,
                )
            )
        input_key = canonical_json({"inputs": inputs, "files": files})
        outcome = canonical_json(
            {"expected_output": case.get("expected_output"), "expected_error": expected_error}
        )
        previous = outcomes_by_input.get(input_key)
        if previous is not None and previous != outcome:
            errors.append(f"test_cases[{index}].contradictory_expectation")
        outcomes_by_input[input_key] = outcome
    missing_categories = _CASE_CATEGORIES - seen_categories
    if missing_categories:
        errors.append("missing_categories:" + ",".join(sorted(missing_categories)))
    if errors:
        raise SpecificationDesignError(
            "Generated test design is incomplete or contradictory: "
            + ", ".join(errors),
            invalid_fields=tuple(errors),
        )

    checked = {
        "status": "passed",
        "categories": sorted(seen_categories),
        "case_count": len(cases),
        "dependency_refs": dependency_refs,
        "supported_runtime_dependencies": list(SUPPORTED_SANDBOX_DEPENDENCIES),
    }
    return specification, checked
