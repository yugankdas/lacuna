"""Structured code generation and static contract checks for inventions."""
import ast
import json
from typing import Any

from groq import GroqError
from pydantic import BaseModel, ConfigDict, ValidationError

from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY
from agent_harness.invention.groq_retry import call_with_rate_limit_backoff
from agent_harness.invention.specification import ToolSpecification, ToolSpecificationError


class ToolGenerationError(RuntimeError):
    """Generated artifacts are unavailable or do not satisfy the tool contract."""

    def __init__(self, message: str, *, stage: str = "generation"):
        super().__init__(message)
        self.stage = stage


class GeneratedArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    implementation: str
    tests: str


MAX_GENERATION_ATTEMPTS = 3
MAX_COMPLETION_TOKENS = 4096


def generate_tool_specification(
    name: str,
    description: str,
    rationale: str,
    *,
    purpose: str | None = None,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    functional_requirements: list[str] | None = None,
    validation_requirements: list[str] | None = None,
    error_handling_requirements: list[str] | None = None,
    dependencies: list[str] | None = None,
    permissions: list[str] | None = None,
    filesystem_requirements: dict[str, Any] | None = None,
    verification_profile: str | None = None,
) -> ToolSpecification:
    """Build a strict specification without inventing missing contract values."""
    try:
        return ToolSpecification(
            tool_name=name,
            description=description,
            purpose=purpose,
            inputs=inputs,
            outputs=outputs,
            functional_requirements=functional_requirements,
            validation_requirements=validation_requirements,
            error_handling_requirements=error_handling_requirements,
            dependencies=dependencies or [],
            permissions=permissions or [],
            filesystem_requirements=filesystem_requirements or {},
            original_request_reference=rationale,
            verification_profile=verification_profile,
        )
    except ValidationError as exc:
        fields = tuple(sorted({
            ".".join(str(part) for part in error["loc"]) or "specification"
            for error in exc.errors()
        }))
        raise ToolSpecificationError(
            "Invalid tool specification fields: " + ", ".join(fields),
            invalid_fields=fields,
        ) from exc


def validate_generated_artifacts(
    source: str, tests: str, specification: ToolSpecification
) -> None:
    if not source.strip() or not tests.strip():
        raise ToolGenerationError("Generated implementation and tests must not be empty.")
    try:
        tree = ast.parse(source)
        test_tree = ast.parse(tests)
    except SyntaxError as exc:
        raise ToolGenerationError(f"Generated Python is invalid: {exc}") from exc
    if any(
        isinstance(node, ast.Import)
        and any(alias.name == "pytest" or alias.name.startswith("pytest.") for alias in node.names)
        or isinstance(node, ast.ImportFrom)
        and (node.module == "pytest" or (node.module or "").startswith("pytest."))
        for node in ast.walk(test_tree)
    ):
        raise ToolGenerationError(
            "Generated tests must not import pytest; the sandbox invokes test functions directly."
        )

    run_definitions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"
    ]
    all_run_definitions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"
    ]
    if len(all_run_definitions) != len(run_definitions):
        raise ToolGenerationError(
            "The run entry point must be defined at module scope, not nested."
        )
    if len(run_definitions) != 1:
        raise ToolGenerationError(
            "Generated implementation must define exactly one top-level function named 'run'."
        )
    entry_point = run_definitions[0]
    if isinstance(entry_point, ast.AsyncFunctionDef):
        raise ToolGenerationError("The run entry point must be a synchronous function.")
    if any(
        isinstance(node, ast.Name)
        and node.id == "run"
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in ast.walk(tree)
    ) or any(
        isinstance(node, ast.Attribute)
        and node.attr == "run"
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in ast.walk(tree)
    ) or any(
        isinstance(node, ast.alias)
        and (node.asname or node.name.split(".", 1)[0]) == "run"
        for node in ast.walk(tree)
    ) or any(
        isinstance(node, ast.ClassDef) and node.name == "run"
        for node in ast.walk(tree)
    ):
        raise ToolGenerationError(
            "Generated implementation must not rebind or dynamically create 'run'."
        )
    if entry_point.decorator_list:
        raise ToolGenerationError("The run entry point must not use decorators.")
    if entry_point.args.posonlyargs:
        raise ToolGenerationError("The run entry point must accept keyword arguments.")
    if entry_point.args.vararg is not None or entry_point.args.kwarg is not None:
        raise ToolGenerationError(
            "The run entry point must declare input parameters explicitly; "
            "*args and **kwargs are not permitted."
        )

    input_properties = set(specification.inputs.get("properties", {}))
    required_inputs = set(specification.inputs.get("required", []))
    arguments = (
        *entry_point.args.args,
        *entry_point.args.kwonlyargs,
    )
    parameter_names = {argument.arg for argument in arguments}
    missing = sorted(input_properties - parameter_names)
    unexpected = sorted(parameter_names - input_properties)
    if missing or unexpected:
        raise ToolGenerationError(
            "The run signature must accept exactly the specification input fields "
            f"as keyword arguments; missing={missing!r}, unexpected={unexpected!r}."
        )

    positional_defaults = {
        argument.arg
        for argument in entry_point.args.args[
            len(entry_point.args.args) - len(entry_point.args.defaults):
        ]
    } if entry_point.args.defaults else set()
    keyword_defaults = {
        argument.arg
        for argument, default in zip(
            entry_point.args.kwonlyargs, entry_point.args.kw_defaults
        )
        if default is not None
    }
    defaulted = positional_defaults | keyword_defaults
    missing_required = sorted(required_inputs & defaulted)
    missing_optional = sorted((input_properties - required_inputs) - defaulted)
    if missing_required or missing_optional:
        raise ToolGenerationError(
            "The run signature defaults must match the input schema; "
            f"required inputs with defaults={missing_required!r}, "
            f"optional inputs without defaults={missing_optional!r}."
        )

    if len(entry_point.body) == 1 and isinstance(entry_point.body[0], ast.Return):
        value = entry_point.body[0].value
        if isinstance(value, ast.Constant):
            raise ToolGenerationError("Generated run entry point is a constant-return placeholder.")

    test_functions = [
        node for node in test_tree.body
        if isinstance(node, ast.FunctionDef)
        and (node.name.startswith("test_") or node.name == "test_tool")
    ]
    if not test_functions:
        raise ToolGenerationError(
            "Generated tests must define at least one top-level synchronous test function."
        )
    if not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "tool"
        and any(alias.name == "run" and alias.asname is None for alias in node.names)
        for node in test_tree.body
    ):
        raise ToolGenerationError("Generated tests must import run from tool.")
    if any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.name == "run"
        for node in test_tree.body
    ) or any(
        isinstance(node, ast.Name)
        and node.id == "run"
        and isinstance(node.ctx, ast.Store)
        for node in ast.walk(test_tree)
    ):
        raise ToolGenerationError("Generated tests must not shadow the imported run function.")
    test_names = {function.name for function in test_functions}
    helpers = {
        node.name: node for node in test_tree.body
        if isinstance(node, ast.FunctionDef) and node.name not in test_names
    }

    def test_reaches_valid_run(test_function: ast.FunctionDef) -> bool:
        pending = [test_function]
        visited: set[str] = set()
        while pending:
            function = pending.pop()
            for call in (
                node for node in ast.walk(function) if isinstance(node, ast.Call)
            ):
                if isinstance(call.func, ast.Name) and call.func.id == "run":
                    supplied = {
                        keyword.arg for keyword in call.keywords
                        if keyword.arg is not None
                    }
                    if input_properties.issubset(supplied):
                        return True
                if (
                    isinstance(call.func, ast.Name)
                    and call.func.id in helpers
                    and call.func.id not in visited
                ):
                    visited.add(call.func.id)
                    pending.append(helpers[call.func.id])
        return False

    if not any(test_reaches_valid_run(function) for function in test_functions):
        raise ToolGenerationError(
            "Generated tests must call run with every specification input as a keyword, "
            "directly or through a test helper."
        )


def static_security_check(source: str) -> list[str]:
    """Reject imports and constructs that bypass the sandbox's intended boundary."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"invalid Python syntax: {exc}"]

    forbidden_modules = {
        "os", "subprocess", "socket", "requests", "urllib", "http", "ftplib",
        "telnetlib", "ctypes", "multiprocessing", "importlib", "runpy", "pty",
        "shutil", "resource", "signal", "builtins",
    }
    forbidden_calls = {
        "eval", "exec", "compile", "__import__", "breakpoint", "globals",
        "locals", "vars", "getattr", "setattr", "delattr",
    }
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden_modules:
                    findings.append(f"forbidden import: {root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in forbidden_modules:
                findings.append(f"forbidden import: {root}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden_calls:
                findings.append(f"forbidden dynamic call: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in {
            "__globals__", "__builtins__", "__subclasses__", "__code__", "__dict__",
        }:
            findings.append(f"forbidden introspection attribute: {node.attr}")
        elif isinstance(node, ast.ClassDef):
            findings.append("class definitions are not permitted in generated tools")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list:
            findings.append(f"decorators are not permitted: {node.name}")

    return sorted(set(findings))


def _is_json_validation_error(error: GroqError) -> bool:
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return False
    details = body.get("error", body)
    return isinstance(details, dict) and details.get("code") == "json_validate_failed"


def _repair_prompt(issue: str) -> str:
    summary = " ".join(issue.split())[:240]
    return (
        "The previous generation attempt was rejected: "
        f"{summary}. Regenerate the complete artifacts. Return exactly one complete "
        "valid JSON object with string fields implementation and tests. Escape quotes, "
        "backslashes, and newlines inside JSON strings. Do not include markdown, omit "
        "either field, or truncate the output. Follow the specification and run "
        "entry-point contract in the preceding prompt."
    )


async def generate_tool_artifacts(
    specification: ToolSpecification,
    client,
    model: str,
) -> tuple[str, str]:
    """Ask the configured model for code and supplementary tests, then validate shape."""
    if client is None:
        raise ToolGenerationError("A configured Groq client is required for code generation.")
    missing = specification.missing_information()
    if missing:
        raise ToolSpecificationError(
            "Cannot generate code; missing: " + ", ".join(missing)
        )
    prompt = (
        "Implement the supplied tool specification as a Python module. Return only "
        "a JSON object with string fields implementation and tests. The implementation "
        "must define exactly one synchronous, top-level function named run. It must "
        "declare exactly one keyword-callable parameter per input property: required "
        "inputs have no default and optional inputs have defaults. Do not use "
        "positional-only parameters, *args, **kwargs, nested or duplicate run "
        "definitions, run assignments, aliases, or decorators. Return a JSON-serializable "
        "value matching the declared output schema. Tests must import run from tool "
        "and include a top-level test that calls run with every input property "
        "explicitly by keyword. Tests must use only dependencies available from the "
        "specification and must not import pytest; the sandbox invokes each top-level "
        "test function directly. Use ordinary assertions, not pytest fixtures or APIs. "
        "For png_grayscale, use the required parameters "
        "source_path and destination_path and return the output_path result specified "
        "by the schema. Implement the stated behavior, input checks, errors and "
        "output contract. Prefer the standard library; declare any non-standard dependency "
        "in the specification rather than assuming it exists. Do not execute code, "
        "register tools, approve, activate, access the network, read environment "
        "variables, or access paths outside the sandbox workspace. For the "
        "png_grayscale verification profile, use pathlib and Pillow, treat "
        "/work/data as the only permitted filesystem root, resolve paths, reject "
        "traversal and symlink escapes, honor each input's x-lacuna-path-access "
        "declaration without inferring broader permissions, require an existing "
        "regular PNG input and "
        "an existing in-workspace destination directory, then decode, verify, "
        "support RGB, RGBA, grayscale, grayscale-alpha and palette PNG inputs, "
        "preserve alpha values exactly, write RGB/grayscale output as L and "
        "transparent output as LA, reject unsupported modes and never overwrite "
        "the source. Do not import os. The pinned "
        f"dependency is {PILLOW_DEPENDENCY!r}. For the vcard_normalizer "
        "verification profile, reject strings over 1,048,576 UTF-8 bytes before "
        "parsing and more than 100,000 cards; require VERSION:3.0 and non-empty "
        "FN/EMAIL/TEL values; normalize phone numbers using ASCII digits only "
        "and preserve a plus sign only when it is the first phone character. "
        "Reject invalid UTF-8 encodings in Python strings with structured "
        "ValueError. Raise ValueError with a JSON object containing error and "
        "message fields plus structured limit details. Define "
        "MAX_INPUT_BYTES=1048576 and MAX_CARDS=100000. Parse vCards with an "
        "explicit state machine; do not use a regular expression that can skip "
        "unmatched, nested, or incomplete card boundaries. Reject text outside "
        "cards, reject BEGIN:VCARD while already inside a card, reject END:VCARD "
        "outside a card, and reject incomplete cards. Use explicit ASCII range "
        "checks for phone digits, never str.isdigit(). Do not catch broad "
        "Exception types. Tests are "
        "supplementary only; validation also runs independent contract tests.\n\n"
        f"Specification:\n{specification.model_dump_json(indent=2)}"
    )
    base_messages = [
        {"role": "system", "content": "Generate a functional Python tool and tests."},
        {"role": "user", "content": prompt},
    ]
    messages = base_messages
    previous_content: str | None = None
    last_error: Exception | None = None
    last_issue = "the model returned no usable artifacts"

    for attempt in range(MAX_GENERATION_ATTEMPTS):
        try:
            response = await call_with_rate_limit_backoff(
                client.chat.completions.create,
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
        except GroqError as exc:
            if not _is_json_validation_error(exc):
                raise
            last_error = exc
            last_issue = "Groq rejected the response with json_validate_failed"
            previous_content = None
        else:
            try:
                choice = response.choices[0]
                content = choice.message.content
                previous_content = content if isinstance(content, str) else None
                if getattr(choice, "finish_reason", None) == "length":
                    raise ToolGenerationError(
                        "Generated JSON was truncated at the completion token limit."
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ToolGenerationError("The model returned an empty response.")

                payload = json.loads(content)
                if not isinstance(payload, dict):
                    raise ToolGenerationError(
                        "Generated artifacts must be a JSON object."
                    )
                artifacts = GeneratedArtifacts.model_validate(payload)
                validate_generated_artifacts(
                    artifacts.implementation, artifacts.tests, specification
                )
                return artifacts.implementation, artifacts.tests
            except (
                AttributeError,
                IndexError,
                json.JSONDecodeError,
                ToolGenerationError,
                TypeError,
                ValidationError,
            ) as exc:
                last_error = exc
                last_issue = str(exc)

        if attempt + 1 < MAX_GENERATION_ATTEMPTS:
            messages = list(base_messages)
            if previous_content is not None:
                messages.append({"role": "assistant", "content": previous_content})
            messages.append({"role": "user", "content": _repair_prompt(last_issue)})

    raise ToolGenerationError(
        f"Generated artifacts remained invalid after {MAX_GENERATION_ATTEMPTS} "
        f"attempts: {last_issue}",
        stage="generation",
    ) from last_error
