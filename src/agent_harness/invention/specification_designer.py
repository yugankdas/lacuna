"""Model-backed design of autonomous tool contracts and test vectors."""
from datetime import datetime, timezone
import hashlib
import json
import re

from groq import GroqError
from agent_harness.experimentation.dependencies import (
    SUPPORTED_SANDBOX_DEPENDENCIES,
)
from agent_harness.invention.groq_retry import (
    call_with_rate_limit_backoff,
    provider_error_message,
)
from agent_harness.invention.specification import ToolSpecification

MAX_SPECIFICATION_DESIGN_ATTEMPTS = 5
MAX_SPECIFICATION_COMPLETION_TOKENS = 5_632
_OPERATION_SCOPE_GUIDANCE = (
    "Keep this tool limited to the current proposal's assigned operation. The "
    "objective is workflow context, not permission to implement sibling or "
    "downstream operations. Do not add their inputs or outputs."
)
_NESTED_DESCRIPTION_GUIDANCE = (
    "Every property at every nesting level in both `inputs` and `outputs`, "
    "including nested objects and array items, must have a non-empty `description` "
    "string."
)

_SPECIFICATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "purpose": {"type": "string"},
        "inputs": {"type": "object"},
        "outputs": {"type": "object"},
        "functional_requirements": {
            "type": "array",
            "items": {"type": "string"},
        },
        "validation_requirements": {
            "type": "array",
            "items": {"type": "string"},
        },
        "error_handling_requirements": {
            "type": "array",
            "items": {"type": "string"},
        },
        "dependencies": {
            "type": "array",
            "items": {"type": "string"},
        },
        "test_cases": {"type": "array"},
    },
    "required": [
        "description",
        "purpose",
        "inputs",
        "outputs",
        "functional_requirements",
        "validation_requirements",
        "error_handling_requirements",
        "dependencies",
        "test_cases",
    ],
    "additionalProperties": False,
}
_MISSING_DESCRIPTION_PATH_PATTERN = re.compile(
    r"((?:inputs|outputs)(?:\.properties\.[A-Za-z_]\w*|\.items)*\.description)"
    r" must be non-empty"
)
class SpecificationDesignError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        stage: str = "specification",
        invalid_fields: tuple[str, ...] = (),
        provenance: dict | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.invalid_fields = invalid_fields
        self.provenance = provenance or {}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _failed_json_generation(error: GroqError) -> str | None:
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return None
    details = body.get("error", body)
    if not isinstance(details, dict) or details.get("code") != "json_validate_failed":
        return None
    failed_generation = details.get("failed_generation")
    return failed_generation if isinstance(failed_generation, str) else ""


def _schema_repair_guidance(
    invalid_fields: tuple[str, ...],
    validation_error: str = "",
) -> str:
    invalid_roots = {field.split(".", 1)[0] for field in invalid_fields}
    guidance = []
    if "inputs" in invalid_roots:
        guidance.append(
            "`inputs` must be a JSON Schema object describing keyword arguments, "
            "not example values. The schema root must have a non-empty `description`; it "
            "must be a closed object "
            "schema with a non-empty `properties` object, a `required` array, "
            "boolean `additionalProperties`, and a non-empty `type` and "
            "`description` on every property at every nesting level, including "
            "properties inside nested objects and array items. Example: "
            "`{\"type\":\"object\",\"description\":\"Arguments\","
            "\"properties\":{\"value\":{\"type\":\"string\","
            "\"description\":\"Input value\"}},\"required\":[\"value\"],"
            "\"additionalProperties\":false}`. For path properties, declare "
            "`format\":\"path\"` and the required `x-lacuna-path-access` explicitly, "
            "and list each path property in the root `required` array."
        )
    if "outputs" in invalid_roots:
        guidance.append(
            "`outputs` must be a JSON Schema object describing the returned value, "
            "not example output. The schema root must have a non-empty `description`. An "
            "object output needs a non-empty `properties` "
            "object, `required` array, boolean `additionalProperties`, and "
            "non-empty `type` and `description` on every property at every "
            "nesting level, including nested objects and properties under "
            "`items`; a non-object output should "
            "use its matching JSON Schema shape, such as an array with `items`."
        )
    missing_descriptions = list(dict.fromkeys(
        _MISSING_DESCRIPTION_PATH_PATTERN.findall(validation_error)
    ))
    if missing_descriptions:
        guidance.append(
            "Add a non-empty `description` string at each exact schema path: "
            + ", ".join(f"`{path}`" for path in missing_descriptions)
            + ". Keep each property and its declared type intact."
        )
    if "dependencies" in invalid_roots:
        guidance.append(
            "`dependencies` lists sandbox runtime packages only; it is not the "
            "capability dependency list. Capability dependencies are already "
            "provided separately and must not be copied here. Use `[]` unless "
            "the tool truly requires an approved package, and then use only an "
            "exact pinned value from this supported set: "
            f"{json.dumps(SUPPORTED_SANDBOX_DEPENDENCIES)}."
        )
    if any(field.startswith("test_cases") for field in invalid_fields):
        guidance.append(
            "`test_cases` must be a JSON array with normal, boundary, malformed, "
            "and adversarial cases. "
            "Every case needs `category` and object-valued `inputs`, plus "
            "exactly one of `expected_output` or `expected_error`. "
            "Normal and boundary inputs must satisfy `inputs`; malformed inputs "
            "must violate it; expected outputs must satisfy `outputs` and be "
            "calculated exactly from the case inputs, not guessed. Recheck all "
            "arithmetic, counts, durations, and pairwise results. For a malformed "
            "case missing a required keyword argument, use that missing property "
            "name as the `expected_error` substring because Python may reject the "
            "call before entering the function. For any case with expected_output "
            "and a read-path input, include a `files` "
            "object mapping safe relative paths to UTF-8 text or to objects of "
            "the form `{\"encoding\":\"base64\",\"content\":\"...\"}` for "
            "binary fixtures. Set the input to the matching relative path, and "
            "declare every fixture-backed input with `\"format\":\"path\"` and "
            "`\"x-lacuna-path-access\":\"read\"` for source files or `write` for "
            "destinations; never use absolute paths such as `/tmp/example`. A file "
            "fixture whose key is used as an input value must not be declared as "
            "an ordinary string."
        )
    malformed_input_cases = re.findall(
        r"test_cases\[(\d+)\]\.malformed_inputs",
        " ".join(invalid_fields),
    )
    if malformed_input_cases:
        guidance.append(
            "The malformed case(s) at index "
            + ", ".join(malformed_input_cases)
            + " currently pass the parsed `inputs` JSON Schema. Change each "
            "case's `inputs` so it violates a declared type, required-property, "
            "or value constraint, and provide a non-empty `expected_error` "
            "substring for the resulting validation error."
        )
    malformed_output_cases = re.findall(
        r"test_cases\[(\d+)\]\.malformed_expected_output",
        " ".join(invalid_fields),
    )
    if malformed_output_cases:
        guidance.append(
            "Malformed case(s) at index "
            + ", ".join(malformed_output_cases)
            + " must contain `expected_error`, not `expected_output`; remove "
            "`expected_output` from those cases."
        )
    missing_malformed_errors = re.findall(
        r"test_cases\[(\d+)\]\.expected_error",
        " ".join(invalid_fields),
    )
    if missing_malformed_errors:
        guidance.append(
            "Malformed case(s) at index "
            + ", ".join(missing_malformed_errors)
            + " must omit `expected_output` and contain a non-empty "
            "`expected_error` substring describing the validation error."
        )
    undeclared_fixture_paths = re.findall(
        r"test_cases\[(\d+)\]\.fixture_input_not_declared_path:([A-Za-z_]\w*)",
        " ".join(invalid_fields),
    )
    if undeclared_fixture_paths:
        details = ", ".join(
            f"case {index} input `{field}`"
            for index, field in undeclared_fixture_paths
        )
        guidance.append(
            f"{details} is matched to a file fixture but is not declared as a "
            "filesystem path in `inputs`. Mark each file-path property with "
            "`\"format\":\"path\"` and `\"x-lacuna-path-access\":\"read\"` for "
            "source files (or `write` for destinations); keep fixtures as safe "
            "relative paths and map them to that input value."
        )
    return "\n".join(f"- {item}" for item in guidance)


def _decode_serialized_fields(generated: dict) -> dict:
    expected_types = {
        "inputs": dict,
        "outputs": dict,
        "test_cases": list,
    }
    decoded = dict(generated)
    for field, expected_type in expected_types.items():
        if field not in decoded:
            continue
        value = decoded[field]
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise SpecificationDesignError(
                    f"Serialized {field} must contain valid JSON: {exc.msg}",
                    invalid_fields=(field,),
                ) from exc
        if not isinstance(value, expected_type):
            raise SpecificationDesignError(
                f"Decoded {field} must be a {expected_type.__name__}.",
                invalid_fields=(field,),
            )
        decoded[field] = value
    return decoded


def _json_repair_guidance(schema_fields: tuple[str, ...]) -> str:
    guidance = [
        "Groq rejected the previous completion as invalid JSON. Return one "
        "syntactically complete JSON object within "
        f"max_completion_tokens={MAX_SPECIFICATION_COMPLETION_TOKENS}; balance "
        "every brace and bracket, and do not truncate it. Return `inputs` and "
        "`outputs` as JSON objects and `test_cases` as a JSON array directly; "
        "do not serialize them as strings. In each test case include exactly one of "
        "`expected_output` or `expected_error`; omit the other key entirely "
        "instead of setting it to null. Keep the serialized test cases compact: "
        "use one concise representative case per required category, avoid "
        "redundant variants, and include only fields needed by the schemas."
    ]
    guidance.extend([
        _OPERATION_SCOPE_GUIDANCE,
        _NESTED_DESCRIPTION_GUIDANCE,
    ])
    schema_guidance = _schema_repair_guidance(schema_fields)
    if schema_guidance:
        guidance.append(schema_guidance)
    return "\n".join(guidance)


async def generate_specification_design(
    requirement: str,
    objective: str,
    tool_name: str,
    dependency_refs: list[dict[str, str]],
    *,
    client,
    model: str,
    invention_id: str | None = None,
    version: int = 1,
    input_contract: dict | None = None,
    output_contract: dict | None = None,
) -> tuple[dict, dict]:
    """Generate only a structured contract; no source or oracle code is requested."""
    if client is None:
        raise SpecificationDesignError(
            "A configured model client is required for autonomous specification design."
        )
    schema = ToolSpecification.model_json_schema()
    operation_contracts = ""
    if input_contract is not None and output_contract is not None:
        operation_contracts = (
            "Assigned operation input_contract: "
            f"{json.dumps(input_contract, sort_keys=True, separators=(',', ':'))}\n"
            "Assigned operation output_contract: "
            f"{json.dumps(output_contract, sort_keys=True, separators=(',', ':'))}\n"
        )
    prompt = (
        "Design a Python tool contract for only the current proposal's assigned "
        "operation, not the whole workflow or sibling operations. Return "
        "only a JSON object with fields description, purpose, inputs, outputs, "
        "functional_requirements, validation_requirements, "
        "error_handling_requirements, dependencies, and test_cases. Each test case "
        "must contain category (normal, boundary, malformed, or adversarial), "
        "inputs (an object passed as keyword arguments), and exactly one of "
        "expected_output or expected_error. Include at least one case in every "
        "category. Normal and boundary inputs must satisfy the input JSON Schema "
        "and have expected_output. Malformed inputs must violate that schema and "
        "have expected_error. Adversarial cases should exercise hostile or extreme "
        "values and may expect either a safe output or an error. expected_error must "
        "be a short required substring of the raised error message; for a missing "
        "required keyword input, use that parameter name because Python may raise "
        "TypeError before run executes. Expected outputs "
        "must conform to the output JSON Schema. For every case with expected_output "
        "calculate the exact result from its inputs and check all arithmetic, counts, "
        "durations, and pairwise results rather than guessing. For every case with "
        "expected_output and a read-path input, include a `files` object mapping "
        "safe relative paths "
        "to UTF-8 text or base64 objects of the form "
        "`{\"encoding\":\"base64\",\"content\":\"...\"}` and set the input path "
        "to the matching key. Every fixture-backed file input must be declared in "
        "`inputs` with `\"format\":\"path\"` and "
        "`\"x-lacuna-path-access\":\"read\"` (or `write` for output paths); do not "
        "use absolute `/tmp` paths. Every declared path input must appear in the "
        "root `required` list because the sandbox supplies only the declared path. "
        "Do not write Python code, tests, "
        "or an oracle. Do not omit test cases. Declare only pinned, supported "
        "runtime packages; prefer no dependencies. Input schema must be a closed "
        "object with described properties. The `dependencies` field is only for "
        "sandbox runtime packages, never capability/tool names or proposal IDs; "
        "capability dependencies are tracked separately. Use `[]` unless a "
        "supported pinned sandbox package is genuinely required. "
        "`inputs` and `outputs` are required JSON Schema objects, and `test_cases` "
        "is a JSON array. Return these native JSON objects and array directly; "
        "do not serialize them into strings. The root of both "
        "`inputs` and `outputs` must include its own non-empty `description` "
        "field; property descriptions do not replace it. "
        f"{_NESTED_DESCRIPTION_GUIDANCE} `inputs` describes "
        "keyword arguments and must define at least one property; `outputs` "
        "describes the returned value and may be an object, array, or another "
        "valid JSON Schema type. These are schemas, not example values; put "
        "examples only in `test_cases`. Every requirement "
        "must be concrete and testable. Reject ambiguity by returning a short "
        "description of the needed contract in purpose and conservative schemas, "
        "not invented behavior. Keep the response concise: use short descriptions "
        "and requirement strings, at least one test case per category, and prefer "
        "one compact representative case per category without redundant variants. "
        "Keep test inputs and expected outputs to the minimum needed to demonstrate "
        "the contract.\n\n"
        f"Response envelope JSON Schema:\n"
        f"{json.dumps(_SPECIFICATION_RESPONSE_SCHEMA, sort_keys=True)}\n\n"
        "The parsed contract is validated against this JSON Schema:\n"
        f"{json.dumps(schema, sort_keys=True)}\n\n"
        f"Objective (workflow context only): {objective}\n"
        f"Current proposal requirement: {requirement}\n"
        f"{_OPERATION_SCOPE_GUIDANCE}\n"
        f"{operation_contracts}"
        "Available capability dependencies (tracked separately; never copy these "
        f"into the `dependencies` package field): {json.dumps(dependency_refs, sort_keys=True)}\n"
        f"Planned tool name: {tool_name}\n"
    )
    system_message = {
        "role": "system",
        "content": "Design a complete, conservative tool contract. Do not generate code.",
    }
    initial_message = {"role": "user", "content": prompt}
    messages = [system_message, initial_message]
    attempt_history = []
    latest_content = ""
    validation_error = ""
    invalid_fields: tuple[str, ...] = ()
    last_error: Exception | None = None
    for attempt in range(1, MAX_SPECIFICATION_DESIGN_ATTEMPTS + 1):
        try:
            response = await call_with_rate_limit_backoff(
                client.chat.completions.create,
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                max_completion_tokens=MAX_SPECIFICATION_COMPLETION_TOKENS,
            )
        except (GroqError, AttributeError, IndexError, TypeError) as exc:
            failed_generation = (
                _failed_json_generation(exc) if isinstance(exc, GroqError) else None
            )
            if failed_generation is not None:
                previous_invalid_fields = invalid_fields
                latest_content = failed_generation
                response_hash = (
                    _sha256(failed_generation) if failed_generation else None
                )
                validation_error = (
                    "Groq rejected the completion with json_validate_failed; "
                    "the generated JSON was malformed or truncated."
                )
                invalid_fields = ("response",)
                attempt_history.append({
                    "attempt": attempt,
                    "response_sha256": response_hash,
                    "validation_outcome": "failed",
                    "diagnostics": [validation_error],
                    "invalid_fields": ["response"],
                })
                last_error = exc
                if attempt < MAX_SPECIFICATION_DESIGN_ATTEMPTS:
                    repair_fields = tuple(dict.fromkeys((
                        *previous_invalid_fields,
                        "inputs",
                        "outputs",
                        "test_cases",
                    )))
                    repair_prompt = (
                        "The previous completion was rejected by Groq's JSON "
                        "validator. Regenerate the complete specification from "
                        "the original requirement and objective. "
                        f"{_OPERATION_SCOPE_GUIDANCE} "
                        f"{_NESTED_DESCRIPTION_GUIDANCE}\n"
                        f"Validation details: {validation_error}\n"
                        f"JSON repair guidance:\n"
                        f"{_json_repair_guidance(repair_fields)}\n"
                        "Conform to the response envelope and parsed contract "
                        "schemas in the original prompt. Include all required "
                        "fields, all four test "
                        "categories, and no null placeholder for an omitted "
                        "test-case result."
                    )
                    messages = [
                        system_message,
                        initial_message,
                        {"role": "user", "content": repair_prompt},
                    ]
                    continue
                break

            diagnostic = (
                provider_error_message(exc)
                if isinstance(exc, GroqError)
                else f"{type(exc).__name__}: {exc}"
            )
            attempt_history.append({
                "attempt": attempt,
                "response_sha256": None,
                "validation_outcome": "provider_error",
                "diagnostics": [diagnostic],
                "invalid_fields": [],
            })
            provenance = {
                "component": "model_specification_designer",
                "model": model,
                "requirement": requirement,
                "objective_sha256": _sha256(objective),
                "dependency_refs": dependency_refs,
                "prompt_sha256": _sha256(prompt),
                "attempt_count": attempt,
                "validation_outcome": "provider_error",
                "attempt_history": attempt_history,
            }
            raise SpecificationDesignError(
                f"Could not generate specification design: {diagnostic}",
                provenance=provenance,
            ) from exc

        try:
            latest_content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            validation_error = (
                "The specification designer returned an invalid response envelope."
            )
            response_hash = None
            invalid_fields = ("response",)
        else:
            response_hash = (
                _sha256(latest_content) if isinstance(latest_content, str) else None
            )
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            if finish_reason == "length":
                validation_error = (
                    "The specification response was truncated at "
                    "max_completion_tokens="
                    f"{MAX_SPECIFICATION_COMPLETION_TOKENS}."
                )
                invalid_fields = ("response",)
            elif not isinstance(latest_content, str) or not latest_content.strip():
                validation_error = (
                    "The specification designer must return a non-empty JSON object."
                )
                invalid_fields = ("response",)
            else:
                try:
                    generated = json.loads(latest_content)
                except json.JSONDecodeError as exc:
                    validation_error = (
                        f"The specification designer returned invalid JSON: {exc.msg}"
                    )
                    invalid_fields = ("response",)
                else:
                    if not isinstance(generated, dict):
                        validation_error = (
                            "The specification designer must return a JSON object."
                        )
                        invalid_fields = ("response",)
                        generated = None
                    else:
                        try:
                            generated = _decode_serialized_fields(generated)
                        except SpecificationDesignError as exc:
                            validation_error = str(exc)
                            invalid_fields = exc.invalid_fields
                            generated = None
                    if generated is not None:
                        generated.update({
                            "tool_name": tool_name,
                            "original_request_reference": objective,
                            "activation_constraint": "inactive_until_explicit",
                            "invention_id": invention_id or "pending-invention",
                            "version": version,
                        })
                        try:
                            from agent_harness.validation.specification_design import (
                                validate_specification_design,
                            )

                            specification, _validation = (
                                validate_specification_design(
                                    generated,
                                    invention_id=(
                                        invention_id or "pending-invention"
                                    ),
                                    version=version,
                                    tool_name=tool_name,
                                    objective=objective,
                                    dependency_refs=dependency_refs,
                                )
                            )
                        except SpecificationDesignError as exc:
                            validation_error = str(exc)
                            invalid_fields = exc.invalid_fields
                        else:
                            attempt_history.append({
                                "attempt": attempt,
                                "response_sha256": response_hash,
                                "validation_outcome": "passed",
                                "diagnostics": [],
                                "invalid_fields": [],
                            })
                            provenance = {
                                "component": "model_specification_designer",
                                "model": model,
                                "requirement": requirement,
                                "objective_sha256": _sha256(objective),
                                "dependency_refs": dependency_refs,
                                "prompt_sha256": _sha256(prompt),
                                "response_sha256": response_hash,
                                "attempt_count": attempt,
                                "validation_outcome": "passed",
                                "attempt_history": attempt_history,
                                "generated_at": datetime.now(timezone.utc).isoformat(),
                            }
                            return specification.model_dump(mode="json"), provenance

        field_feedback = (
            ", ".join(invalid_fields) if invalid_fields else "see validation details"
        )
        attempt_history.append({
            "attempt": attempt,
            "response_sha256": response_hash,
            "validation_outcome": "failed",
            "diagnostics": [validation_error],
            "invalid_fields": list(invalid_fields),
        })
        if attempt < MAX_SPECIFICATION_DESIGN_ATTEMPTS:
            schema_guidance = _schema_repair_guidance(
                invalid_fields,
                validation_error,
            )
            repair_prompt = (
                "The previous candidate failed validation. Regenerate the complete "
                "specification from the original requirement and objective. "
                f"Missing or invalid fields: {field_feedback}. "
                f"Validation details: {validation_error}\n"
                + (
                    f"Field-specific repairs:\n{schema_guidance}\n"
                    if schema_guidance else ""
                )
                + "Conform to the response envelope and parsed contract schemas "
                "in the original prompt. "
                "Include every required field and categorized test case. Return "
                "`inputs` and `outputs` as JSON objects and `test_cases` as a JSON "
                "array directly; put test values only inside `test_cases`. "
                "Use one compact representative case per "
                "required category where possible, avoid redundant variants, and "
                f"keep descriptions, inputs, and expected outputs concise. "
                f"{_OPERATION_SCOPE_GUIDANCE} "
                f"{_NESTED_DESCRIPTION_GUIDANCE}"
            )
            messages = [
                system_message,
                initial_message,
                {"role": "user", "content": repair_prompt},
            ]

    provenance = {
        "component": "model_specification_designer",
        "model": model,
        "requirement": requirement,
        "objective_sha256": _sha256(objective),
        "dependency_refs": dependency_refs,
        "prompt_sha256": _sha256(prompt),
        "response_sha256": (
            _sha256(latest_content) if isinstance(latest_content, str) else None
        ),
        "attempt_count": MAX_SPECIFICATION_DESIGN_ATTEMPTS,
        "validation_outcome": "failed",
        "validation_error": validation_error,
        "attempt_history": attempt_history,
    }
    raise SpecificationDesignError(
        "Generated specification remained invalid after "
        f"{MAX_SPECIFICATION_DESIGN_ATTEMPTS} attempts: {validation_error}",
        invalid_fields=invalid_fields,
        provenance=provenance,
    ) from last_error
