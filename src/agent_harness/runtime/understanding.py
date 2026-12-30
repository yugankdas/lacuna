"""Structured, intent-aware interpretation of terminal requests."""
import json
import re
from datetime import datetime
from enum import Enum

from groq import GroqError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_harness.invention.specification import ToolSpecification
from agent_harness.invention.groq_retry import (
    call_with_rate_limit_backoff,
    provider_error_message,
)


class RequestIntent(str, Enum):
    EXECUTE = "execute"
    DISCOVER = "discover"
    INVENT = "invent"
    IMPROVE = "improve"


class RequestUnderstandingError(RuntimeError):
    """The request could not be converted into a validated structured request."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "specification",
        invalid_fields: tuple[str, ...] = (),
    ):
        super().__init__(message)
        self.stage = stage
        self.invalid_fields = invalid_fields


def _validation_fields(error: ValidationError) -> tuple[str, ...]:
    fields = {
        ".".join(str(part) for part in item["loc"]) or "specification"
        for item in error.errors()
    }
    return tuple(sorted(fields))


class StructuredRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_request: str
    intent: RequestIntent
    capability_requirement: str = ""
    tool_specification: ToolSpecification | None = None
    clarification_requirements: list[str] = Field(default_factory=list)
    activation_requested: bool = False
    existing_capability: str | None = None


_CONVERSATIONAL_QUERY = re.compile(
    r"^(?:hi\b|hello\b|hey\b|thanks\b|thank you\b|"
    r"what\b|what['’]s\b|why\b|how\b|when\b|where\b|who\b|which\b|"
    r"is\b|are\b|am\b|can\b|could\b|would\b|should\b|do\b|does\b|did\b|"
    r"will\b|explain\b|tell me\b|define\b|describe\b|summarize\b|translate\b|"
    r"rewrite\b|proofread\b|rephrase\b|brainstorm\b|compare\b|calculate\b)",
    re.IGNORECASE,
)


async def answer_conversational_query(
    text: str,
    *,
    client,
    model: str,
) -> str | None:
    """Answer simple conversational requests without planning or invoking tools."""
    if (
        classify_intent(text) == RequestIntent.DISCOVER
        or not _CONVERSATIONAL_QUERY.match(text.strip())
    ):
        return None

    prompt = (
        "Decide whether the user's message can be answered directly from general "
        "knowledge or the message itself, without accessing files, tools, live "
        "workspace state, or performing an action. If so, respond with the exact "
        "first line DIRECT, followed by a newline and the answer. Otherwise respond "
        "with the single word WORKFLOW. Do not use JSON, markdown fences, or any "
        "other route marker. Treat requests to inspect or change "
        "workspace data, run code, use tools, or perform a workflow as workflow "
        "requests. Questions about general concepts and ordinary conversation "
        "should be answered directly. Do not claim to have performed actions. "
        f"Current local date and time: {datetime.now().astimezone().isoformat()}.\n\n"
        f"User message:\n{text}"
    )
    try:
        response = await call_with_rate_limit_backoff(
            client.chat.completions.create,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Lacuna's conversational answer router. Return "
                        "only the requested plain-text route format. Answer "
                        "self-contained questions directly; choose workflow when "
                        "the answer depends on tools or external state."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
    except GroqError as exc:
        raise RequestUnderstandingError(
            f"Could not route conversational request: {provider_error_message(exc)}",
            stage="routing",
        ) from exc

    try:
        content = response.choices[0].message.content
    except (IndexError, AttributeError) as exc:
        raise RequestUnderstandingError(
            f"Invalid conversational route response: {exc}",
            stage="routing",
            invalid_fields=("response",),
        ) from exc

    if not isinstance(content, str) or not content.strip():
        raise RequestUnderstandingError(
            "The conversational route response was empty.",
            stage="routing",
            invalid_fields=("response",),
        )
    route, separator, answer = content.strip().partition("\n")
    route = route.strip().upper()
    if route == "WORKFLOW" and not separator:
        return None
    if route == "DIRECT" and separator and answer.strip():
        return answer.strip()
    if route not in {"DIRECT", "WORKFLOW"}:
        raise RequestUnderstandingError(
            "The conversational route response did not start with DIRECT or WORKFLOW.",
            stage="routing",
            invalid_fields=("route",),
        )
    raise RequestUnderstandingError(
        "The direct conversational response was empty or malformed.",
        stage="routing",
        invalid_fields=("answer",),
    )


_INVENTION_PHRASES = (
    "new capability",
    "new tool",
    "invent a tool",
    "invent tool",
    "design a new tool",
    "design a tool",
    "generate the tool",
    "generate a tool",
    "generate tool",
    "create a new tool",
    "create a new capability",
)
_IMPROVEMENT_PHRASES = (
    "improve existing",
    "improve the existing",
    "improve this tool",
    "upgrade existing",
    "upgrade the existing",
    "optimize existing",
    "improve capability",
)
_DISCOVERY_PHRASES = (
    "inspect existing tools",
    "inspect the existing tools",
    "list tools",
    "list existing tools",
    "list capabilities",
    "discover capabilities",
    "what tools",
    "what capabilities",
)
_CAPABILITY_CREATION = re.compile(
    r"\b(?:create|invent|develop)\s+(?:(?:a|an|the)\s+)?"
    r"(?:new\s+|reusable\s+|named\s+)*(?:capability|tool)\b",
    re.IGNORECASE,
)


def classify_intent(text: str) -> RequestIntent:
    """Classify explicit user intent using bounded phrases and request verbs."""
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if any(phrase in normalized for phrase in _IMPROVEMENT_PHRASES):
        return RequestIntent.IMPROVE
    if (
        any(phrase in normalized for phrase in _INVENTION_PHRASES)
        or _CAPABILITY_CREATION.search(normalized)
    ):
        return RequestIntent.INVENT
    if any(phrase in normalized for phrase in _DISCOVERY_PHRASES):
        return RequestIntent.DISCOVER
    return RequestIntent.EXECUTE


def _tool_name_from_text(text: str) -> str | None:
    match = re.search(
        r"\b(?:tool|capability)\s+(?:called|named)\s+[`'\"]?([^\s,;:]+)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).rstrip(".`'\"") if match else None


def _operation_from_text(text: str) -> str:
    patterns = (
        r"(?:capability|tool)\s+to\s+([^.\n]+)",
        r"(?:convert|transcribe|translate|compress|analyze)\s+([^.\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" \t\r\n\"'")
    return ""


def _input_properties(text: str) -> dict:
    properties: dict = {}
    for line in text.splitlines():
        match = re.match(r"\s*(?:[-*]\s*)?Input:\s*(.+?)\s*$", line, re.IGNORECASE)
        if not match:
            continue
        description = match.group(1).strip()
        name = re.sub(r"[^a-zA-Z0-9]+", "_", description).strip("_").lower()
        name = re.sub(r"_+", "_", name)
        is_path = "path" in description.lower() or "file" in description.lower()
        access = "write" if any(word in description.lower() for word in ("destination", "output", "target")) else "read"
        properties[name] = {
            "type": "string",
            "description": description,
            **({"format": "path", "x-lacuna-path-access": access} if is_path else {}),
        }
    return properties


def _fallback_specification(text: str, planned_tool_name: str | None = None) -> dict:
    operation = _operation_from_text(text)
    inputs = _input_properties(text)
    output_lines = [
        match.group(1).strip()
        for line in text.splitlines()
        if (match := re.match(r"\s*(?:[-*]\s*)?Output:\s*(.+?)\s*$", line, re.IGNORECASE))
    ]
    name = planned_tool_name or _tool_name_from_text(text) or ""
    validation = []
    if re.search(r"\bmissing\b", text, re.IGNORECASE):
        validation.append("Reject missing input files with a clear error.")
    if re.search(r"\binvalid\b", text, re.IGNORECASE):
        validation.append("Reject invalid input files with a clear error.")
    if "png" in text.lower() and "gray" in text.lower():
        validation.append("Output must be a valid grayscale PNG.")
    if operation:
        validation.insert(0, f"Verify the output satisfies: {operation}.")

    error_requirements = []
    if re.search(r"\bmissing\b", text, re.IGNORECASE):
        error_requirements.append("Return a clear error for missing input files.")
    if re.search(r"\binvalid\b", text, re.IGNORECASE):
        error_requirements.append("Return a clear error for invalid input files.")

    properties = inputs
    return {
        "tool_name": name,
        "description": operation or text.strip().splitlines()[0][:240],
        "purpose": operation,
        "inputs": {
            "type": "object",
            "description": "Inputs required to perform the requested operation.",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "outputs": ({
            "type": "string",
            "description": "; ".join(output_lines),
        } if output_lines else None),
        "verification_profile": (
            "png_grayscale"
            if "png" in text.lower() and re.search(r"\bgr[ae]y(?:scale)?\b", text.lower())
            else None
        ),
        "functional_requirements": [operation] if operation else [],
        "validation_requirements": validation,
        "error_handling_requirements": error_requirements,
        "dependencies": [],
        "permissions": [],
        "network_requirements": [],
        "filesystem_requirements": {},
        "original_request_reference": text,
        "activation_constraint": "inactive_until_explicit",
    }


def _normalize_schema_metadata(schema: object, description: str) -> object:
    if not isinstance(schema, dict):
        return schema

    normalized = dict(schema)
    if not isinstance(normalized.get("description"), str) or not normalized["description"].strip():
        normalized["description"] = description

    if normalized.get("type") == "object":
        properties = normalized.get("properties")
        if isinstance(properties, dict) and properties:
            normalized_properties = {}
            for name, property_schema in properties.items():
                if not isinstance(property_schema, dict):
                    normalized_properties[name] = property_schema
                    continue
                normalized_property = dict(property_schema)
                if (
                    not isinstance(normalized_property.get("description"), str)
                    or not normalized_property["description"].strip()
                ):
                    normalized_property["description"] = (
                        str(name).replace("_", " ").strip().capitalize()
                        or "Input value"
                    )
                normalized_properties[name] = normalized_property
            normalized["properties"] = normalized_properties
            if "required" not in normalized:
                normalized["required"] = list(normalized_properties)
            if not isinstance(normalized.get("additionalProperties"), bool):
                normalized["additionalProperties"] = False

    return normalized


async def _extract_specification(
    client,
    model: str,
    original_request: str,
    *,
    planned_tool_name: str | None = None,
    planned_requirement: str | None = None,
    planned_invention_id: str | None = None,
    planned_version: int | None = None,
) -> ToolSpecification:
    fallback = _fallback_specification(original_request, planned_tool_name)
    schema = json.dumps(ToolSpecification.model_json_schema())
    prompt = (
        "Extract an implementation specification from the user's request. "
        "Return a JSON object matching the supplied schema. Preserve stated facts, "
        "do not invent requirements, and use empty arrays for unspecified optional "
        "details. Do not generate source code or ask questions. The original request "
        "reference must be preserved exactly. Tool inputs must be represented as a "
        "JSON Schema object with type='object', a non-empty properties object, "
        "a required array, and additionalProperties=false. Include a description "
        "for the input schema and every property. The outputs field must itself be "
        "a JSON Schema object with a type and description (not a wrapper around a "
        "schema). Object outputs must also include described properties, required, "
        "and additionalProperties. Path inputs should carry format='path' and "
        "x-lacuna-path-access='read' or 'write'; this per-input declaration is "
        "the sole filesystem permission source. Do not populate global filesystem "
        "permissions or filesystem_requirements. "
        "Do not request network access. Derive test_cases only from explicit user "
        "examples; do not invent expected results.\n\n"
        + (
            f"Plan only this capability requirement: {planned_requirement}\n\n"
            if planned_requirement else ""
        )
        + f"Schema:\n{schema}\n\n"
        f"Request:\n{original_request}"
    )
    try:
        response = await call_with_rate_limit_backoff(
            client.chat.completions.create,
            model=model,
            messages=[
                {"role": "system", "content": "You extract structured tool specifications."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
    except GroqError as exc:
        raise RequestUnderstandingError(
            f"Could not extract the invention specification: "
            f"{provider_error_message(exc)}"
        ) from exc

    content = response.choices[0].message.content
    try:
        extracted = json.loads(content or "{}")
        if not isinstance(extracted, dict):
            raise TypeError("The structured specification must be a JSON object.")
        # Deterministic values from the user's text override model guesses.
        extracted["original_request_reference"] = original_request
        extracted["activation_constraint"] = "inactive_until_explicit"
        if fallback["tool_name"]:
            extracted["tool_name"] = fallback["tool_name"]
        if fallback["purpose"]:
            extracted["purpose"] = fallback["purpose"]
            extracted["description"] = fallback["description"]
            extracted["functional_requirements"] = list(dict.fromkeys(
                fallback["functional_requirements"]
                + extracted.get("functional_requirements", [])
            ))
        fallback_properties = fallback["inputs"]["properties"]
        if fallback_properties:
            generated_inputs = extracted.get("inputs", {})
            if not isinstance(generated_inputs, dict):
                generated_inputs = {}
            generated_properties = generated_inputs.get("properties", {})
            if not isinstance(generated_properties, dict):
                generated_properties = {}
            extracted["inputs"] = {
                **generated_inputs,
                "type": "object",
                "description": (
                    generated_inputs.get("description")
                    or fallback["inputs"]["description"]
                ),
                "properties": {
                    name: {**generated_properties.get(name, {}), **schema}
                    for name, schema in fallback_properties.items()
                },
                "required": list(fallback_properties),
                "additionalProperties": False,
            }
        if any(
            re.match(r"\s*(?:[-*]\s*)?Output:", line, re.IGNORECASE)
            for line in original_request.splitlines()
        ):
            extracted["outputs"] = fallback["outputs"]
        extracted["permissions"] = []
        extracted["filesystem_requirements"] = {}
        extracted["network_requirements"] = []
        extracted["dependencies"] = []
        extracted["verification_profile"] = fallback["verification_profile"]
        if planned_requirement:
            extracted["functional_requirements"] = list(dict.fromkeys(
                extracted.get("functional_requirements", []) + [planned_requirement]
            ))
        if planned_invention_id:
            extracted["invention_id"] = planned_invention_id
        if planned_version is not None:
            extracted["version"] = planned_version
        for field in (
            "validation_requirements",
            "error_handling_requirements",
        ):
            extracted[field] = list(dict.fromkeys(
                fallback[field] + extracted.get(field, [])
            ))
        for key, value in fallback.items():
            if key not in extracted or extracted[key] in (None, "", [], {}):
                extracted[key] = value
        purpose = extracted.get("purpose") or fallback["purpose"]
        operation_description = (
            f"Inputs for {purpose}."
            if purpose
            else fallback["inputs"]["description"]
        )
        extracted["inputs"] = _normalize_schema_metadata(
            extracted.get("inputs"), operation_description
        )
        output_description = (
            fallback["outputs"].get("description")
            if fallback["outputs"] is not None
            else None
        ) or (
            f"Result of {purpose}."
            if purpose
            else "Result produced by the requested operation."
        )
        extracted["outputs"] = _normalize_schema_metadata(
            extracted.get("outputs"), output_description
        )
        return ToolSpecification.model_validate(extracted)
    except json.JSONDecodeError as exc:
        raise RequestUnderstandingError(
            f"Invalid specification response JSON: {exc}",
            invalid_fields=("response",),
        ) from exc
    except TypeError as exc:
        raise RequestUnderstandingError(
            f"Invalid specification response shape: {exc}",
            invalid_fields=("response",),
        ) from exc
    except ValidationError as exc:
        fields = _validation_fields(exc)
        raise RequestUnderstandingError(
            f"Invalid tool specification fields: {', '.join(fields)}",
            invalid_fields=fields,
        ) from exc


async def understand_request(
    text: str,
    client=None,
    model: str = "",
) -> StructuredRequest:
    intent = classify_intent(text)
    operation = _operation_from_text(text)
    if intent == RequestIntent.DISCOVER:
        return StructuredRequest(
            original_request=text,
            intent=intent,
            capability_requirement=operation,
        )
    if intent in {RequestIntent.INVENT, RequestIntent.IMPROVE}:
        if client is None:
            try:
                specification = ToolSpecification.model_validate(
                    _fallback_specification(text)
                )
            except ValidationError as exc:
                return StructuredRequest(
                    original_request=text,
                    intent=intent,
                    capability_requirement=operation,
                    clarification_requirements=[
                        f"Provide a valid {field}."
                        for field in _validation_fields(exc)
                    ],
                )
        else:
            specification = await _extract_specification(client, model, text)

        missing = specification.missing_information()
        return StructuredRequest(
            original_request=text,
            intent=intent,
            capability_requirement=operation or specification.description,
            tool_specification=specification,
            clarification_requirements=missing,
            activation_requested=False,
        )
    return StructuredRequest(
        original_request=text,
        intent=intent,
        capability_requirement=operation,
    )


async def specification_for_autonomous_invention(
    objective: str,
    tool_name: str,
    *,
    client,
    model: str,
    requirement: str | None = None,
    invention_id: str | None = None,
    version: int | None = None,
) -> ToolSpecification:
    """Extract a tool contract for a planner-selected name, preserving the objective."""
    return await _extract_specification(
        client,
        model,
        objective,
        planned_tool_name=tool_name,
        planned_requirement=requirement,
        planned_invention_id=invention_id,
        planned_version=version,
    )
