"""Validated, versioned specification for an invented tool."""
from copy import deepcopy
from datetime import datetime, timezone
import keyword
import re
from typing import Any, Literal
import uuid

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY


def path_access_for_schema(schema: dict[str, Any]) -> dict[str, str]:
    """Return the sole authoritative filesystem access declarations for inputs."""
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("Input schema properties must be an object.")

    access_by_field: dict[str, str] = {}
    for name, property_schema in properties.items():
        if not isinstance(property_schema, dict):
            continue
        access = property_schema.get("x-lacuna-path-access")
        is_path = property_schema.get("format") == "path"
        if is_path:
            if property_schema.get("type") != "string":
                raise ValueError(f"Path input '{name}' must have type 'string'.")
            if access not in {"read", "write"}:
                raise ValueError(
                    f"Path input '{name}' requires x-lacuna-path-access='read' or 'write'."
                )
            access_by_field[name] = access
        elif access is not None:
            raise ValueError(
                f"Input '{name}' declares path access but is not formatted as a path."
            )
    return access_by_field


def closed_error_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Allow either the exact success object or a closed {error: string} object."""
    if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
        raise ValueError(
            "Error responses require a closed object output schema."
        )
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        raise ValueError("Error responses require a non-empty object output schema.")
    error_property = {
        "type": "string",
        "description": "A clear explanation of the operation failure.",
    }
    branches = schema.get("oneOf")
    if (
        isinstance(branches, list)
        and any(
            isinstance(branch, dict)
            and branch.get("type") == "object"
            and isinstance(branch.get("properties"), dict)
            and set(branch.get("properties", {})) == {"error"}
            and branch.get("required") == ["error"]
            and branch.get("additionalProperties") is False
            for branch in branches
        )
        and properties.get("error") == error_property
        and schema.get("required") == []
    ):
        return deepcopy(schema)
    if "error" in properties:
        raise ValueError("The output schema already defines an error property.")

    success_schema = deepcopy(schema)
    error_schema = {
        "type": "object",
        "description": "A structured operation error.",
        "properties": {"error": error_property},
        "required": ["error"],
        "additionalProperties": False,
    }
    result = deepcopy(schema)
    result["properties"] = {**deepcopy(properties), "error": error_property}
    result["required"] = []
    result["oneOf"] = [success_schema, error_schema]
    return result


class ToolSpecificationError(ValueError):
    """The request does not yet define a valid implementable tool contract."""

    def __init__(self, message: str, invalid_fields: tuple[str, ...] = ()):
        super().__init__(message)
        self.stage = "specification"
        self.invalid_fields = invalid_fields


def _validate_schema(schema: dict[str, Any], field_name: str) -> dict[str, Any]:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{field_name} is not valid JSON Schema: {exc.message}") from exc
    if not isinstance(schema.get("description"), str) or not schema["description"].strip():
        raise ValueError(f"{field_name}.description must be non-empty")
    if schema.get("type") == "object":
        properties = schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            raise ValueError(f"{field_name}.properties must define at least one property")
        if field_name == "inputs":
            invalid_names = [
                name for name in properties
                if not isinstance(name, str)
                or not name.isidentifier()
                or keyword.iskeyword(name)
            ]
            if invalid_names:
                raise ValueError(
                    "inputs property names must be valid Python identifiers: "
                    f"{invalid_names!r}"
                )
        required = schema.get("required")
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ValueError(f"{field_name}.required must be a list of property names")
        unknown = set(required) - set(properties)
        if unknown:
            raise ValueError(
                f"{field_name}.required references unknown properties: {sorted(unknown)}"
            )
        if not isinstance(schema.get("additionalProperties"), bool):
            raise ValueError(f"{field_name}.additionalProperties must be boolean")

        def validate_schema_children(
            property_schema: dict[str, Any], path: str
        ) -> None:
            nested_properties = property_schema.get("properties", {})
            if not isinstance(nested_properties, dict):
                raise ValueError(f"{path}.properties must be an object")
            for nested_name, nested_schema in nested_properties.items():
                validate_property(
                    nested_schema, f"{path}.properties.{nested_name}"
                )
            items = property_schema.get("items")
            if isinstance(items, dict):
                validate_schema_children(items, f"{path}.items")

        def validate_property(property_schema: Any, path: str) -> None:
            if not isinstance(property_schema, dict) or not property_schema.get("type"):
                raise ValueError(f"{path}.type is required")
            if (
                not isinstance(property_schema.get("description"), str)
                or not property_schema["description"].strip()
            ):
                raise ValueError(f"{path}.description must be non-empty")
            validate_schema_children(property_schema, path)

        for name, property_schema in properties.items():
            validate_property(property_schema, f"{field_name}.properties.{name}")
        if field_name == "inputs":
            path_access = path_access_for_schema(schema)
            optional_paths = set(path_access) - set(required)
            if optional_paths:
                raise ValueError(
                    "inputs path properties must be required: "
                    + ", ".join(sorted(optional_paths))
                )
    return schema


class ToolSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invention_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    description: str
    purpose: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    functional_requirements: list[str]
    validation_requirements: list[str]
    error_handling_requirements: list[str]
    dependencies: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)
    sandbox_restrictions: dict[str, Any] = Field(default_factory=lambda: {
        "network": "disabled",
        "filesystem": "temporary-workspace-only",
        "timeout_seconds": 10,
        "memory_mb": 128,
        "cpu_limit": 1.0,
    })
    network_requirements: list[str] = Field(default_factory=list)
    filesystem_requirements: dict[str, Any] = Field(default_factory=dict)
    test_cases: list[dict[str, Any]] = Field(default_factory=list)
    verification_profile: Literal["png_grayscale", "vcard_normalizer"] | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    original_request_reference: str
    activation_constraint: str = "inactive_until_explicit"

    @model_validator(mode="after")
    def require_png_sandbox_dependency(self) -> "ToolSpecification":
        if self.verification_profile == "png_grayscale":
            pillow_dependencies = [
                dependency for dependency in self.dependencies
                if dependency.lower().startswith("pillow")
            ]
            if pillow_dependencies and pillow_dependencies != [PILLOW_DEPENDENCY]:
                raise ValueError(
                    f"PNG grayscale tools require the pinned dependency "
                    f"{PILLOW_DEPENDENCY!r}"
                )
            if not pillow_dependencies:
                self.dependencies.append(PILLOW_DEPENDENCY)
        return self

    @model_validator(mode="after")
    def validate_canonical_path_permissions(self) -> "ToolSpecification":
        path_access = path_access_for_schema(self.inputs)
        if self.verification_profile == "png_grayscale":
            access_modes = list(path_access.values())
            if access_modes.count("read") != 1 or access_modes.count("write") != 1:
                raise ValueError(
                    "PNG grayscale tools require exactly one read path and one write path."
                )
        if self.filesystem_requirements:
            raise ValueError(
                "filesystem_requirements is not an access grant; declare filesystem "
                "access on each input with x-lacuna-path-access."
            )
        if self.permissions:
            raise ValueError(
                "Global filesystem permissions are not supported; declare access "
                "on each input with x-lacuna-path-access."
            )
        return self

    @field_validator("tool_name")
    @classmethod
    def valid_python_tool_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("tool_name must be a valid Python identifier")
        return value

    @field_validator("description", "purpose", mode="before")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("value must not be empty")
        return value.strip()

    @field_validator("original_request_reference", mode="before")
    @classmethod
    def preserve_original_request(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("original request must not be empty")
        return value

    @field_validator("inputs")
    @classmethod
    def valid_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict) or value.get("type") != "object":
            raise ValueError("inputs.type must be object")
        return _validate_schema(value, "inputs")

    @field_validator("outputs")
    @classmethod
    def valid_output_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("outputs must be a JSON Schema object")
        return _validate_schema(value, "outputs")

    @field_validator(
        "functional_requirements",
        "validation_requirements",
        "error_handling_requirements",
    )
    @classmethod
    def non_empty_requirements(cls, value: list[str]) -> list[str]:
        if not value or any(not item.strip() for item in value):
            raise ValueError("must contain non-empty requirements")
        return value

    @field_validator("activation_constraint")
    @classmethod
    def safe_activation_constraint(cls, value: str) -> str:
        if value not in {
            "inactive_until_explicit",
            "activation_may_be_requested_later",
        }:
            raise ValueError("activation constraint must prohibit implicit activation")
        return value

    @property
    def input_schema(self) -> dict[str, Any]:
        return self.inputs

    @property
    def output_schema(self) -> dict[str, Any]:
        return self.outputs

    def missing_information(self) -> list[str]:
        missing: list[str] = []
        if not self.tool_name.strip():
            missing.append("tool name")
        if not self.description.strip():
            missing.append("description")
        if not self.purpose.strip():
            missing.append("purpose")
        if not self.inputs.get("properties"):
            missing.append("input schema")
        if not self.outputs:
            missing.append("output schema")
        if not self.functional_requirements:
            missing.append("functional requirements")
        if not self.validation_requirements:
            missing.append("validation requirements")
        if not self.error_handling_requirements:
            missing.append("error-handling requirements")
        return missing
