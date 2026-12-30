"""Deterministic validation of model-proposed semantic operation graphs."""
from dataclasses import dataclass, field
import re
import unicodedata

from jsonschema import Draft202012Validator, SchemaError

from agent_harness.planning.models import (
    InputBindingSource,
    ObjectiveAnalysis,
    OperationInputBinding,
    OperationType,
    Subtask,
    TaskInput,
    TaskInputDataType,
    TaskInputOrigin,
)

_STOP_WORDS = {
    "a", "an", "and", "as", "by", "for", "from", "in", "into", "it", "of",
    "on", "or", "the", "then", "to", "with",
}
_ACTION_FORMS = {
    "read": {"read", "reads", "reading"},
    "write": {"write", "writes", "wrote", "written", "writing"},
    "list": {"list", "lists", "listing", "listed"},
    "analyze": {"analyze", "analyzes", "analyzed", "analyzing"},
    "calculate": {"calculate", "calculates", "calculated", "calculating"},
    "classify": {"classify", "classifies", "classified", "classifying"},
    "compare": {"compare", "compares", "compared", "comparing"},
    "convert": {"convert", "converts", "converted", "converting"},
    "create": {"create", "creates", "created", "creating"},
    "deduplicate": {
        "deduplicate", "deduplicates", "deduplicated", "deduplicating",
    },
    "extract": {"extract", "extracts", "extracted", "extracting"},
    "filter": {"filter", "filters", "filtered", "filtering"},
    "generate": {"generate", "generates", "generated", "generating"},
    "identify": {"identify", "identifies", "identified", "identifying"},
    "merge": {"merge", "merges", "merged", "merging"},
    "normalize": {"normalize", "normalizes", "normalized", "normalizing"},
    "parse": {"parse", "parses", "parsed", "parsing"},
    "profile": {"profile", "profiles", "profiled", "profiling"},
    "rank": {"rank", "ranks", "ranked", "ranking"},
    "recommend": {"recommend", "recommends", "recommended", "recommending"},
    "save": {"save", "saves", "saved", "saving"},
    "select": {"select", "selects", "selected", "selecting"},
    "serialize": {
        "serialize", "serializes", "serialized", "serializing",
    },
    "sort": {"sort", "sorts", "sorted", "sorting"},
    "summarize": {
        "summarize", "summarizes", "summarized", "summarizing",
    },
    "translate": {"translate", "translates", "translated", "translating"},
    "validate": {"validate", "validates", "validated", "validating"},
}
_META_OBJECTS = {
    "approval", "approvals", "batch", "capability", "capabilities",
    "dependency", "dependencies", "invention", "inventions", "proposal",
    "proposals", "workflow", "workflows",
}
_ACTION_TO_LEMMA = {
    form: lemma for lemma, forms in _ACTION_FORMS.items() for form in forms
}


@dataclass
class PlanValidationResult:
    status: str
    errors: list[str] = field(default_factory=list)
    ordered_subtasks: list[Subtask] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.status == "passed"


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = "".join(
        "-" if unicodedata.category(char) == "Pd" else char
        for char in normalized
    )
    return " ".join(re.sub(r"\s+", " ", normalized).split())


def _terms(value: str) -> set[str]:
    return {
        item for item in re.findall(r"[a-z0-9]+", value.casefold())
        if len(item) > 2 and item not in _STOP_WORDS
    }


def _requested_actions(objective: str) -> list[tuple[str, str]]:
    actions = []
    tokens = list(re.finditer(r"\b[a-z]+\b", objective, re.IGNORECASE))
    for index, match in enumerate(tokens):
        lemma = _ACTION_TO_LEMMA.get(match.group(0).casefold())
        if lemma is None:
            continue
        token = match.group(0).casefold()
        prefix = objective[max(0, match.start() - 20):match.start()].casefold()
        if token.endswith(("ed", "ing")) and re.search(
            r"\b(?:a|an|the|into|while|with|of|their|its)\s+$", prefix
        ):
            continue
        tail = objective[match.end():]
        tail = re.split(r"[,.;!?]|\b(?:and|then|or)\b", tail, maxsplit=1)[0]
        if set(_terms(tail)) & _META_OBJECTS:
            continue
        actions.append((lemma, match.group(0)))
    return actions


def _validate_schema(subtask: Subtask, name: str, errors: list[str]) -> None:
    contract = getattr(subtask, f"{name}_contract")
    if not contract.description.strip():
        errors.append(f"{subtask.subtask_id}: {name} contract description is empty")
    if not isinstance(contract.schema, dict) or not contract.schema:
        errors.append(f"{subtask.subtask_id}: {name} contract schema is missing")
        return
    try:
        Draft202012Validator.check_schema(contract.schema)
    except SchemaError as exc:
        errors.append(
            f"{subtask.subtask_id}: invalid {name} contract schema: {exc.message}"
        )
        return
    if name == "input" and (
        contract.schema.get("type") != "object"
        or contract.schema.get("additionalProperties") is not False
    ):
        errors.append(
            f"{subtask.subtask_id}: input contract must use a closed object schema"
        )


def _type_set(schema: dict) -> set[str] | None:
    if not isinstance(schema, dict):
        return None
    value = schema.get("type")
    if isinstance(value, str):
        return {value}
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return set(value)
    return None


def _types_compatible(source_schema: dict, target_schema: dict) -> bool:
    source_types = _type_set(source_schema)
    target_types = _type_set(target_schema)
    if not source_types or not target_types:
        return False
    target_format = target_schema.get("format")
    if target_format and source_schema.get("format") != target_format:
        return False
    return all(
        source_type in target_types
        or (source_type == "integer" and "number" in target_types)
        for source_type in source_types
    )


_TASK_INPUT_CONSTRAINT_KEYS = {
    "format", "pattern", "minLength", "maxLength", "minimum", "maximum",
    "minItems", "maxItems", "uniqueItems", "enum", "allowed_extensions",
}


def _task_input_schema(task_input: TaskInput) -> dict:
    constraints = task_input.constraints
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be an object")
    unsupported = set(constraints) - _TASK_INPUT_CONSTRAINT_KEYS
    if unsupported:
        raise ValueError(
            "unsupported constraints: " + ", ".join(sorted(unsupported))
        )
    schema = {"type": task_input.data_type.json_schema_type}
    if task_input.data_type == TaskInputDataType.FILE_PATH:
        schema["format"] = "path"
    schema.update({
        key: value
        for key, value in constraints.items()
        if key != "allowed_extensions"
    })
    extensions = constraints.get("allowed_extensions", [])
    if "allowed_extensions" in constraints and (
        not isinstance(extensions, list) or not extensions
    ):
        raise ValueError("allowed_extensions must be a non-empty list")
    if not isinstance(extensions, list) or any(
        not isinstance(item, str)
        or not re.fullmatch(r"\.[A-Za-z0-9]+", item)
        for item in extensions
    ):
        raise ValueError(
            "allowed_extensions must contain file extensions such as '.ics'"
        )
    Draft202012Validator.check_schema(schema)
    return schema


def _validate_task_inputs(
    objective: str,
    analysis: ObjectiveAnalysis,
    task_inputs: list[TaskInput],
    errors: list[str],
) -> None:
    by_id: dict[str, TaskInput] = {}
    resolved_workspace_paths = set(analysis.resolved_inputs.values())
    for task_input in task_inputs:
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", task_input.input_id):
            errors.append(
                f"Task input ID {task_input.input_id!r} is not a stable identifier."
            )
        if task_input.input_id in by_id:
            errors.append(f"Task input ID {task_input.input_id!r} is duplicated.")
        by_id[task_input.input_id] = task_input
        if not task_input.description.strip():
            errors.append(f"Task input {task_input.input_id!r} has no description.")
        if not isinstance(task_input.required, bool):
            errors.append(f"Task input {task_input.input_id!r} has invalid required status.")
        try:
            _task_input_schema(task_input)
        except (TypeError, ValueError, SchemaError) as exc:
            errors.append(
                f"Task input {task_input.input_id!r} has invalid type or "
                f"constraints: {exc}"
            )
        if task_input.origin == TaskInputOrigin.EXTERNAL:
            if task_input.resource_path is not None:
                errors.append(
                    f"External task input {task_input.input_id!r} must not claim "
                    "an existing workspace resource path."
                )
        elif task_input.origin == TaskInputOrigin.WORKSPACE_RESOURCE:
            if task_input.data_type != TaskInputDataType.FILE_PATH:
                errors.append(
                    f"Workspace resource {task_input.input_id!r} must have "
                    "file_path data type."
                )
            if (
                not task_input.resource_path
                or task_input.resource_path not in resolved_workspace_paths
            ):
                errors.append(
                    f"Workspace resource {task_input.input_id!r} must reference "
                    "a path present in ObjectiveAnalysis.resolved_inputs."
                )
        if not task_input.source_evidence:
            errors.append(
                f"Task input {task_input.input_id!r} has no source evidence."
            )
        for quote in task_input.source_evidence:
            if _normalize(quote) not in _normalize(objective):
                errors.append(
                    f"Task input {task_input.input_id!r} source evidence "
                    f"{quote!r} is not a normalized substring of the objective."
                )


def _available_dependency_outputs(
    subtask: Subtask,
    subtasks_by_id: dict[str, Subtask],
) -> str:
    outputs = []
    for dependency in subtask.dependencies:
        producer = subtasks_by_id.get(dependency)
        if producer is None:
            continue
        output_schema = producer.output_contract.schema
        properties = (
            output_schema.get("properties", {})
            if isinstance(output_schema, dict)
            else {}
        )
        if not isinstance(properties, dict):
            properties = {}
        rendered = ", ".join(
            (
                f"{name} ({spec.get('type', 'unspecified')})"
                if isinstance(spec, dict)
                else f"{name} (unspecified)"
            )
            for name, spec in sorted(properties.items())
        ) or "none"
        outputs.append(f"{dependency}: {rendered}")
    return "; ".join(outputs) or "none"


def _check_contract_compatibility(
    subtasks_by_id: dict[str, Subtask],
    task_inputs: list[TaskInput],
    errors: list[str],
) -> None:
    task_inputs_by_id = {item.input_id: item for item in task_inputs}
    for subtask in subtasks_by_id.values():
        input_schema = subtask.input_contract.schema
        input_properties = (
            input_schema.get("properties", {})
            if isinstance(input_schema, dict)
            else {}
        )
        required_inputs = (
            input_schema.get("required", [])
            if isinstance(input_schema, dict)
            else []
        )
        if not isinstance(input_properties, dict):
            input_properties = {}
        if not isinstance(required_inputs, list):
            required_inputs = []
        bindings_by_property: dict[str, list[OperationInputBinding]] = {}
        for binding in subtask.input_contract.input_bindings:
            bindings_by_property.setdefault(binding.input_property, []).append(binding)
        for property_name, bindings in bindings_by_property.items():
            if len(bindings) > 1:
                errors.append(
                    f"{subtask.subtask_id}: input field {property_name!r} has "
                    "multiple source bindings; exactly one is allowed"
                )
                continue
            binding = bindings[0]
            if property_name not in input_properties:
                errors.append(
                    f"{subtask.subtask_id}: binding targets undeclared input "
                    f"property {property_name!r}"
                )
                continue
            target_schema = input_properties[property_name]
            if binding.source_type == InputBindingSource.TASK_INPUT:
                task_input = task_inputs_by_id.get(binding.source_id)
                if task_input is None:
                    errors.append(
                        f"{subtask.subtask_id}: input field {property_name!r} "
                        f"binds to undeclared task input {binding.source_id!r}; "
                        "declared task inputs: "
                        + (", ".join(sorted(task_inputs_by_id)) or "none")
                    )
                    continue
                if binding.source_property is not None:
                    errors.append(
                        f"{subtask.subtask_id}: task-input binding "
                        f"{binding.source_id!r} must not name source_property"
                    )
                    continue
                if property_name in required_inputs and not task_input.required:
                    errors.append(
                        f"{subtask.subtask_id}: required input field "
                        f"{property_name!r} is bound to optional task input "
                        f"{task_input.input_id!r}"
                    )
                try:
                    source_schema = _task_input_schema(task_input)
                except (TypeError, ValueError, SchemaError) as exc:
                    errors.append(
                        f"Task input {task_input.input_id!r} has invalid "
                        f"constraints: {exc}"
                    )
                    continue
            elif binding.source_type == InputBindingSource.OPERATION_OUTPUT:
                if not binding.source_property:
                    errors.append(
                        f"{subtask.subtask_id}: operation-output binding for "
                        f"{property_name!r} must name an exact source_property"
                    )
                    continue
                producer = subtasks_by_id.get(binding.source_id)
                if producer is None:
                    errors.append(
                        f"{subtask.subtask_id}: input field {property_name!r} "
                        f"binds to nonexistent operation {binding.source_id!r}"
                    )
                    continue
                if binding.source_id not in subtask.dependencies:
                    errors.append(
                        f"{subtask.subtask_id}: output binding for "
                        f"{property_name!r} references {binding.source_id!r}, "
                        "which is not a declared dependency"
                    )
                    continue
                output_schema = producer.output_contract.schema
                output_properties = (
                    output_schema.get("properties", {})
                    if isinstance(output_schema, dict)
                    else {}
                )
                if not isinstance(output_properties, dict):
                    output_properties = {}
                source_property = binding.source_property
                if source_property not in output_properties:
                    available = ", ".join(sorted(output_properties)) or "none"
                    errors.append(
                        f"{subtask.subtask_id}: input field {property_name!r} "
                        f"expects output {binding.source_id!r}.{source_property}, "
                        f"but that property is not declared; available outputs: "
                        f"{available}"
                    )
                    continue
                if (
                    property_name in required_inputs
                    and source_property not in output_schema.get("required", [])
                ):
                    errors.append(
                        f"{subtask.subtask_id}: bound output "
                        f"{binding.source_id!r}.{source_property} is optional, "
                        f"but input field {property_name!r} is required"
                    )
                source_schema = output_properties[source_property]
            else:
                errors.append(
                    f"{subtask.subtask_id}: input field {property_name!r} has "
                    f"unsupported source type {binding.source_type!r}"
                )
                continue
            if not isinstance(source_schema, dict) or not isinstance(
                target_schema, dict
            ):
                errors.append(
                    f"{subtask.subtask_id}: source and destination schemas for "
                    f"input field {property_name!r} must be JSON Schema objects"
                )
                continue
            if not _types_compatible(source_schema, target_schema):
                source_type = source_schema.get("type", "unspecified")
                target_type = target_schema.get("type", "unspecified")
                if (
                    _type_set(source_schema) == _type_set(target_schema)
                    and target_schema.get("format")
                ):
                    errors.append(
                        f"{subtask.subtask_id}: source for input field "
                        f"{property_name!r} has incompatible format "
                        f"{source_schema.get('format')!r}; expected "
                        f"{target_schema['format']!r}"
                    )
                else:
                    errors.append(
                        f"{subtask.subtask_id}: source for input field "
                        f"{property_name!r} has incompatible type "
                        f"{source_type!r}; expected {target_type!r}"
                    )

        for property_name in required_inputs:
            if len(bindings_by_property.get(property_name, [])) == 0:
                errors.append(
                    f"{subtask.subtask_id}: required input field "
                    f"{property_name!r} has no explicit source binding; expected "
                    "a declared task input or a declared dependency output. "
                    f"Declared task inputs: "
                    f"{', '.join(sorted(task_inputs_by_id)) or 'none'}. "
                    "Available dependency outputs: "
                    f"{_available_dependency_outputs(subtask, subtasks_by_id)}"
                )


def validate_plan(
    objective: str,
    analysis: ObjectiveAnalysis,
    subtasks: list[Subtask],
    task_inputs: list[TaskInput] | None = None,
) -> PlanValidationResult:
    errors: list[str] = []
    if not subtasks:
        return PlanValidationResult("failed", ["The operation graph is empty."])
    declared_task_inputs = (
        analysis.task_inputs if task_inputs is None else task_inputs
    )
    _validate_task_inputs(objective, analysis, declared_task_inputs, errors)

    by_id = {item.subtask_id: item for item in subtasks}
    if len(by_id) != len(subtasks):
        errors.append("Operation IDs must be unique.")

    for subtask in subtasks:
        if not subtask.description.strip():
            errors.append(f"{subtask.subtask_id}: description is empty")
        if not subtask.expected_outcome.strip():
            errors.append(f"{subtask.subtask_id}: expected outcome is empty")
        if not isinstance(subtask.operation_type, OperationType):
            errors.append(f"{subtask.subtask_id}: unsupported operation type")
        operation_requirements = (
            subtask.reasoning_operations
            if subtask.operation_type == OperationType.MODEL_REASONING
            else subtask.requirements
        )
        if not operation_requirements or any(
            not isinstance(item, str) or not item.strip()
            for item in operation_requirements
        ):
            errors.append(f"{subtask.subtask_id}: operation requirements are missing")
        if any(
            not isinstance(item, str) or not item.strip()
            for item in subtask.execution_constraints
        ):
            errors.append(
                f"{subtask.subtask_id}: execution constraints must be non-empty text"
            )
        if not subtask.validation_requirements or any(
            not isinstance(item, str) or not item.strip()
            for item in subtask.validation_requirements
        ):
            errors.append(f"{subtask.subtask_id}: validation requirements are missing")
        if (
            subtask.operation_type == OperationType.DETERMINISTIC_COMPUTATION
            and not subtask.requires_deterministic_execution
        ):
            errors.append(
                f"{subtask.subtask_id}: deterministic computation must require "
                "deterministic execution"
            )
        if (
            subtask.operation_type == OperationType.MODEL_REASONING
            and subtask.requires_deterministic_execution
        ):
            errors.append(
                f"{subtask.subtask_id}: model reasoning cannot satisfy a "
                "deterministic execution requirement"
            )
        _validate_schema(subtask, "input", errors)
        _validate_schema(subtask, "output", errors)

        evidence = subtask.source_evidence
        if not evidence:
            errors.append(f"{subtask.subtask_id}: source evidence is missing")
        for quote in evidence:
            if not isinstance(quote, str) or not quote.strip():
                errors.append(f"{subtask.subtask_id}: source evidence is empty")
            elif _normalize(quote) not in _normalize(objective):
                errors.append(
                    f"{subtask.subtask_id}: source evidence {quote!r} is not a "
                    "normalized substring of the objective"
                )
        evidence_text = " ".join(evidence)
        source_terms = _terms(objective)
        for requirement in operation_requirements:
            if (
                _normalize(requirement)
                in {_normalize(item) for item in analysis.constraints}
            ):
                errors.append(
                    f"{subtask.subtask_id}: non-functional constraint "
                    f"{requirement!r} must be recorded in execution_constraints, "
                    "not as a capability requirement"
                )
            if (
                _normalize(requirement) == "read file"
                and analysis.inputs
            ):
                continue
            if (
                _normalize(requirement) == "write file"
                and analysis.outputs
            ):
                continue
            if subtask.operation_type == OperationType.MODEL_REASONING:
                continue
            requirement_terms = _terms(requirement)
            if requirement_terms and (
                len(requirement_terms & source_terms) / len(requirement_terms) < 0.5
            ):
                errors.append(
                    f"{subtask.subtask_id}: requirement {requirement!r} is not "
                    "grounded in the objective"
                )
        if evidence and not evidence_text.strip():
            errors.append(f"{subtask.subtask_id}: source evidence is unusable")

    order_index = {item.subtask_id: index for index, item in enumerate(subtasks)}
    for subtask in subtasks:
        if len(subtask.dependencies) != len(set(subtask.dependencies)):
            errors.append(f"{subtask.subtask_id}: duplicate dependencies")
        for dependency in subtask.dependencies:
            if dependency == subtask.subtask_id:
                errors.append(f"{subtask.subtask_id}: self-dependency is invalid")
            elif dependency not in by_id:
                errors.append(
                    f"{subtask.subtask_id}: unknown dependency {dependency!r}"
                )
            elif order_index[dependency] >= order_index[subtask.subtask_id]:
                errors.append(
                    f"{subtask.subtask_id}: dependency {dependency!r} is not "
                    "ordered before its dependent"
                )

    indegree = {operation_id: 0 for operation_id in by_id}
    dependents = {operation_id: [] for operation_id in by_id}
    for subtask in subtasks:
        for dependency in subtask.dependencies:
            if dependency in by_id:
                indegree[subtask.subtask_id] += 1
                dependents[dependency].append(subtask.subtask_id)
    ready = sorted(
        (operation_id for operation_id, degree in indegree.items() if degree == 0),
        key=order_index.__getitem__,
    )
    ordered_ids = []
    while ready:
        operation_id = ready.pop(0)
        ordered_ids.append(operation_id)
        for dependent in dependents[operation_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
                ready.sort(key=order_index.__getitem__)
    if len(ordered_ids) != len(by_id):
        errors.append("Operation graph contains a dependency cycle.")
    elif ordered_ids != [item.subtask_id for item in subtasks]:
        errors.append("Operations are not in stable dependency-first order.")

    _check_contract_compatibility(by_id, declared_task_inputs, errors)
    referenced_task_inputs = {
        binding.source_id
        for subtask in subtasks
        for binding in subtask.input_contract.input_bindings
        if binding.source_type == InputBindingSource.TASK_INPUT
    }
    for task_input in declared_task_inputs:
        if task_input.input_id not in referenced_task_inputs:
            errors.append(
                f"Task input {task_input.input_id!r} has no operation input binding."
            )
    evidence_quotes = [
        _normalize(quote)
        for subtask in subtasks
        for quote in subtask.source_evidence
    ]
    evidence_blob = " ".join(evidence_quotes)
    for kind, values in (
        ("input", analysis.inputs),
        ("output", analysis.outputs),
        ("constraint", analysis.constraints),
        ("success criterion", analysis.success_criteria),
    ):
        for value in values:
            normalized_value = _normalize(value)
            covered = (
                any(normalized_value in quote for quote in evidence_quotes)
                if kind == "output"
                else normalized_value in evidence_blob
            )
            if not covered:
                errors.append(
                    f"Objective {kind} is not covered by operation evidence: {value}"
                )
    operation_text = " ".join(
        " ".join((
            subtask.description,
            subtask.expected_outcome,
            " ".join(subtask.requirements),
            " ".join(subtask.reasoning_operations),
            " ".join(subtask.validation_requirements),
            " ".join(subtask.execution_constraints),
        ))
        for subtask in subtasks
    )
    operation_terms = {
        _ACTION_TO_LEMMA.get(token, token)
        for token in re.findall(r"[a-z0-9]+", operation_text.casefold())
    } - _STOP_WORDS
    for lemma, source_verb in _requested_actions(objective):
        if lemma not in operation_terms:
            errors.append(
                f"Requested outcome action {source_verb!r} is not represented "
                "by an operation."
            )

    ordered_subtasks = (
        [by_id[operation_id] for operation_id in ordered_ids]
        if len(ordered_ids) == len(by_id)
        else []
    )
    return PlanValidationResult(
        "passed" if not errors else "failed",
        errors,
        ordered_subtasks,
    )
