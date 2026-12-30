"""Operation-level decomposition and dependency-cycle detection."""
import re
from pathlib import Path

from agent_harness.capabilities.matcher import (
    action_occurrences,
    analyze_capabilities,
    normalize_action_token,
)
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.planning.models import (
    InputBindingSource,
    ObjectiveAnalysis,
    OperationContract,
    OperationInputBinding,
    OperationType,
    Subtask,
    TaskInput,
    TaskInputDataType,
    TaskInputOrigin,
)
from agent_harness.planning.plan_validator import validate_plan
from agent_harness.planning.semantic_decomposer import (
    SemanticDecomposition,
    SemanticDecompositionError,
    decompose_semantically,
)
from agent_harness.tools.registry import get_tool

_REASONING_ACTIONS = {
    "aggregate", "calculate", "classify", "compare", "count", "explain",
    "filter", "find", "format", "group", "identify", "rank", "select",
    "sort", "summarize", "recommend",
}
_META_REFERENTS = {
    "approval", "approvals", "batch", "batches", "capability", "capabilities",
    "dependency", "dependencies", "invention", "inventions", "proposal",
    "proposals", "validation", "workflow", "workflows",
}
_DATA_REFERENTS = {
    "csv", "data", "dataset", "datasets", "employee", "employees", "record",
    "records", "row", "rows", "spreadsheet", "table", "tables",
}
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_IN_MEMORY_SYNTHESIS = re.compile(
    r"\b(?:summari[sz](?:e|es|ed|ing)|group(?:s|ed|ing)?|"
    r"count(?:s|ed|ing)?|sort(?:s|ed|ing)?|format(?:s|ted|ting)?|"
    r"explain(?:s|ed|ing)?|compar(?:e|es|ed|ing)|aggregate(?:s|d|ing))\b",
    re.IGNORECASE,
)
_TEXT_ANALYSIS_SYNTHESIS = re.compile(
    r"\b(?:count(?:s|ed|ing)?|extract(?:s|ed|ing)?|rank(?:s|ed|ing)?|"
    r"find(?:s|ing)?|identify(?:s|ed|ing)?|frequen(?:cy|t)|top\s+\d+)\b",
    re.IGNORECASE,
)
_HEAVY_OR_EXACT_SYNTHESIS = re.compile(
    r"\b(?:exact(?:ly)?|precise(?:ly)?|reproducible|bit[- ]for[- ]bit|"
    r"cryptographic|large[- ]scale|massive|millions?|billions?)\b",
    re.IGNORECASE,
)
_EXTERNAL_OR_SIDE_EFFECT_ACTION = re.compile(
    r"\b(?:read(?:s|ing)?|writ(?:e|es|ing|ten)|open(?:s|ed|ing)?|"
    r"save(?:s|d|ing)?|persist(?:s|ed|ing)?|delet(?:e|es|ed|ing)|"
    r"mov(?:e|es|ed|ing)|cop(?:y|ies|ied|ying)|download(?:s|ed|ing)?|"
    r"upload(?:s|ed|ing)?|send(?:s|ing)?|deploy(?:s|ed|ing)?|"
    r"execut(?:e|es|ed|ing)|run(?:s|ning)?|install(?:s|ed|ing)?|"
    r"pars(?:e|es|ed|ing)|extract(?:s|ed|ing)?|convert(?:s|ed|ing)?|"
    r"normaliz(?:e|es|ed|ing)|scrap(?:e|es|ed|ing)|search(?:es|ed|ing)?|"
    r"fetch(?:es|ed|ing)?|stat(?:s|ed|ing)?|"
    r"access(?:es|ed|ing)?)\b",
    re.IGNORECASE,
)
_EXTERNAL_LIST_ACTION = re.compile(
    r"\blist(?:s|ed|ing)?\s+(?:(?:all|the|every)\s+)?"
    r"(?:files?|directories|folders|workspace|contents|records|rows)\b",
    re.IGNORECASE,
)


def _has_in_memory_source(
    subtask: Subtask,
    task_inputs: list[TaskInput],
) -> bool:
    inputs_by_id = {item.input_id: item for item in task_inputs}
    for binding in subtask.input_contract.input_bindings:
        if binding.source_type == InputBindingSource.OPERATION_OUTPUT:
            if binding.source_id in subtask.dependencies:
                return True
        elif binding.source_type == InputBindingSource.TASK_INPUT:
            task_input = inputs_by_id.get(binding.source_id)
            if (
                task_input is not None
                and task_input.data_type != TaskInputDataType.FILE_PATH
            ):
                return True
    return False


def _promote_in_memory_synthesis(
    subtasks: list[Subtask],
    task_inputs: list[TaskInput],
) -> list[dict[str, str]]:
    """Keep bound, in-memory synthesis in agent reasoning, not capability mapping."""
    repairs = []
    for subtask in list(subtasks):
        if subtask.operation_type not in {
            OperationType.TOOL_EXECUTION,
            OperationType.DETERMINISTIC_COMPUTATION,
        }:
            continue

        task_file_bound = any(
            binding.source_type == InputBindingSource.TASK_INPUT
            and next(
                (
                    item for item in task_inputs
                    if item.input_id == binding.source_id
                ),
                None,
            ).data_type == TaskInputDataType.FILE_PATH
            for binding in subtask.input_contract.input_bindings
            if next(
                (
                    item for item in task_inputs
                    if item.input_id == binding.source_id
                ),
                None,
            ) is not None
        )
        operation_text = " ".join(
            [subtask.description, *subtask.requirements]
        )
        has_text_analysis = bool(_TEXT_ANALYSIS_SYNTHESIS.search(operation_text))
        if task_file_bound and has_text_analysis:
            operation_matches = analyze_capabilities(
                subtask.description,
                requirements=subtask.requirements,
            )
            if operation_matches.matches and all(
                match.selected is not None
                and match.selected.status in {"available", "stale_metadata"}
                for match in operation_matches.matches.values()
            ):
                continue

            previous_type = subtask.operation_type
            previous_deterministic = subtask.requires_deterministic_execution
            external_requirements = [
                requirement
                for requirement in subtask.requirements
                if _EXTERNAL_OR_SIDE_EFFECT_ACTION.search(requirement)
                and not _TEXT_ANALYSIS_SYNTHESIS.search(requirement)
            ]
            synthesis_requirements = [
                requirement
                for requirement in subtask.requirements
                if requirement not in external_requirements
                or _TEXT_ANALYSIS_SYNTHESIS.search(requirement)
            ]
            if not external_requirements:
                external_requirements = ["read file"]
            original_output = subtask.output_contract
            subtask.description = "Read the selected text file."
            subtask.expected_outcome = "Text content from the selected file."
            subtask.requirements = ["read file"]
            subtask.reasoning_operations = []
            subtask.operation_type = OperationType.TOOL_EXECUTION
            subtask.requires_deterministic_execution = False
            subtask.output_contract = OperationContract(
                description="UTF-8 text content read from the selected file.",
                schema={
                    "type": "string",
                    "description": "UTF-8 text content from the file.",
                },
            )
            subtask.validation_requirements = [
                "Read the selected file without modifying it.",
            ]
            subtask.input_contract = OperationContract(
                description="Path to the selected text file.",
                schema={
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "format": "path",
                            "description": "Workspace-relative path to the text file.",
                        },
                    },
                    "required": ["filename"],
                    "additionalProperties": False,
                },
                input_bindings=[
                    OperationInputBinding(
                        input_property="filename",
                        source_type=InputBindingSource.TASK_INPUT,
                        source_id=(
                            subtask.input_contract.input_bindings[0].source_id
                            if subtask.input_contract.input_bindings
                            else ""
                        ),
                        source_property=None,
                    ),
                ] if subtask.input_contract.input_bindings else [],
            )

            analysis_id = f"{subtask.subtask_id}_analyze"
            analysis = Subtask(
                subtask_id=analysis_id,
                description="Analyze the text content read from the selected file.",
                expected_outcome=original_output.description,
                requirements=[],
                dependencies=[subtask.subtask_id],
                reasoning_operations=list(dict.fromkeys(
                    synthesis_requirements or ["analyze text content"]
                )),
                operation_type=OperationType.MODEL_REASONING,
                input_contract=OperationContract(
                    description="Text content from the preceding file read.",
                    schema={
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "UTF-8 text content from the file.",
                            },
                        },
                        "required": ["content"],
                        "additionalProperties": False,
                    },
                    input_bindings=[
                        OperationInputBinding(
                            input_property="content",
                            source_type=InputBindingSource.OPERATION_OUTPUT,
                            source_id=subtask.subtask_id,
                            source_property=None,
                        ),
                    ],
                ),
                output_contract=original_output,
                requires_deterministic_execution=False,
                validation_requirements=[
                    "Validate the model result against the declared output contract.",
                ],
                execution_constraints=list(subtask.execution_constraints),
                source_evidence=list(subtask.source_evidence),
            )
            subtasks.append(analysis)
            repairs.append({
                "operation_id": subtask.subtask_id,
                "previous_operation_type": previous_type.value,
                "previous_requires_deterministic_execution": previous_deterministic,
                "operation_type": OperationType.TOOL_EXECUTION.value,
                "promotion_mode": "file_read_plus_model_analysis",
            })
            continue

        if (
            subtask.operation_type
            in {OperationType.MODEL_REASONING, OperationType.STRUCTURED_PARSING}
        ):
            continue
        operation_matches = analyze_capabilities(
            subtask.description,
            requirements=subtask.requirements,
        )
        tool_requirements = {
            requirement
            for requirement, match in operation_matches.matches.items()
            if match.selected is not None
            and (
                _EXTERNAL_OR_SIDE_EFFECT_ACTION.search(requirement)
                or _EXTERNAL_LIST_ACTION.search(requirement)
            )
        }
        mixed_synthesis = [
            requirement
            for requirement in subtask.requirements
            if requirement not in tool_requirements
            and _IN_MEMORY_SYNTHESIS.search(requirement)
            and not _EXTERNAL_OR_SIDE_EFFECT_ACTION.search(requirement)
            and not _EXTERNAL_LIST_ACTION.search(requirement)
            and not _HEAVY_OR_EXACT_SYNTHESIS.search(requirement)
        ]
        if tool_requirements and mixed_synthesis:
            subtask.requirements = [
                requirement for requirement in subtask.requirements
                if requirement not in mixed_synthesis
            ]
            subtask.reasoning_operations = list(dict.fromkeys(
                [*subtask.reasoning_operations, *mixed_synthesis]
            ))
            repairs.append({
                "operation_id": subtask.subtask_id,
                "previous_operation_type": subtask.operation_type.value,
                "previous_requires_deterministic_execution": (
                    subtask.requires_deterministic_execution
                ),
                "operation_type": subtask.operation_type.value,
                "promotion_mode": "mixed_operation",
            })
            continue
        operation_text = " ".join(
            [subtask.description, *subtask.requirements]
        )
        if (
            not _IN_MEMORY_SYNTHESIS.search(operation_text)
            or _EXTERNAL_OR_SIDE_EFFECT_ACTION.search(operation_text)
            or _EXTERNAL_LIST_ACTION.search(operation_text)
            or _HEAVY_OR_EXACT_SYNTHESIS.search(operation_text)
            or not _has_in_memory_source(subtask, task_inputs)
        ):
            continue
        previous_type = subtask.operation_type.value
        previous_deterministic = subtask.requires_deterministic_execution
        subtask.reasoning_operations = list(dict.fromkeys(
            [*subtask.reasoning_operations, *subtask.requirements]
        ))
        subtask.requirements = []
        subtask.operation_type = OperationType.MODEL_REASONING
        subtask.requires_deterministic_execution = False
        repairs.append({
            "operation_id": subtask.subtask_id,
            "previous_operation_type": previous_type,
            "previous_requires_deterministic_execution": (
                previous_deterministic
            ),
            "operation_type": OperationType.MODEL_REASONING.value,
        })
    return repairs


def _action_clauses(objective: str) -> list[tuple[str, str]]:
    occurrences = action_occurrences(objective)
    clauses = []
    for index, (start, end, action) in enumerate(occurrences):
        clause_end = (
            occurrences[index + 1][0]
            if index + 1 < len(occurrences)
            else len(objective)
        )
        raw_clause = objective[start:clause_end]
        text = re.split(
            r"(?<=[.!?])\s+(?=[A-Z])", raw_clause, maxsplit=1
        )[0].strip(" ,;")
        tail = text[end - start:].strip(" ,.;")
        tail = re.sub(r"\b(?:and|then)$", "", tail, flags=re.IGNORECASE).strip()
        if not text:
            continue
        terms = set(_TOKEN.findall(tail.lower()))
        if terms & _META_REFERENTS and (
            terms & {"workflow", "workflows", "capabilities", "inventions", "proposals"}
            or not terms & {"report", "document", "file", "text"}
        ):
            continue
        clauses.append((action, text))
    return clauses


def _has_csv_profiler() -> bool:
    if get_tool("csv_profile") is not None:
        return True
    return any(item.name == "csv_profile" for item in find_capabilities())


def _reasoning_for(action: str, clause: str) -> list[str]:
    terms = set(_TOKEN.findall(clause.lower()))
    if action == "distinguish":
        return ["classify"]
    if action == "analyze" and terms & _DATA_REFERENTS:
        return ["analyze"]
    if action == "extract" and not terms & {"pdf", "docx", "image"}:
        return ["extract"]
    if action in _REASONING_ACTIONS:
        if action in {"identify", "select"} and terms & {
            "highest", "lowest", "top", "bottom", "paid",
        }:
            return ["rank", "select"]
        return [action]
    return []


def _file_requirement(action: str, clause: str) -> str | None:
    terms = set(_TOKEN.findall(clause.lower()))
    if action in {"read", "open"}:
        return "read file"
    if action in {"list", "discover"}:
        return "list files"
    if action in {"write", "save"}:
        return "write file"
    if action == "analyze" and terms & _DATA_REFERENTS and _has_csv_profiler():
        return "profile csv"
    if action in {"generate", "produce", "return", "create"} and terms & {
        "report", "document", "file", "text",
    }:
        return "write file"
    return None


def _operation_requirement(action: str, clause: str) -> str | None:
    ignored = {
        "a", "an", "and", "from", "into", "it", "its", "of", "the", "them",
        "this", "that", "to", "with",
    }
    occurrences = action_occurrences(clause)
    object_text = clause[occurrences[0][1]:] if occurrences else clause
    if action == "convert":
        object_text = re.split(r"\binto\b", object_text, maxsplit=1)[-1]
    elif action != "translate":
        object_text = re.split(r"\b(?:into|as)\b", object_text, maxsplit=1)[0]
        object_text = re.sub(r"\bto\s+(?:a|an|the)\b.*$", "", object_text)
    terms = [
        term.lower() for term in _TOKEN.findall(object_text)
        if term.lower() not in ignored
        and normalize_action_token(term) != action
    ]
    return " ".join([action, *terms]) if terms else None


def _input_path(analysis: ObjectiveAnalysis | None, suffix: str) -> str | None:
    if analysis is None:
        return None
    return next(
        (
            value for value in analysis.resolved_inputs.values()
            if Path(value).suffix.lower() == suffix
        ),
        None,
    )


def _regex_decompose_tasks(
    objective: str,
    analysis: ObjectiveAnalysis | None = None,
) -> list[Subtask]:
    """Legacy operation extractor; callers must apply the narrow fallback gate."""
    clauses = _action_clauses(objective)
    tasks: list[Subtask] = []
    csv_path = _input_path(analysis, ".csv")
    csv_read_added = False

    def add(
        description: str,
        *,
        requirement: str | None = None,
        reasoning: list[str] | None = None,
        expected: str | None = None,
    ) -> None:
        index = len(tasks) + 1
        tasks.append(Subtask(
            subtask_id=f"step_{index}",
            description=description,
            expected_outcome=expected or f"Complete: {description}",
            requirements=[requirement] if requirement else [],
            dependencies=[f"step_{index - 1}"] if index > 1 else [],
            reasoning_operations=reasoning or [],
        ))

    for action, clause in clauses:
        requirement = _file_requirement(action, clause)
        reasoning = _reasoning_for(action, clause)
        if requirement == "profile csv":
            reasoning = []
        terms = set(_TOKEN.findall(clause.lower()))
        needs_csv_rows = (
            "csv" in terms
            or action in {"analyze", "compare", "rank", "select", "sort"}
        )
        if csv_path and not csv_read_added and needs_csv_rows:
            if requirement != "profile csv":
                add(
                    f"Read the CSV input {csv_path}.",
                    requirement="read file",
                    expected=f"Load source rows from {csv_path}.",
                )
                csv_read_added = True
        if action in {"generate", "produce"} and terms & {
            "report", "document", "file", "text",
        }:
            reasoning = ["generate"]
        if action == "create" and requirement is None and not reasoning:
            continue
        if requirement is None and not reasoning:
            requirement = _operation_requirement(action, clause)
        if requirement is not None:
            add(clause, requirement=requirement)
            if requirement == "profile csv" and csv_path and not csv_read_added:
                add(
                    f"Read the CSV input {csv_path}.",
                    requirement="read file",
                    expected=f"Load source rows from {csv_path}.",
                )
                csv_read_added = True
        elif reasoning:
            add(clause, reasoning=reasoning)

    if csv_path and not csv_read_added:
        add(
            f"Read the CSV input {csv_path}.",
            requirement="read file",
            expected=f"Load source rows from {csv_path}.",
        )
    if not tasks:
        from agent_harness.capabilities.matcher import extract_requirements

        requirements = extract_requirements(objective)
        description = (
            analysis.goals[0] if analysis and analysis.goals else objective
        )
        for requirement in requirements or [""]:
            add(description, requirement=requirement or None)

    validate_dependency_graph(tasks)
    return tasks


_SAFE_FALLBACK_ACTIONS = {"read", "write", "save", "list"}


def _is_safe_regex_fallback(objective: str) -> bool:
    lowered = objective.casefold()
    if re.search(
        r"\b(?:and|or|then|before|after|while|unless|calendar|timezone|"
        r"timestamp|interval|duration|overlap|normalize|parse|extract|"
        r"calculate|compare|convert|rank|profile|audit)\b",
        lowered,
    ):
        return False
    actions = action_occurrences(objective)
    if len(actions) != 1 or actions[0][2] not in _SAFE_FALLBACK_ACTIONS:
        return False
    return len(objective.split()) <= 12


def _fallback_contract(
    subtask: Subtask,
    objective: str,
    analysis: ObjectiveAnalysis | None,
) -> list[TaskInput]:
    tool_name = {
        "read file": "read_file",
        "write file": "write_file",
        "list files": "list_files",
    }.get(subtask.requirements[0] if subtask.requirements else "")
    tool = get_tool(tool_name) if tool_name else None
    if tool is None:
        raise SemanticDecompositionError(
            "The conservative regex fallback requires its registered tool."
        )
    parameters = tool.parameters
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    task_inputs = []
    bindings = []
    resolved_paths = list((analysis.resolved_inputs if analysis else {}).values())
    for property_name in required:
        property_schema = properties[property_name]
        if property_name not in {"filename", "source_path"}:
            raise SemanticDecompositionError(
                "The conservative fallback cannot declare non-path tool inputs "
                "without semantic evidence."
            )
        input_id = f"{subtask.subtask_id}_{property_name}"
        resource_path = resolved_paths[0] if len(resolved_paths) == 1 else None
        task_inputs.append(TaskInput(
            input_id=input_id,
            description=(
                property_schema.get("description")
                or f"Path supplied to the {tool.name} operation."
            ),
            data_type=TaskInputDataType.FILE_PATH,
            required=True,
            constraints={
                key: property_schema[key]
                for key in ("format", "pattern", "minLength", "maxLength")
                if key in property_schema
            },
            source_evidence=[objective],
            origin=(
                TaskInputOrigin.WORKSPACE_RESOURCE
                if resource_path
                else TaskInputOrigin.EXTERNAL
            ),
            resource_path=resource_path,
        ))
        bindings.append(OperationInputBinding(
            input_property=property_name,
            source_type=InputBindingSource.TASK_INPUT,
            source_id=input_id,
        ))
    subtask.operation_type = OperationType.TOOL_EXECUTION
    subtask.input_contract = OperationContract(
        description=f"Arguments accepted by the registered {tool.name} tool.",
        schema=tool.parameters,
        input_bindings=bindings,
    )
    subtask.output_contract = OperationContract(
        description=f"Text result returned by the registered {tool.name} tool.",
        schema={"type": "string"},
    )
    subtask.validation_requirements = [
        "Validate inputs against the registered tool JSON Schema."
    ]
    subtask.source_evidence = [objective]
    return task_inputs


def decompose_tasks(
    objective: str,
    analysis: ObjectiveAnalysis | None = None,
) -> list[Subtask]:
    """Synchronous compatibility path, limited to a single simple file action."""
    if not _is_safe_regex_fallback(objective):
        raise SemanticDecompositionError(
            "This objective requires asynchronous semantic decomposition; "
            "the regex fallback is limited to one simple file action."
        )
    tasks = _regex_decompose_tasks(objective, analysis)
    task_inputs = []
    for subtask in tasks:
        task_inputs.extend(_fallback_contract(subtask, objective, analysis))
    if analysis is not None:
        analysis.task_inputs = task_inputs
        validation = validate_plan(
            objective,
            analysis,
            tasks,
            task_inputs=task_inputs,
        )
        if not validation.valid:
            raise SemanticDecompositionError(
                "The conservative fallback plan failed validation: "
                + "; ".join(validation.errors)
            )
    return tasks


async def decompose_tasks_semantically(
    objective: str,
    analysis: ObjectiveAnalysis,
    *,
    client,
    model: str,
) -> tuple[SemanticDecomposition, object]:
    """Coordinate model decomposition with independent deterministic validation."""
    validation_result = None
    synthesis_repairs: dict[str, dict[str, str]] = {}

    def validate_response(
        task_inputs: list[TaskInput],
        subtasks: list[Subtask],
    ) -> list[str]:
        nonlocal validation_result
        for repair in _promote_in_memory_synthesis(subtasks, task_inputs):
            synthesis_repairs[repair["operation_id"]] = repair
        validation_result = validate_plan(
            objective,
            analysis,
            subtasks,
            task_inputs=task_inputs,
        )
        return validation_result.errors

    decomposition = await decompose_semantically(
        objective,
        analysis,
        client=client,
        model=model,
        validate_subtasks=validate_response,
    )
    if synthesis_repairs:
        decomposition.provenance["deterministic_repairs"] = list(
            synthesis_repairs.values()
        )
    validation = validation_result or validate_plan(
        objective, analysis, decomposition.subtasks
    )
    decomposition.provenance["plan_validation"] = {
        "status": validation.status,
        "errors": validation.errors,
    }
    if not validation.valid:
        decomposition.provenance["validation_outcome"] = "plan_validation_failed"
        raise SemanticDecompositionError(
            "Semantic operation graph failed deterministic validation: "
            + "; ".join(validation.errors),
            provenance=decomposition.provenance,
        )
    decomposition.subtasks = validation.ordered_subtasks
    analysis.task_inputs = decomposition.task_inputs
    return decomposition, validation


def topological_order(subtasks: list[Subtask]) -> list[Subtask]:
    by_id = {item.subtask_id: item for item in subtasks}
    if len(by_id) != len(subtasks):
        raise ValueError("Subtask IDs must be unique.")
    for item in subtasks:
        if item.subtask_id in item.dependencies:
            raise ValueError(f"Subtask {item.subtask_id} depends on itself.")
        unknown = set(item.dependencies) - by_id.keys()
        if unknown:
            raise ValueError(
                f"Subtask {item.subtask_id} has unknown dependencies: {sorted(unknown)}"
            )

    ordered: list[Subtask] = []
    pending = dict(by_id)
    completed: set[str] = set()
    while pending:
        ready = [
            item for item in pending.values()
            if set(item.dependencies) <= completed
        ]
        if not ready:
            cycle_nodes = sorted(pending)
            raise ValueError(
                "Circular subtask dependency detected: " + ", ".join(cycle_nodes)
            )
        for item in ready:
            ordered.append(item)
            completed.add(item.subtask_id)
            del pending[item.subtask_id]
    return ordered


def validate_dependency_graph(subtasks: list[Subtask]) -> None:
    topological_order(subtasks)
