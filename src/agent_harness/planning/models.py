"""Structured planning models."""
from dataclasses import dataclass, field
from enum import Enum
import uuid


class OperationType(str, Enum):
    TOOL_EXECUTION = "tool_execution"
    STRUCTURED_PARSING = "structured_parsing"
    DETERMINISTIC_COMPUTATION = "deterministic_computation"
    DATA_TRANSFORMATION = "data_transformation"
    MODEL_REASONING = "model_reasoning"
    VALIDATION = "validation"


class TaskInputDataType(str, Enum):
    FILE_PATH = "file_path"
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"

    @property
    def json_schema_type(self) -> str:
        if self == TaskInputDataType.FILE_PATH:
            return "string"
        return self.value


class TaskInputOrigin(str, Enum):
    EXTERNAL = "external"
    WORKSPACE_RESOURCE = "workspace_resource"


class InputBindingSource(str, Enum):
    TASK_INPUT = "task_input"
    OPERATION_OUTPUT = "operation_output"


@dataclass
class TaskInput:
    input_id: str
    description: str
    data_type: TaskInputDataType
    required: bool = True
    constraints: dict[str, object] = field(default_factory=dict)
    source_evidence: list[str] = field(default_factory=list)
    origin: TaskInputOrigin = TaskInputOrigin.EXTERNAL
    resource_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data_type, TaskInputDataType):
            self.data_type = TaskInputDataType(self.data_type)
        if not isinstance(self.origin, TaskInputOrigin):
            self.origin = TaskInputOrigin(self.origin)

    def to_dict(self) -> dict:
        return {
            "input_id": self.input_id,
            "description": self.description,
            "data_type": self.data_type.value,
            "required": self.required,
            "constraints": self.constraints,
            "source_evidence": self.source_evidence,
            "origin": self.origin.value,
            "resource_path": self.resource_path,
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "TaskInput":
        value = value or {}
        return cls(
            input_id=value.get("input_id", ""),
            description=value.get("description", ""),
            data_type=value.get("data_type", TaskInputDataType.STRING.value),
            required=value.get("required", True),
            constraints=value.get("constraints", {}),
            source_evidence=value.get("source_evidence", []),
            origin=value.get("origin", TaskInputOrigin.EXTERNAL.value),
            resource_path=value.get("resource_path"),
        )


@dataclass
class OperationInputBinding:
    input_property: str
    source_type: InputBindingSource
    source_id: str
    source_property: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_type, InputBindingSource):
            self.source_type = InputBindingSource(self.source_type)

    def to_dict(self) -> dict:
        return {
            "input_property": self.input_property,
            "source_type": self.source_type.value,
            "source_id": self.source_id,
            "source_property": self.source_property,
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "OperationInputBinding":
        value = value or {}
        return cls(
            input_property=value.get("input_property", ""),
            source_type=value.get("source_type", InputBindingSource.TASK_INPUT.value),
            source_id=value.get("source_id", ""),
            source_property=value.get("source_property"),
        )


@dataclass
class OperationContract:
    description: str = ""
    schema: dict[str, object] = field(default_factory=dict)
    source_operation_ids: list[str] = field(default_factory=list)
    input_bindings: list[OperationInputBinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "description": self.description,
            "schema": self.schema,
            "source_operation_ids": self.source_operation_ids,
            "input_bindings": [
                binding.to_dict() for binding in self.input_bindings
            ],
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "OperationContract":
        value = value or {}
        return cls(
            description=value.get("description", ""),
            schema=value.get("schema", {}),
            source_operation_ids=value.get("source_operation_ids", []),
            input_bindings=[
                OperationInputBinding.from_dict(item)
                for item in value.get("input_bindings", [])
            ],
        )


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    description: str
    expected_outcome: str
    dependencies: list[str] = field(default_factory=list)
    step_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    failure: str | None = None
    operation_type: OperationType | None = None
    input_contract: OperationContract = field(default_factory=OperationContract)
    output_contract: OperationContract = field(default_factory=OperationContract)
    requires_deterministic_execution: bool = False
    validation_requirements: list[str] = field(default_factory=list)
    execution_constraints: list[str] = field(default_factory=list)
    source_evidence: list[str] = field(default_factory=list)


@dataclass
class TaskPlan:
    objective: str
    steps: list[PlanStep] = field(default_factory=list)
    plan_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str | None = None
    status: str = "draft"
    revision: int = 1
    task_inputs: list[TaskInput] = field(default_factory=list)

    def ready_steps(self) -> list[PlanStep]:
        completed = {step.step_id for step in self.steps if step.status == StepStatus.COMPLETED}
        return [
            step for step in self.steps
            if step.status == StepStatus.PENDING
            and all(dep in completed for dep in step.dependencies)
        ]


class GapCategory(str, Enum):
    EXISTING_CAPABILITY = "existing_capability"
    COMBINABLE_CAPABILITIES = "combinable_capabilities"
    MISSING_WORKFLOW = "missing_workflow"
    GENUINELY_MISSING_TOOL = "genuinely_missing_tool"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    AMBIGUOUS_OBJECTIVE = "ambiguous_objective"
    INVALID_PLAN = "invalid_plan"


class DecompositionStatus(str, Enum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FALLBACK = "fallback"
    NOT_APPLICABLE = "not_applicable"


class PlanValidationStatus(str, Enum):
    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED = "failed"


@dataclass
class ObjectiveAnalysis:
    objective: str
    goals: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    input_candidates: dict[str, list[str]] = field(default_factory=dict)
    resolved_inputs: dict[str, str] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    clarification_questions: list[str] = field(default_factory=list)
    confidence: float = 0.0
    task_inputs: list[TaskInput] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.task_inputs = [
            item if isinstance(item, TaskInput) else TaskInput.from_dict(item)
            for item in self.task_inputs
        ]

    @property
    def needs_clarification(self) -> bool:
        return bool(self.clarification_questions)


@dataclass
class Subtask:
    subtask_id: str
    description: str
    expected_outcome: str
    requirements: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    reasoning_operations: list[str] = field(default_factory=list)
    operation_type: OperationType | None = None
    input_contract: OperationContract = field(default_factory=OperationContract)
    output_contract: OperationContract = field(default_factory=OperationContract)
    requires_deterministic_execution: bool = False
    validation_requirements: list[str] = field(default_factory=list)
    execution_constraints: list[str] = field(default_factory=list)
    source_evidence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.operation_type is None:
            self.operation_type = (
                OperationType.MODEL_REASONING
                if self.reasoning_operations and not self.requirements
                else OperationType.TOOL_EXECUTION
            )
        elif not isinstance(self.operation_type, OperationType):
            self.operation_type = OperationType(self.operation_type)
        if isinstance(self.input_contract, dict):
            self.input_contract = OperationContract.from_dict(self.input_contract)
        if isinstance(self.output_contract, dict):
            self.output_contract = OperationContract.from_dict(self.output_contract)


@dataclass
class CapabilityMapping:
    requirement: str
    selected: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    strategies: list[dict] = field(default_factory=list)
    status: str = "missing"
    subtask_id: str | None = None
    execution_mode: str = "tool"
    verified_executable_coverage: bool = False
    requires_deterministic_execution: bool = False
    operation_type: OperationType | None = None
    proposed_execution_mode: str | None = None


@dataclass
class GapAssessment:
    category: GapCategory
    requirements: list[str] = field(default_factory=list)
    rationale: str = ""
    confidence: float = 0.0
    invention_warranted: bool = False


@dataclass
class InventionPlan:
    tool_name: str
    purpose: str
    requirement: str
    dependencies: list[str] = field(default_factory=list)
    estimated_value: float = 0.0
    rationale: str = ""
    proposal_id: str = ""
    invention_id: str = ""
    subtask_id: str | None = None
    dependency_refs: list[dict[str, str]] = field(default_factory=list)


@dataclass
class InventionProposal:
    proposal_id: str
    batch_id: str
    requirement: str
    tool_name: str
    invention_id: str
    status: str = "planned"
    dependencies: list[dict[str, str]] = field(default_factory=list)
    specification: dict | None = None
    validation_result: dict | None = None
    error: str | None = None
    version: int | None = None


@dataclass
class InventionBatch:
    batch_id: str
    task_id: str
    plan_id: str
    objective: str
    status: str = "planned"
    integration_result: dict | None = None
    proposals: list[InventionProposal] = field(default_factory=list)


@dataclass
class AutonomousPlan:
    plan_id: str
    task_id: str
    objective: str
    analysis: ObjectiveAnalysis
    subtasks: list[Subtask]
    mappings: list[CapabilityMapping]
    gap_assessment: GapAssessment
    invention_plan: InventionPlan | None = None
    decision: str = "execute"
    status: str = "planned"
    invention_plans: list[InventionPlan] = field(default_factory=list)
    invention_batch_id: str | None = None
    decomposition_method: str = "legacy_regex"
    decomposition_status: DecompositionStatus = DecompositionStatus.COMPLETED
    validation_status: PlanValidationStatus = PlanValidationStatus.NOT_RUN
    planning_errors: list[str] = field(default_factory=list)
    decomposition_provenance: dict | None = None

    def __post_init__(self) -> None:
        if self.invention_plan is not None and not self.invention_plans:
            self.invention_plans = [self.invention_plan]
        elif self.invention_plans and self.invention_plan is None:
            self.invention_plan = self.invention_plans[0]

    def to_dict(self) -> dict:
        def serialize_invention_plan(item: InventionPlan) -> dict:
            return {
                "tool_name": item.tool_name,
                "purpose": item.purpose,
                "requirement": item.requirement,
                "dependencies": item.dependencies,
                "estimated_value": item.estimated_value,
                "rationale": item.rationale,
                "proposal_id": item.proposal_id,
                "invention_id": item.invention_id,
                "subtask_id": item.subtask_id,
                "dependency_refs": item.dependency_refs,
            }

        return {
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "invention_batch_id": self.invention_batch_id,
            "objective": self.objective,
            "analysis": {
                "objective": self.analysis.objective,
                "goals": self.analysis.goals,
                "constraints": self.analysis.constraints,
                "inputs": self.analysis.inputs,
                "input_candidates": self.analysis.input_candidates,
                "resolved_inputs": self.analysis.resolved_inputs,
                "outputs": self.analysis.outputs,
                "success_criteria": self.analysis.success_criteria,
                "clarification_questions": self.analysis.clarification_questions,
                "confidence": self.analysis.confidence,
                "task_inputs": [
                    item.to_dict() for item in self.analysis.task_inputs
                ],
            },
            "subtasks": [
                {
                    "subtask_id": item.subtask_id,
                    "description": item.description,
                    "expected_outcome": item.expected_outcome,
                    "requirements": item.requirements,
                    "dependencies": item.dependencies,
                    "reasoning_operations": item.reasoning_operations,
                    "operation_type": item.operation_type.value,
                    "input_contract": item.input_contract.to_dict(),
                    "output_contract": item.output_contract.to_dict(),
                    "requires_deterministic_execution": (
                        item.requires_deterministic_execution
                    ),
                    "validation_requirements": item.validation_requirements,
                    "execution_constraints": item.execution_constraints,
                    "source_evidence": item.source_evidence,
                }
                for item in self.subtasks
            ],
            "mappings": [
                {
                    "requirement": item.requirement,
                    "selected": item.selected,
                    "candidates": item.candidates,
                    "strategies": item.strategies,
                    "status": item.status,
                    "subtask_id": item.subtask_id,
                    "execution_mode": item.execution_mode,
                    "verified_executable_coverage": (
                        item.verified_executable_coverage
                    ),
                    "requires_deterministic_execution": (
                        item.requires_deterministic_execution
                    ),
                    "operation_type": (
                        item.operation_type.value if item.operation_type else None
                    ),
                    "proposed_execution_mode": item.proposed_execution_mode,
                }
                for item in self.mappings
            ],
            "gap_assessment": {
                "category": self.gap_assessment.category.value,
                "requirements": self.gap_assessment.requirements,
                "rationale": self.gap_assessment.rationale,
                "confidence": self.gap_assessment.confidence,
                "invention_warranted": self.gap_assessment.invention_warranted,
            },
            "invention_plan": (
                serialize_invention_plan(self.invention_plan)
                if self.invention_plan else None
            ),
            "invention_plans": [
                serialize_invention_plan(item) for item in self.invention_plans
            ],
            "decision": self.decision,
            "status": self.status,
            "decomposition_method": self.decomposition_method,
            "decomposition_status": self.decomposition_status.value,
            "validation_status": self.validation_status.value,
            "planning_errors": self.planning_errors,
            "decomposition_provenance": self.decomposition_provenance,
            "planning_schema_version": 2,
        }
