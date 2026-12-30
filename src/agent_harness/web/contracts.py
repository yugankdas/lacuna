from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr


class TaskInputContract(BaseModel):
    input_id: str
    description: str
    data_type: str
    required: bool
    origin: str


class InputBindingContract(BaseModel):
    operation_id: str
    input_property: str
    source_type: Literal["task_input", "operation_output"]
    source_id: str
    source_property: str | None = None


class OperationContract(BaseModel):
    operation_id: str
    description: str
    capability_id: str | None = None
    dependencies: list[str] = Field(default_factory=list)


class PlanOutputContract(BaseModel):
    output_id: str
    description: str


class PlanContract(BaseModel):
    plan_id: str
    task_id: str
    objective: str
    task_inputs: list[TaskInputContract] = Field(default_factory=list)
    operations: list[OperationContract] = Field(default_factory=list)
    outputs: list[PlanOutputContract] = Field(default_factory=list)
    input_bindings: list[InputBindingContract] = Field(default_factory=list)
    status: str


class TraceEventContract(BaseModel):
    trace_id: str
    task_id: str
    plan_id: str | None = None
    event_type: str
    level: Literal["info", "success", "warning", "error"]
    message: str
    created_at: str
    details: dict[str, Any] = Field(default_factory=dict)


class TaskSummary(BaseModel):
    task_id: str
    objective: str
    status: str
    created_at: str
    updated_at: str
    plan_id: str | None = None
    batch_id: str | None = None
    log: list[TraceEventContract] = Field(default_factory=list)


class StateCounts(BaseModel):
    approvals: int
    inventions: int
    registered_tools: int
    recent_tasks: int


class APIState(BaseModel):
    counts: StateCounts
    recent_tasks: list[TaskSummary]
    workspace_files: list[str]
    startup_warnings: list[str] = Field(default_factory=list)


class GroqAPIKeyRequest(BaseModel):
    api_key: SecretStr


class GroqAPIKeyStatus(BaseModel):
    configured: bool


class InventionSummary(BaseModel):
    invention_id: str
    kind: str
    name: str
    rationale: str
    state: str
    version: int = Field(ge=1)
    created_at: str
    updated_at: str


class ApprovalRecord(BaseModel):
    invention_id: str
    version: int = Field(ge=1)
    decision: Literal[
        "pending", "approved", "rejected", "modification_requested"
    ]
    reason: str = ""
    approver: str = "human"
    decision_id: str
    created_at: str


class ValidationEvidence(BaseModel):
    status: str
    environment: str = "unavailable"
    summary: str


class InventionDetail(BaseModel):
    invention: InventionSummary
    approval: ApprovalRecord | None = None
    specification: dict[str, Any]
    implementation: str
    artifact_sha256: str
    validation: ValidationEvidence
    validation_report: dict[str, Any] | None = None


class ApprovalListItem(BaseModel):
    invention: InventionSummary
    decision: str | None = None
    reason: str = ""
    validation_status: str


class ApprovalQueue(BaseModel):
    items: list[ApprovalListItem]


class ApprovalActionRequest(BaseModel):
    reason: str = ""


class ApprovalActionResult(BaseModel):
    invention_id: str
    version: int
    action: Literal["approve", "reject", "activate"]
    decision: str
    state: str
    message: str


class CapabilityContract(BaseModel):
    capability_id: str
    name: str
    description: str
    category: str
    source: str
    state: str
    version: int = Field(ge=1)
    execution_policy: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    supported_operations: list[str] = Field(default_factory=list)


class CapabilityList(BaseModel):
    capabilities: list[CapabilityContract]


class QuickTestRequest(BaseModel):
    inputs: dict[str, Any]


class QuickTestResult(BaseModel):
    success: bool
    output: dict[str, Any]
    duration_ms: int = Field(ge=0)


class HistoryResponse(BaseModel):
    tasks: list[TaskSummary]
    autonomous_plans: list[dict[str, Any]]
    invention_batches: list[dict[str, Any]]


class TaskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    workspace_file: str | None = None


class TaskSubmission(BaseModel):
    task_id: str
    status: str
    stream_url: str
