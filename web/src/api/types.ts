export type InventionState = string
export type ApprovalDecision = string
export type CapabilitySource = string

export interface TaskInput {
  input_id: string
  description: string
  data_type: string
  required: boolean
  origin: string
}

export interface InputBinding {
  operation_id: string
  input_property: string
  source_type: 'task_input' | 'operation_output'
  source_id: string
  source_property?: string
}

export interface PlanOperation {
  operation_id: string
  description: string
  capability_id?: string
  dependencies: string[]
}

export interface PlanOutput {
  output_id: string
  description: string
}

export interface Plan {
  plan_id: string
  task_id: string
  objective: string
  task_inputs: TaskInput[]
  operations: PlanOperation[]
  outputs: PlanOutput[]
  input_bindings: InputBinding[]
  status: string
}

export interface TraceEvent {
  trace_id: string
  task_id: string
  plan_id: string | null
  event_type: string
  level: 'info' | 'success' | 'warning' | 'error'
  message: string
  created_at: string
  details: Record<string, unknown>
}

export interface RunResult {
  task_id: string
  plan: Plan | null
  events: TraceEvent[]
  output: Record<string, unknown>
}

export interface GroqAPIKeyStatus {
  configured: boolean
}

export interface InventionSummary {
  invention_id: string
  kind: string
  name: string
  rationale: string
  state: InventionState
  version: number
  created_at: string
  updated_at: string
}

export interface ApprovalRecord {
  invention_id: string
  version: number
  decision: ApprovalDecision
  reason: string
  approver: string
  decision_id: string
  created_at: string
}

export interface ValidationEvidence {
  status: string
  environment: string
  summary: string
}

export interface InventionDetail {
  invention: InventionSummary
  approval: ApprovalRecord | null
  specification: Record<string, unknown>
  implementation: string
  artifact_sha256: string
  validation: ValidationEvidence
  validation_report: Record<string, unknown> | null
}

export interface ApprovalListItem {
  invention: InventionSummary
  decision: string | null
  reason: string
  validation_status: string
}

export interface Capability {
  capability_id: string
  name: string
  description: string
  category: string
  source: CapabilitySource
  state: string
  version: number
  execution_policy: string
  input_schema: Record<string, unknown>
  output_schema: Record<string, unknown>
  supported_operations: string[]
}

export interface HistoryTask {
  task_id: string
  objective: string
  status: string
  created_at: string
  updated_at: string
  plan_id: string | null
  batch_id: string | null
  log: TraceEvent[]
}

export interface HistoryResponse {
  tasks: HistoryTask[]
  autonomous_plans: Array<Record<string, unknown>>
  invention_batches: Array<Record<string, unknown>>
}

export interface APIState {
  counts: {
    approvals: number
    inventions: number
    registered_tools: number
    recent_tasks: number
  }
  recent_tasks: HistoryTask[]
  workspace_files: string[]
  startup_warnings: string[]
}

export interface ApprovalAction {
  invention_id: string
  version: number
  action: 'approve' | 'reject' | 'activate'
  reason?: string
}

export interface QuickTestResult {
  success: boolean
  output: Record<string, unknown>
  duration_ms: number
}
