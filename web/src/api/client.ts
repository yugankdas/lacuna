import type {
  APIState,
  ApprovalAction,
  ApprovalListItem,
  Capability,
  GroqAPIKeyStatus,
  HistoryResponse,
  InventionDetail,
  Plan,
  QuickTestResult,
  RunResult,
  TraceEvent,
} from './types'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class APIError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'APIError'
    this.status = status
  }
}

export class TaskCancelledError extends Error {
  constructor() {
    super('Task stopped.')
    this.name = 'TaskCancelledError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })
  if (!response.ok) {
    const body = await response.json().catch(() => undefined)
    const detail = body?.detail
    const message =
      typeof detail === 'string'
        ? detail
        : detail && typeof detail === 'object'
          ? JSON.stringify(detail)
          : `Request failed (${response.status} ${response.statusText})`
    throw new APIError(message, response.status)
  }
  return (await response.json()) as T
}

async function readTaskStream(
  taskId: string,
  onEvent: (event: TraceEvent) => void,
): Promise<RunResult> {
  const response = await fetch(
    `${API_BASE}/api/tasks/${encodeURIComponent(taskId)}/stream`,
  )
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => undefined)
    throw new APIError(
      typeof body?.detail === 'string'
        ? body.detail
        : body?.detail !== undefined
          ? JSON.stringify(body.detail)
        : `Task stream failed (${response.status}).`,
      response.status,
    )
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let plan: Plan | null = null
  let finalOutput: Record<string, unknown> = {}
  let streamError: string | null = null
  let taskCancelled = false
  const events: TraceEvent[] = []

  function parseFrame(frame: string) {
    const data = frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n')
    if (!data) return
    const event = JSON.parse(data) as TraceEvent
    events.push(event)
    onEvent(event)
    if (event.event_type === 'plan' && event.details?.plan) {
      plan = event.details.plan as Plan
    } else if (event.event_type === 'assistant') {
      finalOutput = { text: event.message }
    } else if (event.event_type === 'error') {
      streamError = event.message
    } else if (event.event_type === 'cancelled') {
      taskCancelled = true
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    const frames = buffer.split(/\r?\n\r?\n/)
    buffer = frames.pop() ?? ''
    frames.forEach(parseFrame)
    if (done) break
  }
  if (buffer.trim()) parseFrame(buffer)
  if (taskCancelled) throw new TaskCancelledError()
  if (streamError) throw new Error(streamError)
  return { task_id: taskId, plan, events, output: finalOutput }
}

export const apiClient = {
  async getState(): Promise<APIState> {
    return request('/api/state')
  },

  async getGroqApiKeyStatus(): Promise<GroqAPIKeyStatus> {
    return request('/api/settings/groq-key')
  },

  async setGroqApiKey(apiKey: string): Promise<GroqAPIKeyStatus> {
    return request('/api/settings/groq-key', {
      method: 'PUT',
      body: JSON.stringify({ api_key: apiKey }),
    })
  },

  async listApprovals(): Promise<ApprovalListItem[]> {
    const response = await request<{ items: ApprovalListItem[] }>('/api/approvals')
    return response.items
  },

  async getInvention(
    inventionId: string,
    version: number,
  ): Promise<InventionDetail> {
    return request(
      `/api/inventions/${encodeURIComponent(inventionId)}/${version}`,
    )
  },

  async decideApproval(action: ApprovalAction): Promise<InventionDetail> {
    await request(
      `/api/inventions/${encodeURIComponent(action.invention_id)}/${action.version}/${action.action}`,
      {
        method: 'POST',
        body: JSON.stringify({ reason: action.reason ?? '' }),
      },
    )
    return this.getInvention(action.invention_id, action.version)
  },

  async listCapabilities(): Promise<Capability[]> {
    const response = await request<{ capabilities: Capability[] }>(
      '/api/capabilities',
    )
    return response.capabilities
  },

  async testCapability(
    capabilityId: string,
    inputs: Record<string, unknown>,
  ): Promise<QuickTestResult> {
    return request(
      `/api/capabilities/${encodeURIComponent(capabilityId)}/test`,
      { method: 'POST', body: JSON.stringify({ inputs }) },
    )
  },

  async listHistory(): Promise<HistoryResponse> {
    return request('/api/history')
  },

  async runTask(
    prompt: string,
    workspaceFile: string | null,
    onEvent: (event: TraceEvent) => void,
    onSubmitted?: (taskId: string) => void,
  ): Promise<RunResult> {
    const submission = await request<{ task_id: string }>('/api/tasks', {
      method: 'POST',
      body: JSON.stringify({
        prompt,
        workspace_file: workspaceFile || null,
      }),
    })
    onSubmitted?.(submission.task_id)
    return readTaskStream(submission.task_id, onEvent)
  },

  async cancelTask(taskId: string): Promise<void> {
    await request<{ task_id: string; status: string }>(
      `/api/tasks/${encodeURIComponent(taskId)}/cancel`,
      { method: 'POST' },
    )
  },
}
