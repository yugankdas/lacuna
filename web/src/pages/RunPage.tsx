import { AnimatePresence, motion } from 'framer-motion'
import {
  AlertCircle,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  CircleCheck,
  FileText,
  LoaderCircle,
  MessageSquareText,
  Square,
  Terminal,
  UserRound,
  Workflow,
} from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { apiClient, TaskCancelledError } from '../api/client'
import type { Plan, RunResult, TraceEvent } from '../api/types'
import { JsonBlock } from '../components/JsonBlock'
import { MarkdownMessage } from '../components/MarkdownMessage'

interface ChatTurn {
  id: string
  prompt: string
  workspaceFile: string
  events: TraceEvent[]
  result: RunResult | null
  status: 'running' | 'completed' | 'failed' | 'cancelled'
  error: string | null
}

const suggestions = [
  'Read and summarize a file in my workspace',
  'Find the right capabilities for a workflow',
  'Turn a set of requirements into a workflow',
]

function TraceRow({ event }: { event: TraceEvent }) {
  const marker =
    event.event_type === 'capability-gap' ||
    event.event_type === 'capability_gap'
      ? 'gap'
      : event.event_type === 'capability-match' ||
          event.event_type === 'capability_match'
        ? 'match'
        : event.event_type === 'tool'
          ? 'tool'
          : 'trace'

  return (
    <div className="flex gap-3 border-b border-white/[0.06] py-3 last:border-0">
      <div className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center">
        {event.level === 'success' ? (
          <CircleCheck size={14} className="text-emerald-300/80" />
        ) : event.level === 'warning' ? (
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
        ) : event.event_type === 'tool' ? (
          <Terminal size={15} className="text-white/50" />
        ) : (
          <span className="h-1 w-1 rounded-full bg-white/30" />
        )}
      </div>
      <div className="min-w-0 flex-1">
        <div className="mb-1 flex flex-wrap items-center gap-x-2 gap-y-1">
          <span
            className={`text-xs capitalize ${
              marker === 'gap'
                ? 'text-amber-200/85'
                : marker === 'match'
                  ? 'text-emerald-200/85'
                  : marker === 'tool'
                    ? 'text-white/55'
                    : 'text-white/50'
            }`}
          >
            {marker}
          </span>
          <span className="text-xs tabular-nums text-white/40">
            {new Date(event.created_at).toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
              second: '2-digit',
            })}
          </span>
        </div>
        <p className="text-sm leading-6 text-white/75">{event.message}</p>
      </div>
    </div>
  )
}

function PlanFlow({ plan, running }: { plan: Plan | null; running: boolean }) {
  const [expanded, setExpanded] = useState(false)
  if (!plan) {
    return (
      <section className="panel p-4 text-sm text-white/55">
        A validated plan will appear here when the runtime creates one.
      </section>
    )
  }
  return (
    <section className="panel overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((value) => !value)}
        className="flex w-full items-center gap-3 px-4 py-4 text-left"
        aria-expanded={expanded}
      >
        <div className="grid h-9 w-9 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.035] text-white/55">
        <Workflow size={17} />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium text-white/85">
            {plan.status === 'blocked' ? 'Planning blocked' : 'Execution plan'}
          </div>
          <div className="mt-1 truncate text-xs text-white/50">
            {plan.plan_id} · {plan.status} · {plan.operations.length} operations
          </div>
        </div>
        {expanded ? (
          <ChevronDown size={15} className="text-white/35" />
        ) : (
          <ChevronRight size={15} className="text-white/35" />
        )}
      </button>
      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="border-t border-white/[0.06] px-4 pb-4 pt-4">
              <div className="mb-4 rounded-lg bg-white/[0.025] p-4">
                <div className="mb-2 text-xs text-white/50">
                  Task inputs
                </div>
                {plan.task_inputs.map((input) => (
                  <div key={input.input_id} className="flex gap-3 text-sm">
                    <span className="text-white/75">
                      {input.input_id}
                    </span>
                    <span className="text-white/55">{input.description}</span>
                  </div>
                ))}
              </div>
              <div className="space-y-3">
                {plan.operations.map((operation, index) => {
                  const binding = plan.input_bindings.find(
                    (item) => item.operation_id === operation.operation_id,
                  )
                  return (
                    <div
                      key={operation.operation_id}
                      className="relative flex gap-3"
                    >
                      {index < plan.operations.length - 1 && (
                        <span className={`absolute left-3 top-8 h-[calc(100%-8px)] w-px ${
                          running ? 'bg-[#f97316]/60' : 'bg-white/[0.1]'
                        }`} />
                      )}
                      <span className="relative grid h-7 w-7 shrink-0 place-items-center rounded-full border border-white/10 bg-[#15100f] text-xs tabular-nums text-white/55">
                        {String(index + 1).padStart(2, '0')}
                      </span>
                      <div className="min-w-0 flex-1 pb-2">
                        <div className="text-sm font-medium text-white/80">
                          {operation.operation_id}
                        </div>
                        <p className="mt-1 text-sm leading-5 text-white/55">
                          {operation.description}
                        </p>
                        {binding && (
                          <div className="mt-2 inline-flex max-w-full items-center gap-2 rounded-md border border-white/[0.07] bg-white/[0.025] px-2 py-1 text-xs text-white/55">
                            <span className="text-white/70">
                              {binding.source_type}
                            </span>
                            <span>←</span>
                            <span className="truncate">
                              {binding.source_id}
                              {binding.source_property
                                ? `.${binding.source_property}`
                                : ''}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
              <div className="mt-3 border-t border-white/[0.06] pt-4">
                <div className="mb-3 text-xs text-white/50">
                  Outputs
                </div>
                <div className="space-y-2">
                  {plan.outputs.map((output) => (
                    <div
                      key={output.output_id}
                      className="flex items-start gap-3 text-sm"
                    >
                      <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-300/70" />
                      <div>
                        <div className="font-medium text-white/75">
                          {output.output_id}
                        </div>
                        <p className="mt-1 text-sm text-white/55">
                          {output.description}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  )
}

export default function RunPage() {
  const navigate = useNavigate()
  const [prompt, setPrompt] = useState('')
  const [workspaceFiles, setWorkspaceFiles] = useState<string[]>([])
  const [workspaceFile, setWorkspaceFile] = useState('')
  const [runtimeStatus, setRuntimeStatus] = useState<
    'connecting' | 'ready' | 'offline'
  >('connecting')
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null)
  const [turns, setTurns] = useState<ChatTurn[]>([])
  const [workspaceError, setWorkspaceError] = useState('')
  const [activeTaskId, setActiveTaskId] = useState<string | null>(null)
  const threadRef = useRef<HTMLDivElement>(null)
  const promptRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    apiClient
      .getState()
      .then((state) => {
        setWorkspaceFiles(state.workspace_files)
        setRuntimeStatus('ready')
      })
      .catch((cause: unknown) => {
        setRuntimeStatus('offline')
        setWorkspaceError(
          cause instanceof Error ? cause.message : 'Could not load workspace files.',
        )
      })
  }, [])

  useEffect(() => {
    const thread = threadRef.current
    if (thread) {
      thread.scrollTo({ top: thread.scrollHeight, behavior: 'smooth' })
    }
  }, [turns])

  const isRunning = activeTurnId !== null

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!prompt.trim() || isRunning) return
    const submittedPrompt = prompt.trim()
    if (submittedPrompt === '/approvals') {
      navigate('/approvals')
      setPrompt('')
      return
    }
    const turnId = crypto.randomUUID()
    const selectedFile = workspaceFile
    setTurns((current) => [
      ...current,
      {
        id: turnId,
        prompt: submittedPrompt,
        workspaceFile: selectedFile,
        events: [],
        result: null,
        status: 'running',
        error: null,
      },
    ])
    setPrompt('')
    setActiveTurnId(turnId)
    try {
      const completed = await apiClient.runTask(
        submittedPrompt,
        selectedFile || null,
        (item) =>
          setTurns((current) =>
            current.map((turn) =>
              turn.id === turnId
                ? { ...turn, events: [...turn.events, item] }
                : turn,
            ),
          ),
        setActiveTaskId,
      )
      setTurns((current) =>
        current.map((turn) =>
          turn.id === turnId
            ? { ...turn, result: completed, status: 'completed' }
            : turn,
        ),
      )
    } catch (cause) {
      setTurns((current) =>
        current.map((turn) =>
          turn.id === turnId
            ? {
                ...turn,
                status:
                  cause instanceof TaskCancelledError ? 'cancelled' : 'failed',
                error:
                  cause instanceof TaskCancelledError
                    ? null
                    : cause instanceof Error
                      ? cause.message
                      : 'Task run failed.',
              }
            : turn,
        ),
      )
      if (cause instanceof TaskCancelledError) {
        window.setTimeout(() => promptRef.current?.focus(), 0)
      }
    } finally {
      setActiveTurnId(null)
      setActiveTaskId(null)
    }
  }

  async function stopTask() {
    if (!activeTurnId || !activeTaskId) return
    const turnId = activeTurnId
    try {
      await apiClient.cancelTask(activeTaskId)
    } catch (cause) {
      setTurns((current) =>
        current.map((turn) =>
          turn.id === turnId
            ? {
                ...turn,
                error: `Could not stop this task: ${
                  cause instanceof Error ? cause.message : 'Unknown error.'
                }`,
              }
            : turn,
        ),
      )
    }
  }

  return (
    <section className="mx-auto flex h-[calc(100dvh-160px)] min-h-[420px] max-w-[960px] flex-col">
      <header className="flex shrink-0 items-center justify-between border-b border-white/[0.06] pb-3">
        <div className="flex items-center gap-2">
          <MessageSquareText size={16} className="text-white/55" />
          <h1 className="text-sm font-medium text-white/85">Chat</h1>
          <span className="text-sm text-white/45">/ Lacuna</span>
        </div>
        <div className="inline-flex items-center gap-2 text-xs text-white/55">
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              runtimeStatus === 'ready'
                ? 'bg-emerald-300'
                : runtimeStatus === 'offline'
                  ? 'bg-rose-300'
                  : 'bg-white/40'
            }`}
          />
          {runtimeStatus === 'ready'
            ? 'Runtime connected'
            : runtimeStatus === 'offline'
              ? 'Runtime offline'
              : 'Connecting'}
        </div>
      </header>

      <div
        ref={threadRef}
        className="app-scroll min-h-0 flex-1 overflow-y-auto py-5 sm:py-7"
        aria-live="polite"
      >
        {workspaceError && (
          <div
            role="alert"
            className="mb-5 flex items-start gap-3 rounded-xl border border-rose-400/20 bg-rose-500/[0.06] p-4 text-sm leading-6 text-rose-100/85"
          >
            <AlertCircle size={16} className="mt-1 shrink-0" />
            <span>{workspaceError}</span>
          </div>
        )}

        {turns.length === 0 ? (
          <div className="flex min-h-full flex-col items-center justify-center px-4 pb-8 text-center">
            <h2 className="text-3xl font-medium leading-tight text-white sm:text-4xl">
              What should Lacuna run?
            </h2>
            <p className="mt-3 max-w-[520px] text-base leading-6 text-white/60">
              Describe the task. Lacuna will show the plan, tool calls, and
              results in this conversation.
            </p>
            <div className="mt-8 flex max-w-[720px] flex-wrap justify-center gap-3">
              {suggestions.map((suggestion) => (
                <button
                  type="button"
                  key={suggestion}
                  onClick={() => setPrompt(suggestion)}
                  className="rounded-lg border border-white/[0.1] bg-white/[0.025] px-4 py-3 text-sm text-white/65 transition-colors hover:border-white/20 hover:bg-white/[0.05] hover:text-white"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-[800px] space-y-8">
            {turns.map((turn) => {
              const plan =
                turn.result?.plan ??
                (turn.events.find((event) => event.event_type === 'plan')
                  ?.details.plan as Plan | undefined) ??
                null
              const assistantEvent = [...turn.events]
                .reverse()
                .find((event) => event.event_type === 'assistant')
              const workEvents = turn.events.filter(
                (event) =>
                  event.event_type !== 'assistant' &&
                  event.event_type !== 'error' &&
                  event.event_type !== 'plan',
              )
              const responseText =
                typeof turn.result?.output.text === 'string'
                  ? turn.result.output.text
                  : assistantEvent?.message

              return (
                <article key={turn.id} className="space-y-6">
                  <div className="flex justify-end gap-3">
                    <div className="max-w-[88%]">
                      <div className="mb-2 flex items-center justify-end gap-2 text-xs text-white/45">
                        <span>You</span>
                      </div>
                      <div className="rounded-2xl rounded-tr-md border border-white/[0.08] bg-white/[0.055] px-4 py-3 text-sm leading-6 text-white/90">
                        <p className="whitespace-pre-wrap">{turn.prompt}</p>
                        {turn.workspaceFile && (
                          <div className="mt-3 inline-flex items-center gap-2 rounded-md border border-white/[0.08] bg-black/20 px-3 py-2 text-xs text-white/60">
                            <FileText size={14} />
                            {turn.workspaceFile}
                          </div>
                        )}
                      </div>
                    </div>
                    <div className="mt-6 grid h-8 w-8 shrink-0 place-items-center rounded-full border border-white/[0.09] bg-white/[0.04] text-white/55">
                      <UserRound size={16} />
                    </div>
                  </div>

                  <div className="flex items-start gap-3">
                    <div className="mt-6 grid h-8 w-8 shrink-0 place-items-center rounded-full border border-white/[0.09] bg-white/[0.04] text-white/65">
                      <Workflow size={16} />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="mb-3 flex items-center gap-2 text-sm">
                        <span className="font-medium text-white/85">Lacuna</span>
                        <span className="text-white/20">·</span>
                        <span className="text-white/55">
                          {turn.status === 'running'
                            ? 'Working'
                            : turn.status === 'failed'
                              ? 'Run failed'
                              : turn.status === 'cancelled'
                                ? 'Stopped'
                              : 'Completed'}
                        </span>
                        {turn.status === 'running' && (
                          <span className="ml-1 flex items-center gap-2 text-[#f97316]">
                            <span className="h-1.5 w-1.5 rounded-full bg-[#f97316]" />
                            Live
                          </span>
                        )}
                      </div>

                      {(plan || workEvents.length > 0 || turn.status === 'running') && (
                        <section className="mb-4 overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.025]">
                          <header className="flex items-center gap-3 border-b border-white/[0.06] px-4 py-3">
                            <Terminal size={16} className="text-white/55" />
                            <span className="text-sm font-medium text-white/80">
                              Work
                            </span>
                            <span className="text-xs text-white/45">
                              {turn.status === 'running'
                                ? 'Live activity'
                                : `${workEvents.length} updates`}
                            </span>
                            {turn.status === 'completed' && (
                              <CircleCheck
                                size={13}
                                className="ml-auto text-emerald-300/70"
                              />
                            )}
                          </header>
                          <div className="px-3.5 sm:px-4">
                            {plan && (
                              <div className="py-4">
                                <PlanFlow
                                  plan={plan}
                                  running={turn.status === 'running'}
                                />
                              </div>
                            )}
                            {workEvents.map((event) => (
                              <TraceRow
                                key={event.trace_id}
                                event={event}
                              />
                            ))}
                            {turn.status === 'running' && (
                              <div className="flex items-center gap-3 py-4 text-sm text-white/55">
                                <LoaderCircle
                                  size={16}
                                  className="animate-spin"
                                />
                                {turn.events.length === 0
                                  ? 'Starting task…'
                                  : 'Waiting for the next update…'}
                              </div>
                            )}
                          </div>
                        </section>
                      )}

                      {turn.error && (
                        <div
                          role="alert"
                          className="mb-4 flex items-start gap-3 rounded-xl border border-rose-400/20 bg-rose-500/[0.06] p-4 text-sm leading-6 text-rose-100/85"
                        >
                          <AlertCircle size={14} className="mt-0.5 shrink-0" />
                          <span>{turn.error}</span>
                        </div>
                      )}

                      {turn.status === 'cancelled' && (
                        <p className="mb-4 text-sm text-white/55">
                          Stopped. Enter another prompt below.
                        </p>
                      )}

                      {turn.status === 'completed' && (
                        <div className="space-y-4">
                          {responseText && (
                            <MarkdownMessage>{responseText}</MarkdownMessage>
                          )}
                          {turn.result &&
                            Object.keys(turn.result.output).some(
                              (key) => key !== 'text',
                            ) && (
                              <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b0706]">
                                <div className="flex items-center gap-3 border-b border-white/[0.06] px-4 py-3 text-sm text-white/65">
                                  <CircleCheck
                                    size={13}
                                    className="text-emerald-300/70"
                                  />
                                  Result
                                  <span className="ml-auto max-w-[45%] truncate text-xs text-white/45">
                                    {turn.result.task_id}
                                  </span>
                                </div>
                                <div className="p-4">
                                  <JsonBlock
                                    value={Object.fromEntries(
                                      Object.entries(turn.result.output).filter(
                                        ([key]) => key !== 'text',
                                      ),
                                    )}
                                  />
                                </div>
                              </div>
                            )}
                          {!responseText &&
                            turn.result &&
                            Object.keys(turn.result.output).length === 0 && (
                              <p className="text-sm text-white/60">
                                Task finished.
                              </p>
                            )}
                        </div>
                      )}
                    </div>
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </div>

      <form
        onSubmit={submit}
        className="panel panel-focus shrink-0 p-4"
      >
        <label htmlFor="run-prompt" className="sr-only">
          Message Lacuna
        </label>
        <textarea
          id="run-prompt"
          ref={promptRef}
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={(event) => {
            if (
              event.key === 'Enter' &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault()
              event.currentTarget.form?.requestSubmit()
            }
          }}
          rows={2}
          placeholder={
            isRunning
              ? 'Lacuna is working…'
              : 'Message Lacuna. Describe a task or ask a question…'
          }
          disabled={isRunning}
          className="max-h-36 min-h-[56px] w-full resize-y bg-transparent px-2 py-2 text-sm leading-6 text-white/90 outline-none placeholder:text-white/40 disabled:opacity-50"
        />
        <div className="flex flex-wrap items-center gap-3 border-t border-white/[0.06] px-1 pt-3">
          <label className="inline-flex min-w-0 items-center gap-2 rounded-lg border border-white/[0.08] bg-white/[0.025] px-3 py-2 text-sm text-white/65 transition-colors hover:border-white/15">
            <FileText size={16} className="shrink-0 text-white/55" />
            <span className="hidden text-white/45 sm:inline">Workspace</span>
            <select
              value={workspaceFile}
              onChange={(event) => setWorkspaceFile(event.target.value)}
              className="max-w-[220px] cursor-pointer appearance-none truncate bg-transparent text-sm text-white/80 outline-none"
              aria-label="Select workspace file"
            >
              <option value="">No file attached</option>
              {workspaceFiles.map((file) => (
                <option key={file} value={file}>{file}</option>
              ))}
            </select>
            <ChevronDown size={14} className="shrink-0" />
          </label>
          <div className="ml-auto flex items-center gap-4">
            <span className="hidden text-xs text-white/40 sm:inline">
              Enter to send · Shift + Enter for newline
            </span>
            {isRunning ? (
              <button
                type="button"
                onClick={stopTask}
                disabled={!activeTaskId}
                className="inline-flex h-10 w-10 items-center justify-center rounded-lg bg-rose-400/15 text-rose-200 transition-colors hover:bg-rose-400/25 disabled:cursor-wait disabled:opacity-50"
                aria-label={activeTaskId ? 'Stop task' : 'Task starting'}
                title={activeTaskId ? 'Stop task' : 'Task starting'}
              >
                {activeTaskId ? (
                  <Square size={15} fill="currentColor" />
                ) : (
                  <LoaderCircle size={16} className="animate-spin" />
                )}
              </button>
            ) : (
              <button
                type="submit"
                disabled={!prompt.trim()}
                className="inline-flex h-10 w-10 items-center justify-center rounded-lg bg-[#f97316] text-[#0b0706] transition-colors hover:bg-orange-400 disabled:cursor-not-allowed disabled:opacity-40"
                aria-label="Send message"
                title="Send message"
              >
                <ArrowUp size={17} />
              </button>
            )}
          </div>
        </div>
        <p className="mt-3 px-2 text-xs leading-5 text-white/40">
          New capabilities always require human approval and explicit activation.
        </p>
      </form>
    </section>
  )
}
