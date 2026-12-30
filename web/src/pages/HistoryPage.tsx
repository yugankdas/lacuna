import { AnimatePresence, motion } from 'framer-motion'
import {
  ChevronDown,
  ChevronRight,
  Clock3,
  GitBranch,
  ScrollText,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { apiClient } from '../api/client'
import type { HistoryResponse, HistoryTask } from '../api/types'
import { PageHeading } from '../components/PageHeading'
import { StatusBadge } from '../components/StatusBadge'

function HistoryItem({ item }: { item: HistoryTask }) {
  const [expanded, setExpanded] = useState(false)
  return (
    <article className="panel overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
        className="flex w-full items-start gap-4 px-4 py-5 text-left transition-colors hover:bg-white/[0.035] sm:px-5"
      >
        <div className="mt-0.5 grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.03] text-white/55">
          <ScrollText size={17} />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge value={item.status} />
            <span className="inline-flex items-center gap-2 text-xs text-white/50">
              <Clock3 size={14} />
              {new Date(item.created_at).toLocaleString([], {
                month: 'short',
                day: 'numeric',
                hour: '2-digit',
                minute: '2-digit',
              })}
            </span>
          </div>
          <h2 className="mt-2 text-sm font-medium leading-6 text-white/85">
            {item.objective}
          </h2>
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-white/50">
            <span>task · {item.task_id}</span>
            <span className="inline-flex items-center gap-1">
              <GitBranch size={10} /> plan · {item.plan_id}
            </span>
            {item.batch_id && <span>batch · {item.batch_id}</span>}
          </div>
        </div>
        <span className="mt-2 text-white/30">
          {expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
        </span>
      </button>
      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="border-t border-white/[0.06] px-4 py-4 sm:px-5">
              <div className="mb-4 grid gap-3 sm:grid-cols-3">
                <Identifier label="Task" value={item.task_id} />
                <Identifier label="Plan" value={item.plan_id ?? '—'} />
                <Identifier label="Invention batch" value={item.batch_id ?? '—'} />
              </div>
              <h3 className="mb-3 text-sm font-medium text-white/75">
                Execution log
              </h3>
              <div className="rounded-xl border border-white/[0.06] bg-black/20 px-3">
                {item.log.map((event) => (
                  <div
                    key={event.trace_id}
                    className="flex gap-3 border-b border-white/[0.045] py-3 last:border-0"
                  >
                    <span
                      className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${
                        event.level === 'warning'
                          ? 'bg-amber-300'
                          : event.level === 'success'
                            ? 'bg-emerald-300'
                            : 'bg-white/35'
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-xs text-white/50">
                        {event.event_type.replaceAll('_', ' ')}
                      </div>
                      <p className="mt-1 text-sm leading-6 text-white/65">
                        {event.message}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </article>
  )
}

function RecordGroup({
  title,
  items,
}: {
  title: string
  items: Array<{ id: string; label: string; status: string }>
}) {
  return (
    <section className="panel p-4">
      <h2 className="mb-3 text-sm font-medium text-white/80">
        {title} <span className="text-white/30">· {items.length}</span>
      </h2>
      {items.length === 0 ? (
        <p className="text-sm text-white/50">No records</p>
      ) : (
        <div className="space-y-3">
          {items.slice(0, 4).map((item) => (
            <div key={item.id} className="flex items-start gap-3 text-sm">
              <StatusBadge value={item.status} />
              <div className="min-w-0">
                <p className="truncate text-white/65">{item.label}</p>
                <p className="truncate text-xs text-white/45">{item.id}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

function Identifier({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
      <p className="mb-2 text-xs text-white/50">
        {label}
      </p>
      <p className="truncate text-sm text-white/65">{value}</p>
    </div>
  )
}

export default function HistoryPage() {
  const [history, setHistory] = useState<HistoryResponse>({
    tasks: [],
    autonomous_plans: [],
    invention_batches: [],
  })
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    apiClient
      .listHistory()
      .then(setHistory)
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : 'Could not load history.'),
      )
      .finally(() => setLoading(false))
  }, [])

  return (
    <>
      <PageHeading
        eyebrow="Past runs"
        title="History"
        description="Past tasks with their plans, invention batches, and execution traces in one readable timeline."
        action={
          <div className="flex items-center gap-2 text-sm text-white/60">
            <Clock3 size={16} className="text-white/55" />
            Recent activity
          </div>
        }
      />
      {error && (
        <div
          role="alert"
          className="mb-4 rounded-lg border border-rose-400/20 bg-rose-500/[0.06] px-4 py-3 text-sm text-rose-100"
        >
          {error}
        </div>
      )}
      {!loading && (
        <div className="mb-5 grid gap-4 sm:grid-cols-2">
          <RecordGroup
            title="Autonomous plans"
            items={history.autonomous_plans.map((item) => ({
              id: String(item.plan_id ?? 'unknown'),
              label: String(item.objective ?? item.status ?? ''),
              status: String(item.status ?? 'unknown'),
            }))}
          />
          <RecordGroup
            title="Invention batches"
            items={history.invention_batches.map((item) => ({
              id: String(item.batch_id ?? 'unknown'),
              label: String(item.objective ?? item.status ?? ''),
              status: String(item.status ?? 'unknown'),
            }))}
          />
        </div>
      )}
      {loading ? (
        <div className="panel px-5 py-12 text-center text-sm text-white/55">
          Loading history…
        </div>
      ) : history.tasks.length === 0 ? (
        <div className="panel px-5 py-12 text-center text-sm text-white/55">
          No tasks in this workspace yet
        </div>
      ) : (
        <div className="space-y-4">
          {history.tasks.map((item) => (
            <motion.div
              key={item.task_id}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            >
              <HistoryItem item={item} />
            </motion.div>
          ))}
        </div>
      )}
    </>
  )
}
