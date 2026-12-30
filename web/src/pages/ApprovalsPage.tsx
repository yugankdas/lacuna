import { motion } from 'framer-motion'
import {
  ArrowUpRight,
  Check,
  Clock3,
  FileCode2,
  ShieldAlert,
  ShieldCheck,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { apiClient } from '../api/client'
import type {
  ApprovalListItem,
  InventionDetail,
  InventionState,
} from '../api/types'
import { JsonBlock } from '../components/JsonBlock'
import { PageHeading } from '../components/PageHeading'
import { SlideOver } from '../components/SlideOver'
import { StatusBadge } from '../components/StatusBadge'

type Filter = 'all' | 'pending' | 'awaiting_approval' | 'active' | 'failed'

const filters: { id: Filter; label: string }[] = [
  { id: 'all', label: 'All inventions' },
  { id: 'pending', label: 'Pending' },
  { id: 'awaiting_approval', label: 'Awaiting approval' },
  { id: 'active', label: 'Active' },
  { id: 'failed', label: 'Failed' },
]

function visibleStatus(state: InventionState): Filter {
  return ['generation_failed', 'failed', 'validation_failed'].includes(state)
    ? 'failed'
    : state === 'awaiting_approval' || state === 'pending' || state === 'active'
      ? state
      : 'all'
}

function ActionButton({
  action,
  disabled,
  busy,
  onClick,
}: {
  action: 'approve' | 'reject' | 'activate'
  disabled: boolean
  busy: boolean
  onClick: () => void
}) {
  const isApprove = action === 'approve'
  const isReject = action === 'reject'
  const Icon = isApprove ? Check : isReject ? X : ArrowUpRight
  return (
    <button
      type="button"
      disabled={disabled || busy}
      onClick={onClick}
      className={`inline-flex h-10 items-center justify-center gap-2 rounded-lg px-4 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
        isApprove
          ? 'border border-white/10 bg-white/[0.045] text-white/80 hover:border-white/20 hover:bg-white/[0.08]'
          : isReject
            ? 'border border-rose-400/20 bg-rose-500/[0.06] text-rose-100 hover:border-rose-400/35 hover:bg-rose-500/[0.12]'
            : 'bg-[#f97316] text-[#0b0706] hover:bg-orange-400'
      }`}
    >
      <Icon size={16} />
      {busy
        ? 'Saving…'
        : isApprove
          ? 'Approve version'
          : isReject
            ? 'Reject version'
            : 'Activate version'}
    </button>
  )
}

export default function ApprovalsPage() {
  const [items, setItems] = useState<ApprovalListItem[]>([])
  const [filter, setFilter] = useState<Filter>('all')
  const [selected, setSelected] = useState<InventionDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [busyAction, setBusyAction] = useState<
    'approve' | 'reject' | 'activate' | null
  >(null)
  const [error, setError] = useState('')

  async function refresh() {
    try {
      setItems(await apiClient.listApprovals())
      setError('')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load queue.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    void apiClient
      .listApprovals()
      .then((records) => {
        if (active) {
          setItems(records)
          setError('')
        }
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(
            cause instanceof Error ? cause.message : 'Could not load queue.',
          )
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const visibleItems = useMemo(
    () =>
      items.filter(
        ({ invention }) =>
          filter === 'all' || visibleStatus(invention.state) === filter,
      ),
    [filter, items],
  )

  async function openDetail(inventionId: string, version: number) {
    setError('')
    try {
      const detail = await apiClient.getInvention(inventionId, version)
      setSelected(detail)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load detail.')
    }
  }

  async function act(action: 'approve' | 'reject' | 'activate') {
    if (!selected) return
    setBusyAction(action)
    setError('')
    try {
      const updated = await apiClient.decideApproval({
        invention_id: selected.invention.invention_id,
        version: selected.invention.version,
        action,
      })
      setSelected(updated)
      await refresh()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Action failed.')
    } finally {
      setBusyAction(null)
    }
  }

  const approvalPending =
    selected?.approval?.decision === 'pending' &&
    selected.validation.status === 'passed'
  const canActivate =
    selected?.approval?.decision === 'approved' &&
    selected.invention.state !== 'active'

  return (
    <>
      <PageHeading
        eyebrow="Human review"
        title="Approvals"
        description="Inspect generated contracts and sandbox evidence. Approval and activation are separate, explicit actions."
        action={
          <div className="flex items-center gap-2 text-sm text-white/60">
            <ShieldCheck size={16} className="text-white/55" />
            Human gate enabled
          </div>
        }
      />

      <div className="mb-6 flex flex-wrap items-center gap-2">
        {filters.map(({ id, label }) => (
          <button
            type="button"
            key={id}
            onClick={() => setFilter(id)}
            className={`relative rounded-lg border px-3 py-2 text-sm transition-colors ${
              filter === id
                ? 'border-[#f97316]/50 bg-[#f97316]/[0.06] text-[#f97316]'
                : 'border-white/[0.08] bg-white/[0.02] text-white/55 hover:border-white/15 hover:text-white/80'
            }`}
          >
            {filter === id && (
              <motion.span
                layoutId="approval-filter"
                className="absolute inset-0 rounded-lg bg-[#f97316]/[0.04]"
                transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
              />
            )}
            <span className="relative">{label}</span>
          </button>
        ))}
        <span className="ml-auto text-sm tabular-nums text-white/50">
          {visibleItems.length} records
        </span>
      </div>

      {error && (
        <div
          role="alert"
          className="mb-4 rounded-lg border border-rose-400/20 bg-rose-500/[0.06] px-4 py-3 text-sm text-rose-100"
        >
          {error}
        </div>
      )}

      <section className="panel overflow-hidden">
        <div className="grid grid-cols-[minmax(0,1.8fr)_minmax(110px,0.8fr)_minmax(120px,0.8fr)_28px] items-center gap-4 border-b border-white/[0.06] px-5 py-3 text-xs font-medium text-white/50 max-sm:grid-cols-[minmax(0,1fr)_auto]">
          <span>Invention</span>
          <span className="max-sm:hidden">Validation</span>
          <span className="max-sm:hidden">Lifecycle</span>
          <span />
        </div>
        {loading ? (
          <div className="px-5 py-12 text-center text-sm text-white/55">
            Loading review queue…
          </div>
        ) : visibleItems.length === 0 ? (
          <div className="px-5 py-12 text-center text-sm text-white/55">
            No inventions in this status
          </div>
        ) : (
          <div className="divide-y divide-white/[0.045]">
            {visibleItems.map(({ invention, decision, validation_status }) => (
              <motion.button
                type="button"
                key={`${invention.invention_id}-${invention.version}`}
                onClick={() =>
                  void openDetail(invention.invention_id, invention.version)
                }
                className="grid w-full grid-cols-[minmax(0,1.8fr)_minmax(110px,0.8fr)_minmax(120px,0.8fr)_28px] items-center gap-4 px-5 py-4 text-left transition-colors hover:bg-white/[0.035] max-sm:grid-cols-[minmax(0,1fr)_auto]"
              >
                <div className="flex min-w-0 items-center gap-3">
                  <div className="grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.03] text-white/55">
                    <FileCode2 size={16} />
                  </div>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-medium text-white/85">
                        {invention.name}
                      </span>
                      <span className="rounded-md border border-white/[0.08] px-2 py-1 text-xs tabular-nums text-white/50">
                        v{invention.version}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-sm text-white/55">
                      {invention.rationale}
                    </p>
                  </div>
                </div>
                <div className="max-sm:hidden">
                  <StatusBadge value={validation_status} />
                </div>
                <div className="max-sm:hidden">
                  <StatusBadge value={invention.state} />
                  {decision === 'approved' && invention.state !== 'active' && (
                    <span className="ml-2 text-xs text-emerald-200/75">
                      approved
                    </span>
                  )}
                </div>
                <ArrowUpRight
                  size={16}
                  className="text-white/25 max-sm:hidden"
                />
              </motion.button>
            ))}
          </div>
        )}
      </section>

      <div className="mt-4 flex items-start gap-3 rounded-xl border border-white/[0.08] bg-white/[0.02] p-4 text-sm leading-6 text-white/60">
        <ShieldAlert size={16} className="mt-1 shrink-0 text-amber-200/70" />
        <p>
          Docker or Podman validation must pass before review. An approval does
          not activate source code; activation always requires its own explicit
          action.
        </p>
      </div>

      <SlideOver
        open={selected !== null}
        onClose={() => setSelected(null)}
        title={selected?.invention.name ?? 'Invention detail'}
        eyebrow={
          selected
            ? `Version ${selected.invention.version} · ${selected.invention.state.replaceAll('_', ' ')}`
            : 'Invention detail'
        }
      >
        {selected && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge value={selected.invention.state} />
              <StatusBadge value={selected.validation.status} />
              <span className="ml-auto text-xs text-white/50">
                {selected.invention.invention_id}
              </span>
            </div>
            <p className="text-xs leading-6 text-white/55">
              {selected.invention.rationale}
            </p>

            <section>
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-sm font-medium text-white/85">
                  Specification contract
                </h3>
                <span className="text-xs text-white/50">JSON Schema</span>
              </div>
              <JsonBlock value={selected.specification} />
            </section>

            <section className="rounded-xl border border-white/[0.07] bg-white/[0.025] p-4">
              <div className="flex items-center gap-2">
                {selected.validation.status === 'passed' ? (
                  <ShieldCheck size={15} className="text-emerald-300" />
                ) : (
                  <ShieldAlert size={15} className="text-rose-300" />
                )}
                <h3 className="text-sm font-medium text-white/85">
                  Sandbox validation evidence
                </h3>
              </div>
              <p className="mt-3 text-sm leading-6 text-white/65">
                {selected.validation.summary}
              </p>
              <div className="mt-3 flex items-center gap-2 text-sm text-white/60">
                <span className="ml-auto text-xs text-white/50">
                  {selected.validation.environment}
                </span>
              </div>
              {selected.validation_report ? (
                <div className="mt-3">
                  <JsonBlock value={selected.validation_report} />
                </div>
              ) : (
                <p className="mt-3 text-sm text-white/55">
                  No validation report is stored for this version.
                </p>
              )}
            </section>

            <section>
              <div className="mb-2 flex items-center justify-between gap-3">
                <h3 className="text-sm font-medium text-white/85">
                  Read-only source
                </h3>
                <span className="inline-flex items-center gap-2 text-xs text-white/50">
                  <Clock3 size={14} /> Immutable preview
                </span>
              </div>
              <JsonBlock
                value={selected.implementation}
                language="python · read only"
              />
              <div className="mt-3 break-all rounded-lg border border-white/[0.06] bg-black/20 px-3 py-2 font-mono text-xs leading-5 text-white/50">
                SHA-256 · {selected.artifact_sha256}
              </div>
            </section>

            {selected.approval?.reason && (
              <div className="rounded-lg border border-white/[0.06] p-4 text-sm leading-6 text-white/55">
                Review note: {selected.approval.reason}
              </div>
            )}

            <div className="sticky bottom-0 -mx-6 border-t border-white/[0.08] bg-[#140d0b]/90 px-6 py-4 sm:-mx-8 sm:px-8">
              {selected.invention.state === 'active' ? (
                <div className="flex items-center justify-center gap-2 text-sm font-medium text-emerald-200/85">
                  <Check size={16} /> Active version
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-3">
                  <ActionButton
                    action="approve"
                    disabled={!approvalPending}
                    busy={busyAction === 'approve'}
                    onClick={() => void act('approve')}
                  />
                  {approvalPending ? (
                    <ActionButton
                      action="reject"
                      disabled={false}
                      busy={busyAction === 'reject'}
                      onClick={() => void act('reject')}
                    />
                  ) : (
                    <ActionButton
                      action="activate"
                      disabled={!canActivate}
                      busy={busyAction === 'activate'}
                      onClick={() => void act('activate')}
                    />
                  )}
                </div>
              )}
              <p className="mt-3 flex items-center justify-center gap-2 text-xs text-white/45">
                <X size={14} />
                Approve or reject first; activation is always separate.
              </p>
            </div>
          </div>
        )}
      </SlideOver>
    </>
  )
}
