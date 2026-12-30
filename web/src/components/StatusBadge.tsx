import type { ReactNode } from 'react'

const styles: Record<string, string> = {
  active: 'border-[#f97316]/30 bg-[#f97316]/[0.08] text-[#f97316]',
  approved: 'border-emerald-400/20 bg-emerald-400/[0.06] text-emerald-200',
  awaiting_approval: 'border-amber-300/20 bg-amber-300/[0.06] text-amber-100',
  pending: 'border-amber-300/20 bg-amber-300/[0.06] text-amber-100',
  planned: 'border-white/[0.08] bg-white/[0.035] text-white/65',
  running: 'border-white/[0.08] bg-white/[0.035] text-white/65',
  completed: 'border-emerald-400/20 bg-emerald-400/[0.06] text-emerald-200',
  failed: 'border-rose-400/20 bg-rose-400/[0.06] text-rose-200',
  generation_failed: 'border-rose-400/20 bg-rose-400/[0.06] text-rose-200',
  partially_failed: 'border-rose-400/20 bg-rose-400/[0.06] text-rose-200',
  blocked: 'border-rose-400/20 bg-rose-400/[0.06] text-rose-200',
  needs_clarification: 'border-amber-300/20 bg-amber-300/[0.06] text-amber-100',
  in_progress: 'border-white/[0.08] bg-white/[0.035] text-white/65',
  rejected: 'border-rose-400/20 bg-rose-400/[0.06] text-rose-200',
  modification_requested: 'border-amber-300/20 bg-amber-300/[0.06] text-amber-100',
  passed: 'border-emerald-400/20 bg-emerald-400/[0.06] text-emerald-200',
  not_run: 'border-white/[0.08] bg-white/[0.035] text-white/55',
  disabled: 'border-white/[0.08] bg-white/[0.035] text-white/55',
}

export function StatusBadge({
  value,
  children,
}: {
  value: string
  children?: ReactNode
}) {
  const label = children ?? value.replaceAll('_', ' ')
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-md border px-2 py-1 text-xs font-medium capitalize ${
        styles[value] ?? styles.not_run
      }`}
    >
      {value === 'active' && (
        <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      )}
      {label}
    </span>
  )
}
