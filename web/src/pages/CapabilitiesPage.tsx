import { motion } from 'framer-motion'
import {
  ArrowUpRight,
  Boxes,
  CheckCircle2,
  FlaskConical,
  Search,
  Wrench,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { apiClient } from '../api/client'
import type { Capability, QuickTestResult } from '../api/types'
import { JsonBlock } from '../components/JsonBlock'
import { PageHeading } from '../components/PageHeading'
import { SlideOver } from '../components/SlideOver'
import { StatusBadge } from '../components/StatusBadge'

type SourceFilter = 'all' | 'built_in' | 'invented'

export default function CapabilitiesPage() {
  const [capabilities, setCapabilities] = useState<Capability[]>([])
  const [filter, setFilter] = useState<SourceFilter>('all')
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState<Capability | null>(null)
  const [testResult, setTestResult] = useState<QuickTestResult | null>(null)
  const [testInputs, setTestInputs] = useState('{}')
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    apiClient
      .listCapabilities()
      .then(setCapabilities)
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : 'Could not load tools.'),
      )
  }, [])

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return capabilities.filter((capability) => {
      const sourceMatches =
        filter === 'all' || capability.source === filter
      const queryMatches =
        !needle ||
        capability.name.toLowerCase().includes(needle) ||
        capability.description.toLowerCase().includes(needle) ||
        capability.category.toLowerCase().includes(needle)
      return sourceMatches && queryMatches
    })
  }, [capabilities, filter, query])

  async function runQuickTest() {
    if (!selected) return
    setTesting(true)
    setTestResult(null)
    setError('')
    try {
      const inputs: unknown = JSON.parse(testInputs)
      if (!inputs || typeof inputs !== 'object' || Array.isArray(inputs)) {
        throw new Error('Quick-test inputs must be a JSON object.')
      }
      setTestResult(
        await apiClient.testCapability(
          selected.capability_id,
          inputs as Record<string, unknown>,
        ),
      )
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Quick test failed.')
    } finally {
      setTesting(false)
    }
  }

  return (
    <>
      <PageHeading
        eyebrow="Tool registry"
        title="Capabilities"
        description="A clear view of tools Lacuna can compose. Invented capabilities remain versioned and governed by the approval lifecycle."
        action={
          <div className="flex items-center gap-2 text-sm text-white/60">
            <Boxes size={16} className="text-white/55" />
            {capabilities.length} registered
          </div>
        }
      />

      <div className="mb-6 flex flex-wrap items-center gap-3">
        {([
          ['all', 'All tools'],
          ['built_in', 'Built-in'],
          ['invented', 'Invented'],
        ] as const).map(([id, label]) => (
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
                layoutId="capability-filter"
                className="absolute inset-0 rounded-lg bg-[#f97316]/[0.04]"
                transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
              />
            )}
            <span className="relative">{label}</span>
          </button>
        ))}
        <label className="ml-auto flex min-w-[220px] items-center gap-3 rounded-lg border border-white/[0.08] bg-white/[0.025] px-3 py-2.5 text-white/50 focus-within:border-[#f97316]/40">
          <Search size={16} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search tools"
            className="w-full bg-transparent text-sm text-white/80 outline-none placeholder:text-white/40"
          />
        </label>
      </div>

      {error && (
        <div
          role="alert"
          className="mb-4 rounded-lg border border-rose-400/20 bg-rose-500/[0.06] px-4 py-3 text-sm text-rose-100"
        >
          {error}
        </div>
      )}

      {visible.length === 0 ? (
        <div className="panel grid min-h-[220px] place-items-center text-center">
          <div>
            <Search size={20} className="mx-auto mb-3 text-white/25" />
            <p className="text-sm text-white/60">No tools found</p>
            <p className="mt-2 text-sm text-white/45">
              Try another search or source filter
            </p>
          </div>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {visible.map((capability) => (
            <button
              type="button"
              key={capability.capability_id}
              onClick={() => {
                setSelected(capability)
                setTestResult(null)
                setError('')
              }}
              className="panel group p-5 text-left transition-colors hover:border-white/15 hover:bg-white/[0.035]"
            >
              <div className="flex items-start gap-3">
                <div
                  className={`grid h-10 w-10 shrink-0 place-items-center rounded-lg border ${
                    capability.source === 'invented'
                      ? 'border-white/[0.08] bg-white/[0.035] text-white/60'
                      : 'border-white/[0.08] bg-white/[0.035] text-white/45'
                  }`}
                >
                  {capability.source === 'invented' ? (
                    <FlaskConical size={16} />
                  ) : (
                    <Wrench size={16} />
                  )}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="truncate text-sm font-medium text-white/85">
                      {capability.name}
                    </h2>
                    <span className="rounded-md border border-white/[0.08] px-2 py-1 text-xs tabular-nums text-white/50">
                      v{capability.version}
                    </span>
                  </div>
                  <p className="mt-2 min-h-12 text-sm leading-6 text-white/60">
                    {capability.description}
                  </p>
                </div>
                <ArrowUpRight
                  size={16}
                  className="mt-1 text-white/35 transition-colors group-hover:text-white/75"
                />
              </div>
              <div className="mt-4 flex items-center justify-between border-t border-white/[0.06] pt-3">
                <span className="text-xs text-white/55">
                  {capability.category}
                </span>
                <div className="flex items-center gap-2">
                  <StatusBadge value={capability.state} />
                  <span className="text-xs text-white/50">
                    {capability.source === 'built_in' ? 'Built-in' : 'Invented'}
                  </span>
                </div>
              </div>
            </button>
          ))}
        </div>
      )}

      <SlideOver
        open={selected !== null}
        onClose={() => setSelected(null)}
        title={selected?.name ?? 'Capability'}
        eyebrow={
          selected
            ? `${selected.source.replace('_', ' ')} · v${selected.version}`
            : 'Registry'
        }
      >
        {selected && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge value={selected.state} />
              <span className="rounded-md border border-white/[0.07] px-3 py-1.5 text-xs text-white/55">
                {selected.category}
              </span>
              <span className="rounded-md border border-white/[0.07] px-3 py-1.5 text-xs text-white/55">
                Execution · {selected.execution_policy}
              </span>
            </div>
            <p className="text-sm leading-6 text-white/65">
              {selected.description}
            </p>
            <div>
              <h3 className="mb-3 text-sm font-medium text-white/85">
                Supported operations
              </h3>
              <div className="flex flex-wrap gap-2">
                {selected.supported_operations.map((operation) => (
                  <span
                    key={operation}
                    className="rounded-lg border border-white/[0.07] bg-white/[0.025] px-3 py-2 text-sm text-white/60"
                  >
                    {operation}
                  </span>
                ))}
              </div>
            </div>
            <section>
              <h3 className="mb-3 text-sm font-medium text-white/85">
                Input schema
              </h3>
              <JsonBlock value={selected.input_schema} />
            </section>
            <section>
              <h3 className="mb-3 text-sm font-medium text-white/85">
                Output schema
              </h3>
              <JsonBlock value={selected.output_schema} />
            </section>
            <section className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
              <div className="flex items-center gap-2">
                <FlaskConical size={16} className="text-white/55" />
                <h3 className="text-sm font-medium text-white/85">
                  Quick test
                </h3>
              </div>
              <p className="mt-2 text-sm leading-6 text-white/55">
                Runs the selected tool against these inputs. Approval-gated
                capabilities cannot be executed from this quick-test action.
              </p>
              <label
                htmlFor="quick-test-inputs"
                className="mb-2 mt-4 block text-sm text-white/60"
              >
                Input JSON
              </label>
              <textarea
                id="quick-test-inputs"
                value={testInputs}
                onChange={(event) => setTestInputs(event.target.value)}
                rows={5}
                spellCheck={false}
                className="w-full rounded-lg border border-white/[0.07] bg-black/20 p-3 font-mono text-sm leading-6 text-white/75 outline-none focus:border-[#f97316]/40"
              />
              <button
                type="button"
                onClick={() => void runQuickTest()}
                disabled={
                  testing ||
                  selected.state !== 'active' ||
                  selected.execution_policy !== 'auto'
                }
                className="mt-4 inline-flex h-10 items-center gap-2 rounded-lg bg-[#f97316] px-4 text-sm font-medium text-[#0b0706] transition-colors hover:bg-orange-400 disabled:opacity-50"
              >
                {testing ? (
                  <span className="h-3 w-3 animate-spin rounded-full border border-[#1a0d08]/30 border-t-[#1a0d08]" />
                ) : (
                  <FlaskConical size={16} />
                )}
                {testing ? 'Testing…' : 'Run quick test'}
              </button>
              {error && (
                <p role="alert" className="mt-3 text-sm text-rose-200">
                  {error}
                </p>
              )}
              {testResult && (
                <div className="mt-4">
                  <div className="mb-3 flex items-center gap-2 text-sm text-emerald-200/85">
                    <CheckCircle2 size={16} />
                    Passed in {testResult.duration_ms}ms
                  </div>
                  <JsonBlock value={testResult.output} />
                </div>
              )}
            </section>
          </div>
        )}
      </SlideOver>
    </>
  )
}
