import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  Boxes,
  CircleHelp,
  Clock3,
  Flame,
  KeyRound,
  ShieldCheck,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  Navigate,
  NavLink,
  Route,
  Routes,
  useLocation,
} from 'react-router-dom'
import ApprovalsPage from './pages/ApprovalsPage'
import CapabilitiesPage from './pages/CapabilitiesPage'
import HistoryPage from './pages/HistoryPage'
import RunPage from './pages/RunPage'
import { apiClient } from './api/client'
import type { HistoryTask } from './api/types'
import { SettingsDialog } from './components/SettingsDialog'

const navigation = [
  { to: '/', label: 'Run workspace', icon: Activity },
  { to: '/approvals', label: 'Approvals', icon: ShieldCheck },
  { to: '/capabilities', label: 'Capabilities', icon: Boxes },
  { to: '/history', label: 'History', icon: Clock3 },
]

const routeMeta: Record<string, { title: string; detail: string }> = {
  '/': { title: 'Workspace', detail: 'New run' },
  '/approvals': { title: 'Review queue', detail: 'Human review' },
  '/capabilities': { title: 'Tool registry', detail: 'Available actions' },
  '/history': { title: 'Run history', detail: 'Past work' },
}

function Sidebar({
  approvalsCount,
  connected,
  recentTasks,
}: {
  approvalsCount: number
  connected: boolean
  recentTasks: HistoryTask[]
}) {
  const location = useLocation()
  const active = routeMeta[location.pathname] ?? routeMeta['/']

  return (
    <aside className="app-sidebar relative z-20 hidden h-full w-[252px] shrink-0 flex-col border-r px-4 py-5 lg:flex">
      <div className="flex items-center gap-3 px-2">
        <div className="grid h-9 w-9 place-items-center rounded-xl border border-white/[0.08] bg-white/[0.04] text-white/70">
          <Flame size={18} strokeWidth={1.8} />
        </div>
        <div>
          <div className="text-base font-medium text-white">
            lacuna
          </div>
          <div className="text-xs text-white/45">
            Local agent workspace
          </div>
        </div>
      </div>

      <div className="mt-9 px-2">
        <p className="mb-2 text-xs text-white/45">
          Workspace
        </p>
        <div className="flex items-center gap-3 rounded-xl border border-white/[0.08] bg-white/[0.035] px-3 py-2.5">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-white/[0.06] text-xs font-medium text-white/65">
            LD
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium text-white/80">
              lacuna_modular
            </div>
            <div className="text-xs text-white/45">Local workspace</div>
          </div>
        </div>
      </div>

      <nav className="mt-8 space-y-1" aria-label="Primary navigation">
        <p className="mb-2 px-2 text-xs text-white/45">
          Navigation
        </p>
        {navigation.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              `relative flex h-9 items-center gap-3 rounded-lg px-3 text-sm transition-colors ${
                isActive
                  ? 'text-white'
                  : 'text-white/55 hover:bg-white/[0.04] hover:text-white/85'
              }`
            }
          >
            {({ isActive }) => (
              <>
                {isActive && (
                  <motion.span
                    layoutId="active-nav"
                    className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-[#f97316]"
                    transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                  />
                )}
                <Icon
                  size={16}
                  className={`relative ${isActive ? 'text-white' : 'text-white/40'}`}
                />
                <span className="relative flex-1">{label}</span>
                {to === '/approvals' && approvalsCount > 0 && (
                  <span className="relative text-xs tabular-nums text-white/45">
                    {approvalsCount}
                  </span>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      <section className="mt-8 min-h-0 flex-1">
        <div className="mb-3 flex items-center justify-between px-2">
          <p className="text-xs text-white/45">
            Recent tasks
          </p>
          <NavLink
            to="/history"
            className="text-xs text-white/45 transition-colors hover:text-white"
          >
            View all
          </NavLink>
        </div>
        <div className="space-y-1">
          {recentTasks.length === 0 ? (
            <p className="px-2 py-2 text-xs text-white/40">
              No tasks yet
            </p>
          ) : (
            recentTasks.slice(0, 5).map((task) => (
              <NavLink
                key={task.task_id}
                to="/history"
                title={task.objective}
                className="flex items-center gap-2.5 rounded-lg px-2 py-2 text-xs text-white/55 transition-colors hover:bg-white/[0.035] hover:text-white/85"
              >
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    task.status === 'completed'
                      ? 'bg-emerald-300/75'
                      : task.status === 'failed'
                        ? 'bg-rose-300/75'
                        : 'bg-white/35'
                  }`}
                />
                <span className="truncate">{task.objective}</span>
              </NavLink>
            ))
          )}
        </div>
      </section>

      <div className="mt-auto">
          <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
            <div className="mb-2 flex items-center gap-2 text-sm font-medium text-white/75">
              <span
                className={`inline-flex h-2 w-2 rounded-full ${
                  connected ? 'bg-emerald-300' : 'bg-rose-300'
                }`}
                aria-hidden="true"
              />
              <span>
                {connected ? 'Runtime connected' : 'Runtime offline'}
              </span>
          </div>
            <p className="text-xs leading-5 text-white/55">
            {connected
              ? 'Local API and capability registry are responding.'
              : 'Start the local API to load workspace data.'}
            </p>
        </div>
      </div>
      <span className="sr-only" aria-live="polite">
        {active.title} · {active.detail}
      </span>
    </aside>
  )
}

function MobileNav() {
  return (
    <nav
      className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-4 border-t border-white/[0.08] bg-[#0b0706] px-2 pb-[max(8px,env(safe-area-inset-bottom))] pt-2 lg:hidden"
      aria-label="Mobile navigation"
    >
      {navigation.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          className={({ isActive }) =>
            `flex flex-col items-center gap-1 rounded-lg py-2 text-xs ${
              isActive ? 'text-white' : 'text-white/40'
            }`
          }
        >
          <Icon size={17} />
          {label.replace(' workspace', '')}
        </NavLink>
      ))}
    </nav>
  )
}

function AppFrame() {
  const location = useLocation()
  const [helpOpen, setHelpOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [approvalsCount, setApprovalsCount] = useState(0)
  const [runtimeError, setRuntimeError] = useState('')
  const [runtimeConnected, setRuntimeConnected] = useState(false)
  const [startupWarnings, setStartupWarnings] = useState<string[]>([])
  const [recentTasks, setRecentTasks] = useState<HistoryTask[]>([])

  useEffect(() => {
    apiClient
      .getState()
      .then((state) => {
        setApprovalsCount(state.counts.approvals)
        setStartupWarnings(state.startup_warnings)
        setRecentTasks(state.recent_tasks)
        setRuntimeError('')
        setRuntimeConnected(true)
      })
      .catch((cause: unknown) => {
        setRuntimeConnected(false)
        setRuntimeError(
          cause instanceof Error ? cause.message : 'Lacuna API is unavailable.',
        )
      })
  }, [])

  return (
    <div className="app-shell relative flex h-[100dvh] min-h-[600px] overflow-hidden bg-[#0b0706] text-white">
      <div className="ambient-layer" aria-hidden="true">
        <div className="ember ember-one" />
        <div className="ember ember-two" />
      </div>
      <Sidebar
        approvalsCount={approvalsCount}
        connected={runtimeConnected}
        recentTasks={recentTasks}
      />
      <main className="relative z-10 flex min-w-0 flex-1 flex-col">
        <header className="app-header flex h-16 shrink-0 items-center justify-between border-b border-white/[0.06] px-5 sm:px-8">
          <div className="flex items-center gap-2 text-sm text-white/45">
            <span className="font-medium text-white/85 lg:hidden">
              lacuna
            </span>
            <span className="hidden lg:inline">Studio</span>
            <span className="text-white/20">/</span>
            <span className="text-white/70">
              {routeMeta[location.pathname]?.title ?? 'Workspace'}
            </span>
          </div>
          <div className="flex items-center gap-3">
            <span className="hidden text-xs text-white/55 sm:inline-flex">
              {runtimeConnected ? 'Connected' : 'Offline'}
            </span>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="grid h-9 w-9 place-items-center rounded-lg border border-white/[0.08] text-white/55 transition-colors hover:border-white/20 hover:text-white"
              aria-label="Configure API key"
              title="Configure API key"
            >
              <KeyRound size={14} />
            </button>
            <button
              type="button"
              onClick={() => setHelpOpen((value) => !value)}
              className="grid h-9 w-9 place-items-center rounded-lg border border-white/[0.08] text-white/55 transition-colors hover:border-white/20 hover:text-white"
              aria-label="Toggle runtime information"
            >
              <CircleHelp size={15} />
            </button>
          </div>
        </header>
        {helpOpen && (
          <div className="absolute right-5 top-14 z-30 max-w-[280px] rounded-xl border border-white/[0.08] bg-[#16110f] p-4 text-sm leading-5 text-white/70">
            API records come from the local Lacuna database. Capability
            activation always requires a separate explicit action.
          </div>
        )}
        {(runtimeError || startupWarnings.length > 0) && (
          <div
            role="alert"
            className="mx-5 mt-3 rounded-lg border border-amber-300/20 bg-amber-500/[0.06] px-4 py-3 text-sm leading-5 text-amber-100/85 sm:mx-8"
          >
            {runtimeError || startupWarnings.join(' ')}
          </div>
        )}
        <div className="app-scroll min-h-0 flex-1 overflow-y-auto px-5 pb-24 pt-7 sm:px-8 sm:pt-9 lg:px-10 lg:pb-10">
          <div className="mx-auto w-full max-w-[1440px]">
            <AnimatePresence mode="wait">
              <motion.div
                key={location.pathname}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
              >
                <Routes location={location}>
                  <Route path="/" element={<RunPage />} />
                  <Route path="/approvals" element={<ApprovalsPage />} />
                  <Route path="/capabilities" element={<CapabilitiesPage />} />
                  <Route path="/history" element={<HistoryPage />} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </motion.div>
            </AnimatePresence>
          </div>
        </div>
      </main>
      <SettingsDialog
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
      />
      <MobileNav />
    </div>
  )
}

export default function App() {
  return <AppFrame />
}
