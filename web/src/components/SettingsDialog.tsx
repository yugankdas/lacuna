import { AnimatePresence, motion } from 'framer-motion'
import {
  AlertCircle,
  CheckCircle2,
  KeyRound,
  LoaderCircle,
  X,
} from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { apiClient } from '../api/client'

export function SettingsDialog({
  open,
  onClose,
}: {
  open: boolean
  onClose: () => void
}) {
  const [apiKey, setApiKey] = useState('')
  const [configured, setConfigured] = useState<boolean | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  useEffect(() => {
    if (!open) return
    let active = true
    apiClient
      .getGroqApiKeyStatus()
      .then((status) => {
        if (active) setConfigured(status.configured)
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(
            cause instanceof Error
              ? cause.message
              : 'Could not load API key status.',
          )
        }
      })
    return () => {
      active = false
    }
  }, [open])

  async function saveApiKey(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const value = apiKey.trim()
    if (!value) {
      setError('Enter a Groq API key.')
      return
    }
    setSaving(true)
    setError('')
    setMessage('')
    try {
      const status = await apiClient.setGroqApiKey(value)
      setConfigured(status.configured)
      setApiKey('')
      setMessage('Saved securely. The key is active for new runs.')
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Could not save the API key.',
      )
    } finally {
      setSaving(false)
    }
  }

  function closeDialog() {
    setError('')
    setMessage('')
    onClose()
  }

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex justify-end bg-black/60"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeDialog()
          }}
        >
          <motion.section
            role="dialog"
            aria-modal="true"
            aria-labelledby="settings-title"
            className="drawer-surface flex h-full w-full max-w-[440px] flex-col border-l border-white/[0.08] p-6 sm:p-8"
            initial={{ x: 28, opacity: 0.7 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: 28, opacity: 0.7 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            <header className="flex items-start justify-between border-b border-white/[0.07] pb-5">
              <div>
                <div className="mb-2 flex items-center gap-2 text-white/60">
                  <KeyRound size={16} />
                  <span className="text-sm">
                    Runtime settings
                  </span>
                </div>
                <h2
                  id="settings-title"
                  className="text-xl font-medium text-white/90"
                >
                  API connection
                </h2>
                <p className="mt-2 text-sm leading-6 text-white/60">
                  Configure the Groq key used by the local Lacuna runtime.
                </p>
              </div>
              <button
                type="button"
                onClick={closeDialog}
                className="grid h-9 w-9 place-items-center rounded-lg border border-white/[0.08] text-white/55 transition-colors hover:text-white"
                aria-label="Close settings"
              >
                <X size={15} />
              </button>
            </header>

            <div className="mt-6 space-y-5">
              <div className="flex items-center gap-3 text-sm">
                {configured === null && !error ? (
                  <>
                    <LoaderCircle size={16} className="animate-spin text-white/55" />
                    <span className="text-white/55">Checking configuration…</span>
                  </>
                ) : (
                  <>
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        configured ? 'bg-emerald-300' : 'bg-amber-300'
                      }`}
                    />
                    <span className="text-white/65">
                      {configured
                        ? 'API key configured'
                        : error
                          ? 'Could not check API key status'
                          : 'API key not configured'}
                    </span>
                  </>
                )}
              </div>

              <form onSubmit={saveApiKey} className="space-y-4">
                <label
                  htmlFor="groq-api-key"
                  className="block text-sm font-medium text-white/65"
                >
                  Groq API key
                </label>
                <input
                  id="groq-api-key"
                  type="password"
                  autoComplete="new-password"
                  spellCheck={false}
                  value={apiKey}
                  onChange={(event) => setApiKey(event.target.value)}
                  placeholder={configured ? 'Enter a replacement key' : 'gsk_…'}
                  className="w-full rounded-lg border border-white/[0.1] bg-black/25 px-4 py-3 text-sm text-white/85 placeholder:text-white/40 focus:border-[#f97316]/50 focus:outline-none"
                />
                <p className="text-sm leading-6 text-white/55">
                  Saved to the project’s <code className="text-white/70">.env</code>{' '}
                  file with owner-only permissions. The key is never returned to
                  the browser or displayed again.
                </p>

                {error && (
                  <div
                    role="alert"
                    className="flex items-start gap-3 rounded-lg border border-rose-400/20 bg-rose-500/[0.06] p-4 text-sm leading-6 text-rose-100/85"
                  >
                    <AlertCircle size={16} className="mt-1 shrink-0" />
                    <span>{error}</span>
                  </div>
                )}
                {message && (
                  <div
                    role="status"
                    className="flex items-start gap-3 rounded-lg border border-emerald-400/15 bg-emerald-400/[0.04] p-4 text-sm leading-6 text-emerald-100/80"
                  >
                    <CheckCircle2 size={16} className="mt-1 shrink-0" />
                    <span>{message}</span>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={saving || !apiKey.trim()}
                  className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#f97316] px-4 text-sm font-medium text-[#0b0706] transition-colors hover:bg-orange-400 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {saving && <LoaderCircle size={16} className="animate-spin" />}
                  {saving ? 'Saving key…' : 'Save API key'}
                </button>
              </form>
            </div>
          </motion.section>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
