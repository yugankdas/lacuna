import { Copy, Check } from 'lucide-react'
import { useState } from 'react'

export function JsonBlock({
  value,
  language = 'json',
}: {
  value: unknown
  language?: string
}) {
  const [copied, setCopied] = useState(false)
  const formatted =
    typeof value === 'string' ? value : JSON.stringify(value, null, 2)

  async function copyValue() {
    await navigator.clipboard.writeText(formatted)
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1400)
  }

  return (
    <div className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b0706]">
      <div className="flex items-center justify-between border-b border-white/[0.06] px-3.5 py-2">
      <span className="font-mono text-xs text-white/45">
          {language}
        </span>
        <button
          type="button"
          onClick={copyValue}
          className="inline-flex items-center gap-2 text-xs text-white/55 transition-colors hover:text-white"
          aria-label={`Copy ${language}`}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="max-h-[360px] overflow-auto p-4 font-mono text-xs leading-6 text-white/75">
        <code>{formatted}</code>
      </pre>
    </div>
  )
}
