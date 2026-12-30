import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'

const components: Components = {
  h1: ({ children }) => (
    <h1 className="mb-3 mt-5 text-lg font-semibold text-white/90 first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mb-2 mt-4 text-base font-semibold text-white/85 first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mb-2 mt-3 text-sm font-semibold text-white/80 first:mt-0">
      {children}
    </h3>
  ),
  p: ({ children }) => (
    <p className="my-2 leading-6 first:mt-0 last:mb-0">{children}</p>
  ),
  ul: ({ children }) => (
    <ul className="my-3 list-disc space-y-2 pl-5 marker:text-white/45">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="my-3 list-decimal space-y-2 pl-5 marker:text-white/45">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="pl-1">{children}</li>,
  blockquote: ({ children }) => (
    <blockquote className="my-4 border-l-2 border-white/20 pl-4 text-white/60">
      {children}
    </blockquote>
  ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer noopener"
      className="text-white/75 underline decoration-white/25 underline-offset-4 transition-colors hover:text-orange-400"
    >
      {children}
    </a>
  ),
  code: ({ className, children }) => {
    const block = Boolean(className) || String(children).includes('\n')
    return (
      <code
        className={
          block
            ? 'font-mono text-xs leading-6 text-white/80'
            : 'rounded bg-white/[0.07] px-1 py-0.5 font-mono text-[0.92em] text-white/85'
        }
      >
        {children}
      </code>
    )
  },
  pre: ({ children }) => (
    <div className="my-4 overflow-x-auto rounded-xl border border-white/[0.08] bg-[#0b0706]">
      <pre className="p-4 text-xs leading-6">{children}</pre>
    </div>
  ),
  table: ({ children }) => (
    <div className="my-3 overflow-x-auto rounded-lg border border-white/[0.08]">
      <table className="w-full border-collapse text-left text-xs">
        {children}
      </table>
    </div>
  ),
  thead: ({ children }) => (
    <thead className="bg-white/[0.05] text-white/75">{children}</thead>
  ),
  th: ({ children }) => (
    <th className="border-b border-white/[0.08] px-3 py-2 font-semibold">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border-t border-white/[0.05] px-3 py-2 text-white/65">
      {children}
    </td>
  ),
  hr: () => <hr className="my-4 border-white/[0.08]" />,
  img: ({ alt }) => (
    <span className="text-white/45">[Image: {alt || 'not displayed'}]</span>
  ),
}

export function MarkdownMessage({ children }: { children: string }) {
  return (
    <div className="markdown-message break-words text-sm leading-6 text-white/80">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {children}
      </ReactMarkdown>
    </div>
  )
}
