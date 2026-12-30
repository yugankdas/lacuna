import type { ReactNode } from 'react'

export function PageHeading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string
  title: string
  description: string
  action?: ReactNode
}) {
  return (
    <div className="mb-8 flex flex-wrap items-end justify-between gap-6">
      <div>
        <p className="mb-2 text-xs text-white/50">
          {eyebrow}
        </p>
        <h1 className="text-[30px] font-medium leading-tight text-white sm:text-4xl">
          {title}
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-6 text-white/60">
          {description}
        </p>
      </div>
      {action}
    </div>
  )
}
