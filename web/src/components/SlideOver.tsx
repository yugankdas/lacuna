import { AnimatePresence, motion } from 'framer-motion'
import { X } from 'lucide-react'
import type { ReactNode } from 'react'

export function SlideOver({
  open,
  onClose,
  title,
  eyebrow,
  children,
}: {
  open: boolean
  onClose: () => void
  title: string
  eyebrow: string
  children: ReactNode
}) {
  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.button
            type="button"
            aria-label="Close details"
            className="fixed inset-0 z-40 cursor-default bg-black/65"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            role="dialog"
            aria-modal="true"
            aria-label={title}
            className="drawer-surface fixed inset-y-0 right-0 z-50 flex w-full max-w-[620px] flex-col border-l border-white/[0.08]"
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
          >
            <header className="flex items-start justify-between border-b border-white/[0.08] px-6 py-5 sm:px-8">
              <div>
                <p className="mb-2 text-xs text-white/50">
                  {eyebrow}
                </p>
                <h2 className="text-xl font-medium text-white">
                  {title}
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close drawer"
                className="rounded-lg border border-white/10 p-2 text-white/60 transition-colors hover:border-white/20 hover:text-white"
              >
                <X size={17} />
              </button>
            </header>
            <div className="drawer-scroll flex-1 overflow-y-auto px-6 py-6 sm:px-8">
              {children}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  )
}
