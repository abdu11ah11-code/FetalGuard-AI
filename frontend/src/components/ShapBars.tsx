import { fmtValue } from '../lib'
import type { Contribution } from '../types'

/**
 * Diverging horizontal bars for one record's SHAP contributions to the predicted class.
 * Toward the class: teal-dark. Away from it: neutral slate. A zero line sits in the middle.
 */
export function ShapBars({ contributions, cls, top = 10, names }: {
  contributions: Contribution[]; cls: string; top?: number; names?: Record<string, string>
}) {
  const rows = contributions.slice(0, top)
  const max = Math.max(...rows.map((r) => Math.abs(r.impact)), 1e-9)
  const rest = contributions.slice(top).reduce((a, r) => a + r.impact, 0)
  return (
    <div>
      <div className="mb-2 grid grid-cols-[minmax(6.5rem,13rem)_1fr_3.5rem] sm:grid-cols-[minmax(9rem,13rem)_1fr_4rem] gap-3 text-xs text-muted">
        <span>Feature = value</span>
        <span className="flex justify-between gap-2"><span>← lowers {cls}</span><span className="text-right">raises it →</span></span>
        <span className="text-right">SHAP</span>
      </div>
      <ul className="space-y-1.5">
        {rows.map((r) => {
          const w = (Math.abs(r.impact) / max) * 50
          const pos = r.impact >= 0
          return (
            <li key={r.feature} className="grid grid-cols-[minmax(6.5rem,13rem)_1fr_3.5rem] sm:grid-cols-[minmax(9rem,13rem)_1fr_4rem] items-center gap-3 text-sm"
              title={`${names?.[r.feature] ?? r.feature} = ${fmtValue(r.value)}; contribution ${r.impact.toFixed(3)}`}>
              <span className="truncate"><b>{r.feature}</b> <span className="text-muted">= {fmtValue(r.value)}</span></span>
              <div className="relative h-4" aria-hidden>
                <div className="absolute inset-y-0 left-1/2 w-px bg-faint" />
                <div className={`absolute top-0.5 h-3 ${pos ? 'rounded-r bg-teal-700' : 'rounded-l bg-[#8aa09e]'}`}
                  style={pos ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} />
              </div>
              <span className={`text-right font-bold ${pos ? 'text-teal-700' : 'text-muted'}`}>{r.impact > 0 ? '+' : ''}{r.impact.toFixed(2)}</span>
            </li>
          )
        })}
      </ul>
      {contributions.length > top && (
        <p className="mt-2 text-xs text-muted">The other {contributions.length - top} features add {rest >= 0 ? '+' : ''}{rest.toFixed(2)} together.</p>
      )}
    </div>
  )
}
