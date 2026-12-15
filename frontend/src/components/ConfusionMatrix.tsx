import { CLASSES } from '../lib'

/** Confusion matrix as a sequential-teal heatmap, row-normalised so recall reads along the diagonal. */
export function ConfusionMatrix({ matrix, compact = false, caption }: { matrix: number[][]; compact?: boolean; caption?: string }) {
  const cell = compact ? 'h-11 text-sm' : 'h-16 text-base'
  return (
    <figure>
      <div className="grid grid-cols-[auto_repeat(3,minmax(0,1fr))] gap-[2px] text-center">
        <div />
        {CLASSES.map((c) => (
          <div key={c} className="truncate pb-1 text-xs text-muted" title={`Predicted ${c}`}>{compact ? c.slice(0, 4) + '.' : c}</div>
        ))}
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1
          return [
            <div key={`l${i}`} className="flex items-center justify-end pr-2 text-xs text-muted" title={`Expert label ${CLASSES[i]}`}>
              {compact ? CLASSES[i].slice(0, 4) + '.' : CLASSES[i]}
            </div>,
            ...row.map((v, j) => {
              const share = v / total
              // sequential teal: light (near zero) -> dark (all of the row)
              const light = 96 - share * 66
              const dark = light < 60
              return (
                <div key={`${i}${j}`} className={`flex flex-col items-center justify-center rounded ${cell} ${i === j ? 'ring-2 ring-inset ring-teal-800/20' : ''}`}
                  style={{ background: `hsl(174 60% ${light}%)`, color: dark ? '#fff' : '#0e2a2a' }}
                  title={`Expert ${CLASSES[i]} → predicted ${CLASSES[j]}: ${v} of ${total} (${(share * 100).toFixed(1)}%)`}>
                  <span className="font-bold">{v}</span>
                  {!compact && <span className="text-xs opacity-80">{(share * 100).toFixed(0)}%</span>}
                </div>
              )
            }),
          ]
        })}
      </div>
      <figcaption className="mt-2 text-xs text-muted">{caption ?? 'Rows: expert label. Columns: model prediction. Shade: share of the row.'}</figcaption>
    </figure>
  )
}
