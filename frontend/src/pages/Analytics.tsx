import { useMemo, useState } from 'react'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { api } from '../api'
import { useMeta } from '../App'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, Segmented } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtValue, useApi } from '../lib'
import type { DatasetAnalytics } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const

export default function Analytics() {
  const { data, error, loading, reload } = useApi(api.dataset)
  if (error) return <ErrorNote message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  return <AnalyticsView d={data} />
}

function AnalyticsView({ d }: { d: DatasetAnalytics }) {
  const meta = useMeta()
  const groups = useMemo(() => meta.features.reduce<Record<string, string[]>>((a, f) => { (a[f.group] ||= []).push(f.key); return a }, {}), [meta])
  const [group, setGroup] = useState(Object.keys(groups)[0])
  const [feature, setFeature] = useState('LB')
  const [mode, setMode] = useState<'share' | 'count'>('share')
  const [yVar, setYVar] = useState<'ASTV' | 'ALTV' | 'MSTV'>('ASTV')
  const f = d.features[feature]

  const hist = f.histogram.map((b) => {
    const mid = (b.x0 + b.x1) / 2
    const w = b.x1 - b.x0
    const row: Record<string, number | string> = { x: f.discrete ? fmtValue(b.x0) : w >= 1 ? mid.toFixed(0) : w >= 0.1 ? mid.toFixed(1) : mid.toFixed(4) }
    for (const c of CLASSES) row[c] = mode === 'share' ? (b[c] / d.class_counts[c]) * 100 : b[c]
    return row
  })
  const corr = Object.entries(d.features).map(([k, v]) => ({ k, r: v.corr_with_label })).sort((a, b) => b.r - a.r)

  return (
    <>
      <PageHeader title="CTG analytics" intro={`How the ${Object.values(d.class_counts).reduce((a, b) => a + b, 0).toLocaleString()} de-duplicated CTG records differ by class: heart rate, accelerations, decelerations, contractions and variability.`} />

      <Panel title="Class profiles" subtitle="Median of each class on every measurement. Each track spans the dataset's 5th to 95th percentile, so rows are comparable.">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <Segmented label="Measurement group" value={group} onChange={setGroup} options={Object.keys(groups).map((g) => ({ value: g, label: g }))} />
          <Legend items={CLASSES.map((c) => ({ label: `${c} median`, color: CLASS_FILL[c] }))} />
        </div>
        <ul className="space-y-1">
          {groups[group].map((k) => {
            const fm = meta.features.find((x) => x.key === k)!
            const lo = fm.p05, hi = fm.p95 === fm.p05 ? fm.p05 + 1 : fm.p95
            const pos = (v: number) => Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100))
            const pc = d.features[k].per_class
            return (
              <li key={k}>
                <button onClick={() => setFeature(k)} aria-pressed={feature === k}
                  className={`grid w-full grid-cols-[minmax(10rem,15rem)_1fr_13rem] items-center gap-4 rounded-lg px-2 py-2.5 text-left text-sm ${feature === k ? 'bg-teal-50' : 'hover:bg-hair'}`}>
                  <span><b>{k}</b> <span className="text-muted">{fm.name}</span></span>
                  <span className="relative h-5" aria-hidden>
                    <span className="absolute inset-x-0 top-1/2 h-px bg-rule" />
                    {CLASSES.map((c, i) => (
                      <span key={c} className="absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white"
                        style={{ left: `${pos(pc[c].median)}%`, top: `calc(50% + ${(i - 1) * 5}px)`, background: CLASS_FILL[c] }} />
                    ))}
                  </span>
                  <span className="grid grid-cols-3 text-right text-xs text-muted">
                    {CLASSES.map((c) => <span key={c} title={`${c} median`}>{fmtValue(pc[c].median)}</span>)}
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
        <p className="mt-2 text-xs text-muted">Select a row to see its full distribution below. Columns on the right: Normal, Suspect, Pathological medians.</p>
      </Panel>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.4fr_1fr]">
        <Panel title={`${f.name} (${feature})`} subtitle={`Distribution by class, ${f.unit}. ${mode === 'share' ? 'Each class sums to 100% so small classes stay visible.' : 'Raw record counts.'}`}
          action={<Segmented label="Scale" value={mode} onChange={setMode} options={[{ value: 'share', label: 'Share of class' }, { value: 'count', label: 'Count' }]} />}>
          <Legend items={CLASSES.map((c) => ({ label: c, color: CLASS_FILL[c] }))} />
          <div className="mt-2 h-72">
            <ResponsiveContainer>
              <AreaChart data={hist} margin={{ left: 0, right: 8, top: 8 }}>
                <CartesianGrid vertical={false} stroke="#e8f0ef" />
                <XAxis dataKey="x" {...AXIS} interval="preserveStartEnd" minTickGap={18} />
                <YAxis tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => mode === 'share' ? `${v.toFixed(0)}%` : String(v)} />
                <Tooltip content={<ChartTooltip title={(l) => `${feature} ≈ ${l} ${f.unit}`} fmt={(v) => mode === 'share' ? `${v.toFixed(1)}%` : String(v)} />} />
                {CLASSES.map((c) => (
                  <Area key={c} type="stepAfter" dataKey={c} stroke={CLASS_FILL[c]} strokeWidth={2} fill={CLASS_FILL[c]} fillOpacity={0.12} isAnimationActive={false} />
                ))}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Panel>
        <Panel title="Summary by class" subtitle={`${feature}, ${f.unit}. Correlation with class label r = ${f.corr_with_label.toFixed(2)}.`}>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Class</th><th className="py-2 text-right font-normal">Median</th><th className="py-2 text-right font-normal">Middle half</th><th className="py-2 text-right font-normal">Mean ± SD</th></tr>
            </thead>
            <tbody>
              {CLASSES.map((c) => {
                const s = f.per_class[c]
                return (
                  <tr key={c} className="border-b border-hair">
                    <td className="py-2.5"><span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: CLASS_FILL[c] }} aria-hidden />{c}</span></td>
                    <td className="py-2.5 text-right font-bold">{fmtValue(s.median)}</td>
                    <td className="py-2.5 text-right">{fmtValue(s.q1)} to {fmtValue(s.q3)}</td>
                    <td className="py-2.5 text-right">{fmtValue(s.mean)} ± {fmtValue(s.std)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Panel title={`Baseline heart rate against ${yVar}`} subtitle="A random sample of 700 records. Pathological records cluster at high abnormal variability."
          action={<Segmented label="Vertical axis" value={yVar} onChange={setYVar} options={[{ value: 'ASTV', label: 'ASTV' }, { value: 'ALTV', label: 'ALTV' }, { value: 'MSTV', label: 'MSTV' }]} />}>
          <Legend items={CLASSES.map((c) => ({ label: c, color: CLASS_FILL[c] }))} />
          <div className="mt-2 h-80">
            <ResponsiveContainer>
              <ScatterChart margin={{ left: 0, right: 8, top: 8, bottom: 8 }}>
                <CartesianGrid stroke="#e8f0ef" />
                <XAxis type="number" dataKey="LB" name="LB" unit=" bpm" domain={['dataMin - 2', 'dataMax + 2']} {...AXIS} />
                <YAxis type="number" dataKey={yVar} name={yVar} tickLine={false} axisLine={false} width={36} />
                <ZAxis range={[36, 36]} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0].payload as { LB: number; label: string } & Record<string, number>
                  return <div className="rounded-lg border border-rule bg-paper px-3 py-2 text-sm"><b>{p.label}</b><br />LB {p.LB} bpm, {yVar} {p[yVar]}</div>
                }} />
                {CLASSES.map((c) => (
                  <Scatter key={c} name={c} data={d.scatter.filter((s) => s.label === c)} fill={CLASS_FILL[c]} fillOpacity={0.7} stroke="#fff" strokeWidth={1} isAnimationActive={false} />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Panel>
        <Panel title="Which measurements move with the class label" subtitle="Pearson correlation of each feature with the label (1 Normal, 2 Suspect, 3 Pathological). Positive means higher values in worse classes.">
          <div className="h-[22rem]">
            <ResponsiveContainer>
              <BarChart data={corr} layout="vertical" margin={{ left: 4, right: 16 }}>
                <CartesianGrid horizontal={false} stroke="#e8f0ef" />
                <XAxis type="number" domain={[-0.6, 0.6]} {...AXIS} tickFormatter={(v: number) => v.toFixed(1)} />
                <YAxis type="category" dataKey="k" width={64} tickLine={false} axisLine={false} interval={0} tick={{ fontSize: 12 }} />
                <Tooltip content={<ChartTooltip fmt={(v) => `r = ${v.toFixed(2)}`} />} cursor={{ fill: '#e6f4f2' }} />
                <Bar dataKey="r" name="Correlation" radius={4} isAnimationActive={false}>
                  {corr.map((c) => <Cell key={c.k} fill={c.r >= 0 ? '#b3261e' : '#0f766e'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>
    </>
  )
}
