import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api } from '../api'
import { useMeta } from '../App'
import { ShapBars } from '../components/ShapBars'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, Segmented, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtValue, pct, useApi } from '../lib'
import type { ClassName } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const

/** Sequential teal ramp for "feature value" in the beeswarm: low = light, high = dark. */
function ramp(t: number) {
  const a = [204, 234, 230], b = [10, 77, 72]
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * t))
  return `rgb(${c.join(',')})`
}

export default function Explain() {
  const meta = useMeta()
  const names = Object.fromEntries(meta.features.map((f) => [f.key, f.name]))
  const g = useApi(api.globalShap)
  const [params, setParams] = useSearchParams()
  const recent = useApi(() => api.assessments({ limit: 50 }))
  const selected = params.get('id') ?? (recent.data?.items[0]?.id ? String(recent.data.items[0].id) : null)
  const one = useApi(() => (selected ? api.assessment(selected) : Promise.resolve(null)), [selected])
  const [cls, setCls] = useState<ClassName | null>(null)

  const top = useMemo(() => g.data?.features.slice(0, 12) ?? [], [g.data])
  const swarm = useMemo(() => {
    if (!g.data) return []
    const feats = [...new Set(g.data.pathological_points.map((p) => p.feature))]
    let seed = 7
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
    return g.data.pathological_points.map((p) => ({ ...p, y: feats.length - feats.indexOf(p.feature) + (rnd() - 0.5) * 0.55 }))
  }, [g.data])
  const swarmFeats = useMemo(() => [...new Set(g.data?.pathological_points.map((p) => p.feature) ?? [])], [g.data])

  if (g.error) return <ErrorNote message={g.error} onRetry={g.reload} />
  if (!g.data) return <Loading />

  const a = one.data
  const showCls: ClassName = cls ?? a?.predicted_class ?? 'Pathological'
  const contribs = a?.explanation
    ? [...a.explanation.contributions].map((c) => ({ ...c, impact: c.shap[showCls] })).sort((x, y) => Math.abs(y.impact) - Math.abs(x.impact))
    : []
  const sum = contribs.reduce((s, c) => s + c.impact, 0)
  const base = a?.explanation?.base_value[showCls] ?? 0

  return (
    <>
      <PageHeader title="Explainable AI"
        intro={<>SHAP (SHapley Additive exPlanations) splits each prediction into a contribution per measurement. For {g.data.model} the contributions are in {g.data.space}: they add to the model's raw score for a class before it becomes a probability. They describe what the model learned to associate with each class, not what causes fetal distress.</>} />

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel title="Which measurements the model relies on" subtitle={`Mean absolute SHAP value over ${g.data.n} held-out records, split by the class it affects. Top 12 of 21.`}>
          <Legend items={CLASSES.map((c) => ({ label: c, color: CLASS_FILL[c] }))} />
          <div className="mt-2 h-[22rem]">
            <ResponsiveContainer>
              <BarChart data={top} layout="vertical" margin={{ left: 4, right: 16 }}>
                <CartesianGrid horizontal={false} stroke="#e8f0ef" />
                <XAxis type="number" {...AXIS} tickFormatter={(v: number) => v.toFixed(1)} />
                <YAxis type="category" dataKey="feature" width={64} tickLine={false} axisLine={false} interval={0} tick={{ fontSize: 12 }} />
                <Tooltip content={<ChartTooltip title={(l) => `${l}: ${names[String(l)] ?? ''}`} fmt={(v) => v.toFixed(3)} />} cursor={{ fill: '#e6f4f2' }} />
                {CLASSES.map((c, i) => (
                  <Bar key={c} dataKey={c} stackId="s" fill={CLASS_FILL[c]} stroke="#fff" strokeWidth={1} radius={i === 2 ? [0, 4, 4, 0] : 0} isAnimationActive={false} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="How values push toward Pathological" subtitle="Each dot is one held-out record. Right of zero: pushes toward Pathological. Shade: the record's value for that feature, light (low) to dark (high).">
          <div className="flex items-center gap-2 text-xs text-muted">
            <span>Low value</span>
            <span className="h-2.5 w-28 rounded" style={{ background: `linear-gradient(90deg, ${ramp(0)}, ${ramp(1)})` }} aria-hidden />
            <span>High value</span>
          </div>
          <div className="mt-2 h-[22rem]">
            <ResponsiveContainer>
              <ScatterChart margin={{ left: 4, right: 16, top: 8 }}>
                <CartesianGrid horizontal={false} stroke="#e8f0ef" />
                <XAxis type="number" dataKey="shap" {...AXIS} tickFormatter={(v: number) => v.toFixed(1)} />
                <YAxis type="number" dataKey="y" domain={[0.4, swarmFeats.length + 0.6]} ticks={swarmFeats.map((_, i) => swarmFeats.length - i)}
                  tickFormatter={(v: number) => swarmFeats[swarmFeats.length - Math.round(v)] ?? ''} width={64} tickLine={false} axisLine={false} interval={0} />
                <ZAxis range={[22, 22]} />
                <ReferenceLine x={0} stroke="#7d9391" />
                <Tooltip content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0].payload as { feature: string; shap: number; norm_value: number }
                  return <div className="rounded-lg border border-rule bg-paper px-3 py-2 text-sm"><b>{p.feature}</b><br />SHAP {p.shap.toFixed(2)}, value in the top {pct(1 - p.norm_value)} of the range</div>
                }} />
                <Scatter data={swarm} isAnimationActive={false}>
                  {swarm.map((p, i) => <Cell key={i} fill={ramp(p.norm_value)} stroke="#fff" strokeWidth={0.5} />)}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs text-muted">High abnormal short-term and long-term variability (ASTV, ALTV) and prolonged decelerations (DP) push toward Pathological, as do unusually low histogram mean and median. Accelerations (AC) barely move this class; they matter mostly for Normal.</p>
        </Panel>
      </div>

      <Panel className="mt-5" title="Explain one assessment"
        subtitle="Contributions for every measurement, for any of the three classes."
        action={recent.data && recent.data.items.length > 0 && (
          <label className="flex items-center gap-2 text-sm">
            <span className="text-muted">Assessment</span>
            <select value={selected ?? ''} onChange={(e) => { setCls(null); setParams({ id: e.target.value }) }}
              className="rounded-lg border border-rule bg-paper px-3 py-1.5">
              {selected && !recent.data.items.some((i) => String(i.id) === selected) && <option value={selected}>#{selected}</option>}
              {recent.data.items.map((i) => <option key={i.id} value={String(i.id)}>{i.record_id} ({i.predicted_class})</option>)}
            </select>
          </label>
        )}>
        {!selected ? (
          <p className="text-sm text-muted">Run an assessment first, then come back to see its explanation. <Link to="/assess" className="font-bold text-teal-700 underline">New assessment</Link></p>
        ) : one.error ? <ErrorNote message={one.error} /> : !a ? <Loading /> : (
          <div className="grid gap-6 lg:grid-cols-[18rem_1fr]">
            <div className="space-y-4">
              <div>
                <div className="text-sm text-muted">Record <Link to={`/results/${a.id}`} className="font-bold text-teal-700 hover:underline">{a.record_id}</Link> was predicted</div>
                <div className="mt-1"><StatusBadge cls={a.predicted_class} /></div>
                {a.reference_label && <div className="mt-2 text-sm text-muted">Expert label: <b className="text-ink">{a.reference_label}</b></div>}
              </div>
              <div>
                <div className="mb-1 text-sm text-muted">Explain the score for</div>
                <Segmented label="Class to explain" value={showCls} onChange={setCls} options={CLASSES.map((c) => ({ value: c, label: c }))} />
              </div>
              <dl className="rounded-lg bg-teal-50 p-4 text-sm">
                <div className="flex justify-between"><dt className="text-muted">Average score (base)</dt><dd>{base.toFixed(2)}</dd></div>
                <div className="flex justify-between"><dt className="text-muted">+ sum of contributions</dt><dd>{sum >= 0 ? '+' : ''}{sum.toFixed(2)}</dd></div>
                <div className="mt-1 flex justify-between border-t border-teal-200 pt-1 font-bold"><dt>= this record's score</dt><dd>{(base + sum).toFixed(2)}</dd></div>
                <div className="mt-2 text-xs text-muted">Probability of {showCls}: <b className="text-ink">{pct(a.probabilities[showCls], 1)}</b></div>
              </dl>
            </div>
            <div>
              <ShapBars contributions={contribs} cls={showCls} top={21} names={names} />
              <p className="mt-3 text-xs text-muted">Values: {contribs.slice(0, 3).map((c) => `${c.feature} ${fmtValue(c.value)}`).join(', ')}. Hover a row for the full feature name.</p>
            </div>
          </div>
        )}
      </Panel>
    </>
  )
}
