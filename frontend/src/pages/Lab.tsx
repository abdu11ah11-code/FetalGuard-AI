import { useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, ErrorBar, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, Segmented, StatusBadge } from '../components/ui'
import { CLASSES, MODEL_COLOR, MODELS, pct, useApi } from '../lib'
import type { ModelReport } from '../types'

const AXIS = { tickLine: false, axisLine: { stroke: '#c2d3d1' } } as const
// Ordinal teal steps for the three balancing strategies (none -> weights -> SMOTE)
const STRAT_COLOR: Record<string, string> = { none: '#99d4cd', class_weight: '#2fa69a', smote: '#0a4d48' }
const STRAT_LABEL: Record<string, string> = { none: 'No balancing', class_weight: 'Class weighting', smote: 'SMOTE' }

export default function Lab() {
  const { data, error, loading, reload } = useApi(api.models)
  if (error) return <ErrorNote message={error} onRetry={reload} />
  if (loading || !data) return <Loading />
  return <LabView m={data} />
}

function LabView({ m }: { m: ModelReport }) {
  const [metric, setMetric] = useState<'macro_f1' | 'pathological_recall'>('macro_f1')
  const best = m.best_model
  const rows = [...MODELS.map((n) => ({ name: n, ...m.holdout[n] })), { name: 'Majority baseline', ...m.baseline }]
  const cols: Array<[keyof ModelReport['baseline'], string]> = [
    ['accuracy', 'Accuracy'], ['macro_f1', 'Macro-F1'], ['macro_precision', 'Macro precision'], ['macro_recall', 'Macro recall'],
    ['pathological_recall', 'Path. recall'], ['pathological_precision', 'Path. precision'], ['roc_auc_ovr', 'ROC-AUC'],
  ]
  const colBest = (k: keyof ModelReport['baseline']) => Math.max(...MODELS.map((n) => m.holdout[n][k] as number))

  const balData = MODELS.map((n) => {
    const r: Record<string, number | string | number[]> = { model: n }
    for (const s of ['none', 'class_weight', 'smote']) {
      const e = m.experiments.find((x) => x.model === n && x.strategy === s)!
      r[s] = e.cv[metric].mean
      r[`${s}_err`] = e.cv[metric].std
    }
    return r
  })

  const cal = m.calibration
  const calData = cal.uncalibrated.bins.map((b) => ({ conf: b.confidence, acc: b.accuracy, n: b.count }))
  const isoData = cal.isotonic.bins.map((b) => ({ conf: b.confidence, acc: b.accuracy, n: b.count }))

  return (
    <>
      <PageHeader title="ML laboratory"
        intro={<>Four classifiers trained on {m.split.train.toLocaleString()} records and compared on {m.split.holdout} held-out records (stratified 80/20 split). {best} was selected using 5-fold cross-validation on the training set only, before the holdout was touched.</>} />

      <Panel title="Held-out test performance" subtitle="Best value in each column is bold. Pathological recall is the share of Pathological records the model caught.">
        <div className="-mx-5 overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead className="text-left text-xs text-muted">
              <tr className="border-b border-rule">
                <th className="px-5 py-2 font-normal">Model</th>
                {cols.map(([, l]) => <th key={l} className="py-2 pr-4 text-right font-normal">{l}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className={`border-b border-hair ${r.name === 'Majority baseline' ? 'text-muted' : ''}`}>
                  <td className="px-5 py-2.5">
                    <span className="inline-flex items-center gap-2">
                      {MODEL_COLOR[r.name] && <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: MODEL_COLOR[r.name] }} aria-hidden />}
                      <b className={r.name === 'Majority baseline' ? 'font-normal' : ''}>{r.name}</b>
                      {r.name === best && <span className="rounded bg-teal-50 px-1.5 text-xs font-bold text-teal-800">selected</span>}
                    </span>
                  </td>
                  {cols.map(([k]) => {
                    const v = r[k] as number | undefined
                    const isBest = r.name !== 'Majority baseline' && v === colBest(k)
                    return <td key={k} className={`py-2.5 pr-4 text-right ${isBest ? 'font-bold' : ''}`}>{v === undefined ? '–' : k === 'roc_auc_ovr' || k === 'macro_f1' ? v.toFixed(3) : pct(v, 1)}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-muted">The majority baseline reaches {pct(m.baseline.accuracy, 1)} accuracy by answering Normal every time and catches none of the {m.split.holdout_class_counts.Pathological} Pathological records, which is why accuracy alone is misleading here.</p>
      </Panel>

      <Panel className="mt-5" title="Confusion matrices on the held-out set">
        <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-4">
          {MODELS.map((n) => (
            <div key={n}>
              <h3 className="mb-2 flex items-center gap-2 text-sm font-bold"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: MODEL_COLOR[n] }} aria-hidden />{n}</h3>
              <ConfusionMatrix matrix={m.holdout[n].confusion_matrix} compact caption={`${m.holdout[n].confusion_matrix.reduce((a, r, i) => a + r[i], 0)} of ${m.split.holdout} correct`} />
            </div>
          ))}
        </div>
        <p className="mt-4 text-xs text-muted">Rows: expert label. Columns: prediction. Darker cells hold a larger share of their row.</p>
      </Panel>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.3fr_1fr]">
        <Panel title="Impact of class balancing" subtitle="5-fold cross-validation on the training set. Scaling and SMOTE are fitted inside each training fold only. Whiskers show ±1 SD across folds."
          action={<Segmented label="Metric" value={metric} onChange={setMetric} options={[{ value: 'macro_f1', label: 'Macro-F1' }, { value: 'pathological_recall', label: 'Path. recall' }]} />}>
          <Legend items={['none', 'class_weight', 'smote'].map((s) => ({ label: STRAT_LABEL[s], color: STRAT_COLOR[s] }))} />
          <div className="mt-2 h-72">
            <ResponsiveContainer>
              <BarChart data={balData} barCategoryGap="22%" barGap={2}>
                <CartesianGrid vertical={false} stroke="#e8f0ef" />
                <XAxis dataKey="model" {...AXIS} />
                <YAxis domain={[0.6, 1]} tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => v.toFixed(2)} />
                <Tooltip content={<ChartTooltip fmt={(v) => v.toFixed(3)} />} cursor={{ fill: '#e6f4f2' }} />
                {['none', 'class_weight', 'smote'].map((s) => (
                  <Bar key={s} dataKey={s} name={STRAT_LABEL[s]} fill={STRAT_COLOR[s]} radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    <ErrorBar dataKey={`${s}_err`} width={4} stroke="#4e6664" strokeWidth={1} />
                  </Bar>
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
        <Panel title={`Balancing on the holdout: ${m.balancing_holdout.model}`} subtitle="Same tuned settings, three balancing strategies, evaluated once on the held-out set.">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Strategy</th><th className="py-2 text-right font-normal">Macro-F1</th><th className="py-2 text-right font-normal">Path. recall</th><th className="py-2 text-right font-normal">Path. precision</th></tr>
            </thead>
            <tbody>
              {Object.entries(m.balancing_holdout.results).map(([s, r]) => (
                <tr key={s} className="border-b border-hair">
                  <td className="py-2.5">{STRAT_LABEL[s]}{s === m.tuning[m.balancing_holdout.model].strategy && <span className="ml-2 rounded bg-teal-50 px-1.5 text-xs font-bold text-teal-800">chosen by CV</span>}</td>
                  <td className="py-2.5 text-right">{r.macro_f1.toFixed(3)}</td>
                  <td className="py-2.5 text-right">{pct(r.pathological_recall, 1)}</td>
                  <td className="py-2.5 text-right">{pct(r.pathological_precision, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted">Balancing mostly helps the weaker models (MLP, Random Forest) find more Pathological records in cross-validation. For gradient boosting the differences are within fold-to-fold noise, so the CV choice and the holdout ranking can disagree; the strategy was kept as chosen by CV to avoid tuning on the test set.</p>
        </Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Panel title="Hyperparameter tuning" subtitle={`Randomised search, ${m.tuning[best].search_iterations} candidates per model, 5-fold CV, scored on macro-F1.`}>
          <div className="-mx-5 overflow-x-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr className="border-b border-rule"><th className="px-5 py-2 font-normal">Model</th><th className="py-2 font-normal">Balancing</th><th className="py-2 text-right font-normal">CV macro-F1</th><th className="px-5 py-2 font-normal">Chosen settings</th></tr>
              </thead>
              <tbody>
                {MODELS.map((n) => {
                  const t = m.tuning[n]
                  return (
                    <tr key={n} className="border-b border-hair align-top">
                      <td className="px-5 py-2.5 font-bold">{n}</td>
                      <td className="py-2.5">{t.strategy_label}</td>
                      <td className="py-2.5 text-right">{t.cv.macro_f1.mean.toFixed(3)} <span className="text-xs text-muted">± {t.cv.macro_f1.std.toFixed(3)}</span></td>
                      <td className="px-5 py-2.5 text-xs text-muted">
                        {Object.entries(t.best_params).filter(([, v]) => v !== null).map(([k, v]) => `${k}=${Array.isArray(v) ? `(${v.join(', ')})` : v}`).join(', ')}
                        {t.kept_default && <div className="mt-0.5 text-ink">Search did not beat the defaults, so the defaults were kept.</div>}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
        <Panel title={`Per-class results: ${best}`}>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr className="border-b border-rule"><th className="py-2 font-normal">Class</th><th className="py-2 text-right font-normal">Precision</th><th className="py-2 text-right font-normal">Recall</th><th className="py-2 text-right font-normal">F1</th><th className="py-2 text-right font-normal">Records</th></tr>
            </thead>
            <tbody>
              {CLASSES.map((c) => {
                const r = m.holdout[best].per_class[c]
                return (
                  <tr key={c} className="border-b border-hair">
                    <td className="py-2.5"><StatusBadge cls={c} size="sm" /></td>
                    <td className="py-2.5 text-right">{pct(r.precision, 1)}</td>
                    <td className="py-2.5 text-right">{pct(r.recall, 1)}</td>
                    <td className="py-2.5 text-right">{r.f1.toFixed(3)}</td>
                    <td className="py-2.5 text-right">{r.support}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted">Suspect is the hardest class: it sits between the other two and expert agreement on it is lowest, so most errors are Suspect records predicted as Normal.</p>
        </Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1fr_1.2fr]">
        <Panel title="Are the probabilities trustworthy?" subtitle={`Reliability of ${best}'s top-class probability on the holdout. Points on the dashed line are perfectly calibrated.`}>
          <Legend items={[{ label: 'As trained', color: '#0f766e' }, { label: 'Isotonic calibration', color: '#f47230' }]} />
          <div className="mt-2 h-64">
            <ResponsiveContainer>
              <LineChart margin={{ left: 0, right: 12, top: 8 }}>
                <CartesianGrid stroke="#e8f0ef" />
                <XAxis type="number" dataKey="conf" domain={[0.3, 1]} {...AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} label={{ value: 'Predicted confidence', position: 'insideBottom', offset: -2, fill: '#4e6664', fontSize: 12 }} height={40} />
                <YAxis type="number" domain={[0.3, 1]} tickLine={false} axisLine={false} width={40} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                <ReferenceLine segment={[{ x: 0.3, y: 0.3 }, { x: 1, y: 1 }]} stroke="#7d9391" strokeDasharray="4 4" />
                <Tooltip content={<ChartTooltip title={(_, p) => { const q = p as { conf: number; n: number }; return `Confidence ≈ ${pct(q.conf)} (${q.n} records)` }} fmt={(v) => `${pct(v)} correct`} />} />
                <Line data={calData} dataKey="acc" name="As trained" stroke="#0f766e" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
                <Line data={isoData} dataKey="acc" name="Isotonic" stroke="#f47230" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <table className="mt-3 w-full text-sm">
            <thead className="text-left text-xs text-muted"><tr className="border-b border-rule"><th className="py-1.5 font-normal" /><th className="py-1.5 text-right font-normal">Brier</th><th className="py-1.5 text-right font-normal">ECE</th><th className="py-1.5 text-right font-normal">Log loss</th></tr></thead>
            <tbody>
              <tr className="border-b border-hair"><td className="py-1.5">As trained</td><td className="text-right">{cal.uncalibrated.brier.toFixed(3)}</td><td className="text-right">{cal.uncalibrated.ece.toFixed(3)}</td><td className="text-right">{cal.uncalibrated.log_loss.toFixed(3)}</td></tr>
              <tr><td className="py-1.5">Isotonic</td><td className="text-right">{cal.isotonic.brier.toFixed(3)}</td><td className="text-right">{cal.isotonic.ece.toFixed(3)}</td><td className="text-right">{cal.isotonic.log_loss.toFixed(3)}</td></tr>
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">Lower is better for all three. Most predictions sit above 90% confidence, so the low-confidence points rest on few records.</p>
        </Panel>
        <Panel title="Error analysis" subtitle={`${m.errors.count} of ${m.split.holdout} held-out records misclassified by ${best}. Most confident mistakes first.`}>
          <div className="mb-3 flex flex-wrap gap-2">
            {Object.entries(m.errors.by_pair).map(([k, v]) => <span key={k} className="rounded-md bg-hair px-2 py-1 text-sm">{k}: <b>{v}</b></span>)}
          </div>
          <div className="-mx-5 max-h-80 overflow-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead className="sticky top-0 bg-paper text-left text-xs text-muted">
                <tr className="border-b border-rule"><th className="px-5 py-2 font-normal">Record</th><th className="py-2 font-normal">Expert</th><th className="py-2 font-normal">Predicted</th><th className="py-2 text-right font-normal">Confidence</th><th className="px-5 py-2 text-right font-normal">ASTV / ALTV</th></tr>
              </thead>
              <tbody>
                {m.errors.records.map((r) => (
                  <tr key={r.id} className="border-b border-hair">
                    <td className="px-5 py-2 font-bold">{r.id}</td>
                    <td className="py-2"><StatusBadge cls={r.true} size="sm" /></td>
                    <td className="py-2"><StatusBadge cls={r.predicted} size="sm" /></td>
                    <td className="py-2 text-right">{pct(r.confidence)}</td>
                    <td className="px-5 py-2 text-right">{r.ASTV} / {r.ALTV}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-muted">{m.errors.by_pair['Pathological → Normal'] ? `${m.errors.by_pair['Pathological → Normal']} Pathological record(s) were predicted Normal, the costliest error.` : 'No Pathological record was predicted Normal.'} Confident misses on Suspect records are candidates for label noise, since specialists often disagree on borderline traces.</p>
        </Panel>
      </div>
    </>
  )
}
