import { Dices, FileUp, Play, RotateCcw } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, IS_STATIC } from '../api'
import { useMeta } from '../App'
import { Button, ErrorNote, Loading, PageHeader, Panel, PriorityBadge, Segmented, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtValue, pct, useApi } from '../lib'
import type { BatchResult, ClassName, FeatureMeta, Sample } from '../types'

type Tab = 'manual' | 'sample' | 'csv'

export default function NewAssessment() {
  const [tab, setTab] = useState<Tab>('sample')
  return (
    <>
      <PageHeader title="New assessment" intro="Classify one CTG record from its 21 extracted measurements, pick a record the model never saw during training, or upload a CSV to classify many at once." />
      <div className="mb-5">
        <Segmented label="Input method" value={tab} onChange={setTab} options={[
          { value: 'sample', label: 'Held-out sample' },
          { value: 'manual', label: 'Manual entry' },
          { value: 'csv', label: 'CSV upload' },
        ]} />
      </div>
      {tab === 'manual' && IS_STATIC && (
        <p className="mb-4 rounded-lg bg-teal-50 px-4 py-3 text-sm text-teal-800">This online preview can only show results for held-out records. To score your own values, run the local app (see the README).</p>
      )}
      {tab === 'manual' && <ManualEntry />}
      {tab === 'sample' && <SamplePicker />}
      {tab === 'csv' && <CsvUpload />}
    </>
  )
}

function groupBy(meta: FeatureMeta[]) {
  return meta.reduce<Record<string, FeatureMeta[]>>((acc, f) => { (acc[f.group] ||= []).push(f); return acc }, {})
}

function stepFor(f: FeatureMeta) {
  if (f.max <= 1) return 0.001
  if (f.key === 'MSTV' || f.key === 'MLTV') return 0.1
  return 1
}

function ManualEntry({ initial, reference, recordId }: { initial?: Record<string, number>; reference?: ClassName; recordId?: string }) {
  const meta = useMeta()
  const nav = useNavigate()
  const medians = useMemo(() => Object.fromEntries(meta.features.map((f) => [f.key, String(f.median)])), [meta])
  const [values, setValues] = useState<Record<string, string>>(
    initial ? Object.fromEntries(Object.entries(initial).map(([k, v]) => [k, String(v)])) : medians)
  const [rid, setRid] = useState(recordId ?? '')
  const [notes, setNotes] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const issues = meta.features.flatMap((f) => {
    const raw = values[f.key]
    if (raw === undefined || raw.trim() === '') return [{ key: f.key, msg: 'Required' }]
    const v = Number(raw)
    if (Number.isNaN(v)) return [{ key: f.key, msg: 'Enter a number' }]
    return []
  })
  const warn = (f: FeatureMeta) => {
    const v = Number(values[f.key])
    return !Number.isNaN(v) && values[f.key] !== '' && (v < f.min || v > f.max)
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (issues.length) { setError(`Fix ${issues.length} field${issues.length > 1 ? 's' : ''} before running the model.`); return }
    setBusy(true); setError(null)
    try {
      const features = Object.fromEntries(meta.features.map((f) => [f.key, Number(values[f.key])]))
      const res = await api.predict({ features, source: reference ? 'sample' : 'manual', record_id: rid || undefined, reference_label: reference ?? null, notes: notes || undefined })
      nav(`/results/${res.id}`)
    } catch (err) { setError((err as Error).message) } finally { setBusy(false) }
  }

  return (
    <form onSubmit={submit} noValidate>
      <div className="grid gap-5 lg:grid-cols-2">
        {Object.entries(groupBy(meta.features)).map(([group, fs]) => (
          <Panel key={group} title={group}>
            <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
              {fs.map((f) => {
                const issue = issues.find((i) => i.key === f.key)
                const id = `f-${f.key}`
                return (
                  <div key={f.key}>
                    <label htmlFor={id} className="flex items-baseline justify-between gap-2 text-sm">
                      <span><b>{f.key}</b> <span className="text-muted">{f.name}</span></span>
                    </label>
                    <div className="mt-1 flex items-center rounded-lg border border-rule bg-paper focus-within:border-teal-600 focus-within:ring-2 focus-within:ring-teal-100">
                      <input id={id} inputMode="decimal" value={values[f.key] ?? ''} aria-invalid={!!issue}
                        aria-describedby={`${id}-hint`} step={stepFor(f)}
                        onChange={(e) => setValues({ ...values, [f.key]: e.target.value })}
                        className="w-full rounded-lg bg-transparent px-3 py-2 outline-none" />
                      <span className="pr-3 text-xs whitespace-nowrap text-muted">{f.unit}</span>
                    </div>
                    <p id={`${id}-hint`} className={`mt-0.5 text-xs ${issue ? 'font-bold text-path-ink' : warn(f) ? 'text-suspect-ink' : 'text-faint'}`}>
                      {issue ? issue.msg : warn(f) ? `Outside the training range ${fmtValue(f.min)} to ${fmtValue(f.max)}` : `Training range ${fmtValue(f.min)} to ${fmtValue(f.max)}`}
                    </p>
                  </div>
                )
              })}
            </div>
          </Panel>
        ))}
        <Panel title="Record details">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="rid" className="text-sm font-bold">Record ID <span className="font-normal text-muted">(optional)</span></label>
              <input id="rid" value={rid} maxLength={40} onChange={(e) => setRid(e.target.value)} placeholder="Generated if left empty"
                className="mt-1 w-full rounded-lg border border-rule px-3 py-2 outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100" />
            </div>
            <div>
              <label htmlFor="notes" className="text-sm font-bold">Notes <span className="font-normal text-muted">(optional)</span></label>
              <input id="notes" value={notes} maxLength={500} onChange={(e) => setNotes(e.target.value)}
                className="mt-1 w-full rounded-lg border border-rule px-3 py-2 outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100" />
            </div>
          </div>
          {reference && <p className="mt-3 text-sm text-muted">Expert reference label for this record: <StatusBadge cls={reference} size="sm" /></p>}
        </Panel>
      </div>
      <div className="sticky bottom-0 z-10 -mx-4 mt-5 flex flex-wrap items-center gap-3 border-t border-rule bg-page/95 px-4 py-3 backdrop-blur sm:-mx-8 sm:px-8">
        <Button type="submit" disabled={busy}><Play size={16} aria-hidden />{busy ? 'Running model…' : 'Run model'}</Button>
        {!initial && <Button type="button" variant="ghost" onClick={() => setValues(medians)}><RotateCcw size={16} aria-hidden />Reset to dataset medians</Button>}
        {error && <span role="alert" className="text-sm font-bold text-path-ink">{error}</span>}
      </div>
    </form>
  )
}

function SamplePicker() {
  const [cls, setCls] = useState<ClassName | 'all'>('all')
  const { data, error, loading, reload } = useApi(() => api.samples(cls === 'all' ? undefined : cls, 500), [cls])
  const [picked, setPicked] = useState<Sample | null>(null)
  const [busy, setBusy] = useState(false)

  const pick = async (fn: () => Promise<Sample>) => {
    setBusy(true)
    try { setPicked(await fn()) } finally { setBusy(false) }
  }

  if (picked) {
    return (
      <>
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <Button variant="secondary" onClick={() => setPicked(null)}>Choose another record</Button>
          <span className="text-sm text-muted">Held-out record <b className="text-ink">{picked.record_id}</b>. The values below are what the model will see; you can edit them first.</span>
        </div>
        <ManualEntry key={picked.record_id} initial={picked.features} reference={picked.reference_label} recordId={picked.record_id} />
      </>
    )
  }

  return (
    <Panel title="Held-out test records" subtitle={`These ${data?.total ?? ''} records were split off before training and never used to fit or tune the model, so they show honest performance. Each carries the expert reference label to compare against.`}
      action={<Button variant="secondary" disabled={busy} onClick={() => pick(() => api.randomSample(cls === 'all' ? undefined : cls))}><Dices size={16} aria-hidden />Pick one at random</Button>}>
      <div className="mb-4">
        <Segmented label="Filter by expert label" value={cls} onChange={setCls}
          options={[{ value: 'all', label: 'All' }, ...CLASSES.map((c) => ({ value: c, label: c }))]} />
      </div>
      {error ? <ErrorNote message={error} onRetry={reload} /> : loading || !data ? <Loading /> : (
        <div className="-mx-5 max-h-[520px] overflow-auto">
          <table className="w-full min-w-[620px] text-sm">
            <thead className="sticky top-0 bg-paper text-left text-xs text-muted">
              <tr className="border-b border-rule">
                <th className="px-5 py-2 font-normal">Record</th>
                <th className="py-2 font-normal">Expert label</th>
                <th className="py-2 text-right font-normal">LB (bpm)</th>
                <th className="py-2 text-right font-normal">ASTV (%)</th>
                <th className="py-2 text-right font-normal">ALTV (%)</th>
                <th className="py-2 text-right font-normal">AC (/s)</th>
                <th className="px-5 py-2 text-right font-normal"><span className="sr-only">Action</span></th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((s) => (
                <tr key={s.record_id} className="border-b border-hair hover:bg-teal-50/60">
                  <td className="px-5 py-2 font-bold">{s.record_id}</td>
                  <td className="py-2"><StatusBadge cls={s.label} size="sm" /></td>
                  <td className="py-2 text-right">{s.LB}</td>
                  <td className="py-2 text-right">{s.ASTV}</td>
                  <td className="py-2 text-right">{s.ALTV}</td>
                  <td className="py-2 text-right">{fmtValue(s.AC)}</td>
                  <td className="px-5 py-2 text-right">
                    <button disabled={busy} onClick={() => pick(() => api.sample(s.record_id))} className="font-bold text-teal-700 hover:underline">Select</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}

function CsvUpload() {
  const input = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<BatchResult | null>(null)

  const run = async (file?: File) => {
    if (!file) return
    setBusy(true); setError(null); setResult(null)
    try { setResult(await api.batch(file)) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-5">
      <Panel title="Upload a CSV of CTG records" subtitle="One row per record with the 21 feature columns (UCI names such as LB, AC, ASTV, or the Kaggle long names). Optional columns: record_id, and fetal_health (1, 2, 3) to compare with the expert label.">
        <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); run(e.dataTransfer.files[0]) }}
          className={`flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors ${drag ? 'border-teal-600 bg-teal-50' : 'border-rule'}`}>
          <FileUp className="text-teal-600" size={30} aria-hidden />
          <p className="text-muted">Drop a .csv file here, or</p>
          <Button onClick={() => input.current?.click()} disabled={busy}>{busy ? 'Classifying…' : 'Choose file'}</Button>
          <input ref={input} type="file" accept=".csv,text/csv" className="sr-only" onChange={(e) => run(e.target.files?.[0])} aria-label="CSV file" />
          {IS_STATIC ? (
            <button disabled={busy} onClick={async () => {
              const { SAMPLE_BATCH_CSV } = await import('../staticApi')
              run(new File([SAMPLE_BATCH_CSV], 'sample_batch.csv', { type: 'text/csv' }))
            }} className="text-sm font-bold text-teal-700 hover:underline">Use the sample file with 40 held-out records</button>
          ) : (
            <a href="/sample_batch.csv" download className="text-sm font-bold text-teal-700 hover:underline">Download a sample file with 40 held-out records</a>
          )}
        </div>
        {error && <div className="mt-4"><ErrorNote message={error} /></div>}
      </Panel>

      {result && (
        <Panel title={`Classified ${result.count} records from ${result.filename}`}
          subtitle={<>Batch {result.batch_id}. {result.flagged} flagged for review.{result.agreement !== null && <> Agreement with the expert labels in the file: <b className="text-ink">{pct(result.agreement, 1)}</b>.</>}</>}
          action={<Link to={`/history?batch_id=${result.batch_id}`} className="text-sm font-bold text-teal-700 hover:underline">Open in history</Link>}>
          <div className="mb-4 flex h-3 gap-[2px] overflow-hidden rounded" aria-hidden>
            {CLASSES.map((c) => result.class_counts[c] > 0 && <div key={c} style={{ width: `${(result.class_counts[c] / result.count) * 100}%`, background: CLASS_FILL[c] }} />)}
          </div>
          <p className="mb-3 text-sm">{CLASSES.map((c) => `${result.class_counts[c]} ${c}`).join(', ')}</p>
          <div className="-mx-5 max-h-[480px] overflow-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead className="sticky top-0 bg-paper text-left text-xs text-muted">
                <tr className="border-b border-rule">
                  <th className="px-5 py-2 font-normal">Row</th><th className="py-2 font-normal">Record</th>
                  <th className="py-2 font-normal">Prediction</th><th className="py-2 text-right font-normal">P(Pathological)</th>
                  <th className="py-2 font-normal pl-4">Priority</th><th className="px-5 py-2 font-normal">Expert label</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((r) => (
                  <tr key={r.row} className="border-b border-hair">
                    <td className="px-5 py-2 text-muted">{r.row}</td>
                    <td className="py-2">{r.id ? <Link to={`/results/${r.id}`} className="font-bold text-teal-700 hover:underline">{r.record_id}</Link> : r.record_id}</td>
                    <td className="py-2"><StatusBadge cls={r.predicted_class} size="sm" /></td>
                    <td className="py-2 text-right">{pct(r.probabilities.Pathological, 1)}</td>
                    <td className="py-2 pl-4"><PriorityBadge priority={r.review_priority} /></td>
                    <td className="px-5 py-2">{r.reference_label ? <span className={r.reference_label === r.predicted_class ? 'text-muted' : 'font-bold text-path-ink'}>{r.reference_label}{r.reference_label !== r.predicted_class && ' (differs)'}</span> : '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  )
}
