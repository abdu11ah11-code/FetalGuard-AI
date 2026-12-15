import { CheckCircle2, ClipboardPlus, FileText, XCircle } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { api, IS_STATIC } from '../api'
import { useMeta } from '../App'
import { MeasurementStrip } from '../components/MeasurementStrip'
import { ShapBars } from '../components/ShapBars'
import { ErrorNote, Loading, PageHeader, Panel, PriorityBadge, ProbabilityBars, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, MODEL_COLOR, fmtDate, pct, useApi } from '../lib'
import type { AssessmentDetail } from '../types'

export default function Results() {
  const { id } = useParams()
  const latest = useApi(() => (id ? Promise.resolve(null) : api.assessments({ limit: 1 })), [id])
  const targetId = id ?? latest.data?.items[0]?.id ?? null
  const detail = useApi(() => (targetId ? api.assessment(targetId) : Promise.resolve(null)), [targetId])
  const analytics = useApi(api.dataset)

  if (!id && latest.data && latest.data.total === 0) {
    return (
      <>
        <PageHeader title="Prediction results" />
        <Panel>
          <p className="text-muted">No assessments yet. Results appear here after you run the model on a record.</p>
          <Link to="/assess" className="mt-4 inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-bold text-white hover:bg-teal-700"><ClipboardPlus size={16} aria-hidden />Start an assessment</Link>
        </Panel>
      </>
    )
  }
  if (detail.error) return <ErrorNote message={detail.error} onRetry={detail.reload} />
  if (!detail.data) return <Loading label="Running the model" />
  return <ResultView a={detail.data} analytics={analytics.data} isLatest={!id} />
}

function ResultView({ a, analytics, isLatest }: { a: AssessmentDetail; analytics: ReturnType<typeof useApi<import('../types').DatasetAnalytics>>['data']; isLatest: boolean }) {
  const meta = useMeta()
  const names = Object.fromEntries(meta.features.map((f) => [f.key, f.name]))
  const exp = a.explanation
  const top3 = exp?.contributions.slice(0, 3) ?? []

  return (
    <>
      <PageHeader title={`Record ${a.record_id}`}
        intro={<>{isLatest && 'Most recent assessment. '}{fmtDate(a.created_at)}, {a.source === 'sample' ? 'held-out sample' : a.source === 'csv' ? `CSV batch ${a.batch_id}` : 'manual entry'}, model {a.model_name}.</>}>
        <div className="no-print flex flex-wrap gap-2">
          {a.id && !IS_STATIC && <a href={api.reportUrl(a.id)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 rounded-lg border border-teal-600 bg-paper px-4 py-2 text-sm font-bold text-teal-700 hover:bg-teal-50"><FileText size={16} aria-hidden />Printable report</a>}
          <Link to="/assess" className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-bold text-white hover:bg-teal-700"><ClipboardPlus size={16} aria-hidden />New assessment</Link>
        </div>
      </PageHeader>

      <div className="grid gap-5 lg:grid-cols-[1.15fr_1fr]">
        <section aria-label="Prediction" className="min-w-0 rounded-xl border border-rule bg-paper p-6" style={{ borderTop: `6px solid ${CLASS_FILL[a.predicted_class]}` }}>
          <div className="text-sm text-muted">Resembles expert-labelled records classed as</div>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <StatusBadge cls={a.predicted_class} size="lg" />
            <PriorityBadge priority={a.review_priority} />
          </div>
          <p className="mt-2 text-sm text-muted">{a.priority_reason}. {a.review_priority === 'Routine' ? 'No flag raised.' : 'Flagged for review by a qualified clinician in a real setting.'}</p>
          <div className="mt-6"><ProbabilityBars p={a.probabilities} highlight={a.predicted_class} /></div>
          {a.reference_label && (
            <div className={`mt-6 flex items-start gap-2.5 rounded-lg px-4 py-3 text-sm ${a.agrees_with_reference ? 'bg-teal-50' : 'bg-path-bg'}`}>
              {a.agrees_with_reference ? <CheckCircle2 className="mt-0.5 shrink-0 text-teal-700" size={18} aria-hidden /> : <XCircle className="mt-0.5 shrink-0 text-path-ink" size={18} aria-hidden />}
              <div>
                <b>{a.agrees_with_reference ? 'Agrees with the expert label' : 'Differs from the expert label'}</b>: specialists labelled this record <b>{a.reference_label}</b>.
                {!a.agrees_with_reference && ' Disagreements like this are listed in the ML laboratory error analysis.'}
              </div>
            </div>
          )}
        </section>

        <Panel title="Why this result" subtitle={exp ? `SHAP contributions toward ${exp.explained_class}, in ${exp.space}.` : undefined}
          action={<Link to={`/explain?id=${a.id}`} className="text-sm font-bold text-teal-700 hover:underline">Full explanation</Link>}>
          {exp ? (
            <>
              <p className="mb-4 text-sm">
                Strongest signals: {top3.map((c, i) => (
                  <span key={c.feature}>{i > 0 && (i === top3.length - 1 ? ' and ' : ', ')}<b>{names[c.feature]?.toLowerCase()}</b> {c.impact > 0 ? 'pushed toward' : 'pushed away from'} {exp.explained_class}</span>
                ))}.
              </p>
              <ShapBars contributions={exp.contributions} cls={exp.explained_class} top={8} names={names} />
            </>
          ) : <p className="text-sm text-muted">No explanation available.</p>}
        </Panel>
      </div>

      <Panel className="mt-5" title="The 21 CTG measurements" subtitle="Each value is placed against the spread of the whole dataset, with the typical range for Normal records shaded.">
        <MeasurementStrip features={a.features} meta={meta.features} analytics={analytics} />
      </Panel>

      {a.model_comparison && (
        <Panel className="mt-5" title="What the other models say" subtitle="All four trained classifiers on the same record. The selected model is chosen by cross-validated macro-F1.">
          <div className="-mx-5 overflow-x-auto">
            <table className="w-full min-w-[620px] text-sm">
              <thead className="text-left text-xs text-muted">
                <tr className="border-b border-rule">
                  <th className="px-5 py-2 font-normal">Model</th>
                  {CLASSES.map((c) => <th key={c} className="py-2 font-normal">{c}</th>)}
                  <th className="px-5 py-2 font-normal">Prediction</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(a.model_comparison).map(([m, p]) => {
                  const pred = CLASSES.reduce((b, c) => (p[c] > p[b] ? c : b), CLASSES[0])
                  return (
                    <tr key={m} className="border-b border-hair">
                      <td className="px-5 py-2.5">
                        <span className="inline-flex items-center gap-2"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: MODEL_COLOR[m] }} aria-hidden />
                          <b>{m}</b>{m === a.model_name && <span className="text-xs text-muted">selected</span>}</span>
                      </td>
                      {CLASSES.map((c) => (
                        <td key={c} className="py-2.5 pr-4">
                          <div className="flex items-center gap-2">
                            <div className="h-2 w-20 rounded-r bg-hair" aria-hidden><div className="h-2 rounded-r" style={{ width: `${p[c] * 100}%`, background: CLASS_FILL[c] }} /></div>
                            <span className="w-11 text-right">{pct(p[c])}</span>
                          </div>
                        </td>
                      ))}
                      <td className="px-5 py-2.5"><StatusBadge cls={pred} size="sm" /></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
      <p className="mt-6 text-xs text-muted">{meta.disclaimer}</p>
    </>
  )
}
