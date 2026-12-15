import { ClipboardPlus } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ChartTooltip, ErrorNote, Legend, Loading, PageHeader, Panel, PriorityBadge, Stat, StatusBadge } from '../components/ui'
import { CLASS_FILL, CLASSES, fmtDate, pct, useApi } from '../lib'
import type { Assessment, ClassName } from '../types'

function ClassShare({ counts, total }: { counts: Record<ClassName, number>; total: number }) {
  return (
    <div>
      <div className="flex h-4 gap-[2px] overflow-hidden rounded" aria-hidden>
        {CLASSES.map((c) => counts[c] > 0 && (
          <div key={c} style={{ width: `${(counts[c] / Math.max(total, 1)) * 100}%`, background: CLASS_FILL[c] }} />
        ))}
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-3">
        {CLASSES.map((c) => (
          <div key={c}>
            <dt><StatusBadge cls={c} size="sm" /></dt>
            <dd className="mt-1 text-xl font-bold">{counts[c].toLocaleString()} <span className="text-sm font-normal text-muted">{pct(counts[c] / Math.max(total, 1), 1)}</span></dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

export function AssessmentTable({ rows, empty }: { rows: Assessment[]; empty: React.ReactNode }) {
  const nav = useNavigate()
  if (!rows.length) return <div className="py-6 text-sm text-muted">{empty}</div>
  return (
    <div className="-mx-5 overflow-x-auto">
      <table className="w-full min-w-[560px] text-sm">
        <thead className="text-left text-xs text-muted">
          <tr className="border-b border-rule">
            <th className="px-5 py-2 font-normal">Record</th>
            <th className="py-2 pr-4 font-normal">When</th>
            <th className="py-2 font-normal">Prediction</th>
            <th className="py-2 text-right font-normal">Confidence</th>
            <th className="px-5 py-2 font-normal">Priority</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((a) => (
            <tr key={a.id} onClick={() => nav(`/results/${a.id}`)} className="cursor-pointer border-b border-hair hover:bg-teal-50/60">
              <td className="px-5 py-2.5"><Link to={`/results/${a.id}`} className="font-bold text-teal-700 hover:underline" onClick={(e) => e.stopPropagation()}>{a.record_id}</Link></td>
              <td className="py-2.5 pr-4 text-muted whitespace-nowrap">{fmtDate(a.created_at)}</td>
              <td className="py-2.5"><StatusBadge cls={a.predicted_class} size="sm" /></td>
              <td className="py-2.5 text-right">{pct(a.probabilities[a.predicted_class])}</td>
              <td className="px-5 py-2.5"><PriorityBadge priority={a.review_priority} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function OverviewPage() {
  const { data, error, loading, reload } = useApi(api.overview)
  if (loading && !data) return <Loading />
  if (error || !data) return <ErrorNote message={error ?? ''} onRetry={reload} />
  const a = data.assessments
  const hasActivity = a.total > 0

  return (
    <>
      <PageHeader title="Overview" intro="Assessments run in this workspace, the records flagged for review, and the dataset the model learned from.">
        <Link to="/assess" className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-bold text-white hover:bg-teal-700">
          <ClipboardPlus size={17} aria-hidden /> New assessment
        </Link>
      </PageHeader>

      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4">
        <Panel><Stat label="Total assessments" value={a.total.toLocaleString()} detail={hasActivity ? `${a.by_priority['Urgent review']} urgent, ${a.by_priority.Review} for review` : 'None yet'} /></Panel>
        <Panel><Stat label="Flagged for review" value={a.flagged.toLocaleString()} detail={hasActivity ? `${pct(a.flagged / a.total)} predicted Suspect or Pathological` : 'Suspect and Pathological results'} /></Panel>
        <Panel><Stat label="Agreement with expert label" value={pct(a.reference_agreement, 1)} detail={a.reference_checked ? `Across ${a.reference_checked} records that had a reference label` : 'Run held-out samples to measure this'} /></Panel>
        <Panel><Stat label={`${data.model.name} on held-out test set`} value={data.model.macro_f1.toFixed(3)} detail={<>Macro-F1. Pathological recall {pct(data.model.pathological_recall)}, accuracy {pct(data.model.accuracy, 1)}</>} /></Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-[1.1fr_1fr]">
        <Panel title="Assessed records by predicted class" subtitle={hasActivity ? undefined : 'Your first assessment will appear here.'}>
          <ClassShare counts={a.by_class} total={a.total} />
          {a.by_day.length > 1 && (
            <div className="mt-6">
              <Legend items={CLASSES.map((c) => ({ label: c, color: CLASS_FILL[c] }))} />
              <div className="mt-2 h-44">
                <ResponsiveContainer>
                  <BarChart data={a.by_day} barCategoryGap="30%">
                    <CartesianGrid vertical={false} stroke="#e8f0ef" />
                    <XAxis dataKey="day" tickLine={false} axisLine={{ stroke: '#c2d3d1' }} tickFormatter={(d: string) => d.slice(5)} />
                    <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={32} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: '#e6f4f2' }} />
                    {CLASSES.map((c, i) => (
                      <Bar key={c} dataKey={c} stackId="d" fill={CLASS_FILL[c]} stroke="#fff" strokeWidth={1}
                        radius={i === 2 ? [4, 4, 0, 0] : 0} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </Panel>
        <Panel title="Training data: UCI Cardiotocography" subtitle={`${data.dataset.raw_total.toLocaleString()} expert-labelled records; ${data.dataset.raw_total - data.dataset.total} exact duplicates removed before splitting.`}>
          <ClassShare counts={data.dataset.by_class} total={data.dataset.total} />
          <p className="mt-4 text-sm text-muted">
            A model that always answers Normal would score {pct(data.dataset.by_class.Normal / data.dataset.total, 1)} accuracy and miss every Pathological record,
            so this dashboard reports macro-F1 and Pathological recall first.
          </p>
        </Panel>
      </div>

      <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <Panel title="Flagged records" subtitle="Suspect and Pathological predictions, urgent ones first."
          action={<Link to="/history?flagged=1" className="text-sm font-bold text-teal-700 hover:underline">View all</Link>}>
          <AssessmentTable rows={data.flagged} empty="No records flagged yet." />
        </Panel>
        <Panel title="Recent assessments" action={<Link to="/history" className="text-sm font-bold text-teal-700 hover:underline">History</Link>}>
          <AssessmentTable rows={data.recent} empty={<>No assessments yet. <Link to="/assess" className="font-bold text-teal-700 underline">Run your first one</Link>.</>} />
        </Panel>
      </div>
    </>
  )
}
