import { Download, FileText, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, IS_STATIC, type HistoryFilters } from '../api'
import { Button, ErrorNote, Loading, PageHeader, Panel, PriorityBadge, StatusBadge } from '../components/ui'
import { CLASSES, fmtDate, pct, useApi } from '../lib'

const PAGE = 25

export default function History() {
  const [params, setParams] = useSearchParams()
  const filters: HistoryFilters & { flagged?: string } = Object.fromEntries(params.entries())
  const [page, setPage] = useState(0)
  const [copied, setCopied] = useState('')
  const key = params.toString()
  const { data, error, loading, reload } = useApi(
    () => api.assessments({ ...filters, ...(filters.flagged ? { flagged: true } : {}), limit: PAGE, offset: page * PAGE } as HistoryFilters),
    [key, page])

  const set = (k: string, v: string) => {
    const next = new URLSearchParams(params)
    if (v) next.set(k, v); else next.delete(k)
    setPage(0)
    setParams(next)
  }
  const remove = async (id: number) => {
    await api.deleteAssessment(id)
    reload()
  }

  const sel = 'rounded-lg border border-rule bg-paper px-3 py-2 text-sm outline-none focus:border-teal-600'
  const exportFilters: HistoryFilters = { ...filters }
  delete (exportFilters as Record<string, unknown>).flagged

  return (
    <>
      <PageHeader title="History and reports" intro="Every saved assessment. Filter the list, export it as CSV, or open a printable educational report for a single record.">
        {IS_STATIC ? (
          <Button variant="secondary" onClick={async () => {
            const text = await api.exportCsv({ ...exportFilters, ...(filters.flagged ? { flagged: true } : {}) })
            try { await navigator.clipboard.writeText(text); setCopied('Copied CSV to the clipboard') } catch { setCopied('Copy is blocked here; run the local app to download CSV') }
          }}><Download size={16} aria-hidden />Copy CSV</Button>
        ) : (
        <a href={api.exportUrl(exportFilters) + (filters.flagged ? (api.exportUrl(exportFilters).includes('?') ? '&' : '?') + 'flagged=true' : '')}
          className="inline-flex items-center gap-2 rounded-lg border border-teal-600 bg-paper px-4 py-2 text-sm font-bold text-teal-700 hover:bg-teal-50">
          <Download size={16} aria-hidden />Export CSV
        </a>
        )}
        {copied && <span role="status" className="text-sm text-muted">{copied}</span>}
      </PageHeader>

      <Panel>
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-sm"><span className="mb-1 block text-muted">Search record ID or notes</span>
            <input value={filters.q ?? ''} onChange={(e) => set('q', e.target.value)} placeholder="e.g. CTG-0592" className={`${sel} w-52`} /></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Prediction</span>
            <select value={filters.predicted_class ?? ''} onChange={(e) => set('predicted_class', e.target.value)} className={sel}>
              <option value="">All classes</option>{CLASSES.map((c) => <option key={c}>{c}</option>)}
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Priority</span>
            <select value={filters.priority ?? ''} onChange={(e) => set('priority', e.target.value)} className={sel}>
              <option value="">All</option><option>Urgent review</option><option>Review</option><option>Routine</option>
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">Source</span>
            <select value={filters.source ?? ''} onChange={(e) => set('source', e.target.value)} className={sel}>
              <option value="">All</option><option value="manual">Manual entry</option><option value="sample">Held-out sample</option><option value="csv">CSV upload</option>
            </select></label>
          <label className="text-sm"><span className="mb-1 block text-muted">From</span>
            <input type="date" value={filters.date_from ?? ''} onChange={(e) => set('date_from', e.target.value)} className={sel} /></label>
          <label className="text-sm"><span className="mb-1 block text-muted">To</span>
            <input type="date" value={filters.date_to ?? ''} onChange={(e) => set('date_to', e.target.value)} className={sel} /></label>
          <label className="flex items-center gap-2 pb-2 text-sm">
            <input type="checkbox" checked={!!filters.flagged} onChange={(e) => set('flagged', e.target.checked ? '1' : '')} className="h-4 w-4 accent-teal-600" />
            Flagged only
          </label>
          {key && <Button variant="ghost" onClick={() => { setPage(0); setParams(new URLSearchParams()) }}>Clear filters</Button>}
        </div>
        {filters.batch_id && <p className="mt-3 text-sm text-muted">Showing CSV batch <b className="text-ink">{filters.batch_id}</b>.</p>}
      </Panel>

      <Panel className="mt-5" title={data ? `${data.total.toLocaleString()} assessment${data.total === 1 ? '' : 's'}` : 'Assessments'}>
        {error ? <ErrorNote message={error} onRetry={reload} /> : loading && !data ? <Loading /> : !data?.items.length ? (
          <p className="py-4 text-sm text-muted">{key ? 'No assessments match these filters.' : <>Nothing saved yet. <Link to="/assess" className="font-bold text-teal-700 underline">Run an assessment</Link> to start the history.</>}</p>
        ) : (
          <>
            <div className="-mx-5 overflow-x-auto">
              <table className="w-full min-w-[880px] text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr className="border-b border-rule">
                    <th className="px-5 py-2 font-normal">Record</th><th className="py-2 pr-4 font-normal">When</th><th className="py-2 font-normal">Source</th>
                    <th className="py-2 font-normal">Prediction</th><th className="py-2 text-right font-normal">Normal / Suspect / Path.</th>
                    <th className="py-2 pl-4 font-normal">Priority</th><th className="py-2 font-normal">Expert label</th><th className="px-5 py-2 text-right font-normal"><span className="sr-only">Actions</span></th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((a) => (
                    <tr key={a.id} className="border-b border-hair hover:bg-teal-50/50">
                      <td className="px-5 py-2.5"><Link to={`/results/${a.id}`} className="font-bold text-teal-700 hover:underline">{a.record_id}</Link></td>
                      <td className="py-2.5 pr-4 text-muted whitespace-nowrap">{fmtDate(a.created_at)}</td>
                      <td className="py-2.5 pr-4 text-muted whitespace-nowrap">{a.source === 'csv' ? `CSV ${a.batch_id}` : a.source === 'sample' ? 'Held-out' : 'Manual'}</td>
                      <td className="py-2.5"><StatusBadge cls={a.predicted_class} size="sm" /></td>
                      <td className="py-2.5 text-right">{pct(a.probabilities.Normal)} / {pct(a.probabilities.Suspect)} / {pct(a.probabilities.Pathological)}</td>
                      <td className="py-2.5 pl-4"><PriorityBadge priority={a.review_priority} /></td>
                      <td className="py-2.5">{a.reference_label ? <span className={a.agrees_with_reference ? 'text-muted' : 'font-bold text-path-ink'}>{a.reference_label}{!a.agrees_with_reference && ' (differs)'}</span> : <span className="text-faint">–</span>}</td>
                      <td className="px-5 py-2.5">
                        <div className="flex justify-end gap-1">
                          {!IS_STATIC && <a href={api.reportUrl(a.id!)} target="_blank" rel="noreferrer" className="rounded p-1.5 text-teal-700 hover:bg-teal-50" aria-label={`Open report for ${a.record_id}`} title="Printable report"><FileText size={16} /></a>}
                          <button onClick={() => remove(a.id!)} className="rounded p-1.5 text-muted hover:bg-path-bg hover:text-path-ink" aria-label={`Delete ${a.record_id}`} title="Delete"><Trash2 size={16} /></button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {data.total > PAGE && (
              <div className="mt-4 flex items-center gap-3 text-sm">
                <Button variant="secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</Button>
                <span className="text-muted">Page {page + 1} of {Math.ceil(data.total / PAGE)}</span>
                <Button variant="secondary" disabled={(page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>Next</Button>
              </div>
            )}
          </>
        )}
      </Panel>
    </>
  )
}
