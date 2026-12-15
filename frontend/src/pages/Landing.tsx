import {
  Activity, BarChart3, ClipboardPlus, FileClock, FlaskConical, LayoutDashboard, Sparkles,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { CLASS_INK, CLASSES, MODEL_COLOR, MODELS, pct, useApi } from '../lib'
import type { ModelReport } from '../types'

/* ------------------------------------------------------------------------------------------
   Hero trace: ten minutes of a synthetic, textbook-normal CTG, drawn on chart paper.
   FHR channel 100-180 bpm on top, uterine activity 0-100 below, the way the paper is printed.
   The annotations name the measurements the model actually reads (LB, AC, ASTV, UC).
------------------------------------------------------------------------------------------- */
const MINUTES = 10
const SPS = 2 // samples per second
const N = MINUTES * 60 * SPS
const W = 1200
const FHR_H = 240
const UC_H = 90

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296
    return seed / 4294967296
  }
}

const bump = (t: number, centre: number, width: number) => Math.exp(-(((t - centre) / width) ** 2))

function buildTrace() {
  const r = rng(7)
  let drift = 0
  const fhr: number[] = []
  const uc: number[] = []
  for (let i = 0; i < N; i++) {
    const t = i / SPS
    drift = drift * 0.96 + (r() - 0.5) * 1.6
    const jitter = (r() - 0.5) * 4.2
    const accel = 21 * bump(t, 95, 11) + 18 * bump(t, 318, 10) + 16 * bump(t, 505, 9)
    fhr.push(138 + drift + jitter + accel)
    const contraction = 58 * bump(t, 175, 32) + 52 * bump(t, 420, 30)
    uc.push(12 + contraction + (r() - 0.5) * 2.4)
  }
  const x = (i: number) => (i / (N - 1)) * W
  const yF = (v: number) => FHR_H - ((v - 100) / 80) * FHR_H
  const yU = (v: number) => UC_H - (v / 100) * UC_H
  const path = (vals: number[], y: (v: number) => number) =>
    vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('')
  return { fhr: path(fhr, yF), uc: path(uc, yU) }
}

const TRACE = buildTrace()

function Grid({ h, rows }: { h: number; rows: number }) {
  const lines = []
  for (let s = 0; s <= MINUTES * 60; s += 20) {
    const x = (s / (MINUTES * 60)) * W
    lines.push(<line key={`v${s}`} x1={x} x2={x} y1={0} y2={h} className={s % 60 === 0 ? 'stroke-teal-600/30' : 'stroke-teal-600/12'} />)
  }
  for (let j = 0; j <= rows; j++) {
    const y = (j / rows) * h
    lines.push(<line key={`h${j}`} x1={0} x2={W} y1={y} y2={y} className={j % 2 === 0 ? 'stroke-teal-600/30' : 'stroke-teal-600/12'} />)
  }
  return <g strokeWidth={1} vectorEffect="non-scaling-stroke">{lines}</g>
}

/** An annotation pinned to a point on the trace: x as % of width, y as % of the FHR channel. */
function Note({ x, y, code, children, align = 'left', className = '' }: {
  x: number; y: number; code: string; children: string; align?: 'left' | 'right'; className?: string
}) {
  return (
    <div className={`fg-note absolute ${className}`} style={{ left: `${x}%`, top: `${y}%` }}>
      <div className={`absolute bottom-0 h-7 w-px bg-ink/50 ${align === 'right' ? 'right-0' : 'left-0'}`} />
      <div className={`absolute bottom-7 w-max max-w-[13rem] text-[13px] leading-snug ${align === 'right' ? 'right-0 text-right' : 'left-0'}`}>
        <span className="font-bold text-teal-800">{code}</span> <span className="text-ink">{children}</span>
      </div>
    </div>
  )
}

function HeroTrace() {
  return (
    <figure className="mt-14">
      <div className="relative overflow-hidden rounded-xl border border-teal-100 bg-[#fbfefd]">
        <div className="min-w-[760px] pt-20 pb-4">
          <div className="relative mr-4 ml-12">
            {/* bpm scale */}
            {[180, 160, 140, 120, 100].map((v) => (
              <span key={v} className="absolute -left-10 w-8 -translate-y-1/2 text-right text-[11px] text-faint" style={{ top: `${((180 - v) / 80) * 100}%` }}>{v}</span>
            ))}
            <svg viewBox={`0 0 ${W} ${FHR_H}`} preserveAspectRatio="none" className="block h-[200px] w-full sm:h-[240px]" aria-hidden>
              <Grid h={FHR_H} rows={8} />
              <rect x={0} y={FHR_H - (150 - 100) / 80 * FHR_H} width={W} height={(40 / 80) * FHR_H} className="fill-normal/7" />
              <path d={TRACE.fhr} pathLength={1} fill="none" stroke="#0a4d48" strokeWidth={1.6} strokeLinejoin="round" vectorEffect="non-scaling-stroke" className="fg-draw" />
            </svg>
            <Note x={28} y={45} code="LB" className="hidden sm:block">baseline about 138 bpm</Note>
            <Note x={14.6} y={22} code="AC">acceleration, a healthy rise</Note>
            <Note x={66} y={45} code="ASTV" className="hidden md:block">beat-to-beat variability</Note>
            <Note x={84} y={28} code="AC" align="right" className="hidden sm:block">another acceleration</Note>
          </div>
          <div className="relative mt-3 mr-4 ml-12">
            <span className="absolute -left-10 top-0 w-8 text-right text-[11px] text-faint">UC</span>
            <svg viewBox={`0 0 ${W} ${UC_H}`} preserveAspectRatio="none" className="block h-[70px] w-full" aria-hidden>
              <Grid h={UC_H} rows={4} />
              <path d={TRACE.uc} pathLength={1} fill="none" stroke="#2fa69a" strokeWidth={1.6} strokeLinejoin="round" vectorEffect="non-scaling-stroke" className="fg-draw" />
            </svg>
          </div>
        </div>
        <div className="fg-verdict absolute top-4 right-4 flex items-center gap-2 rounded-lg border border-rule bg-paper px-3 py-2 text-sm shadow-[0_1px_0_rgba(14,42,42,0.06)]">
          <span className="text-muted">Model reads this as</span>
          <span className="rounded-full bg-normal-bg px-2.5 py-0.5 font-bold" style={{ color: CLASS_INK.Normal }}>Normal</span>
        </div>
      </div>
      <figcaption className="mt-3 max-w-[72ch] text-sm text-muted">
        Ten minutes of an illustrative fetal heart rate trace (top) and contractions (bottom). The green band is the 110 to 150 bpm range.
        FetalGuard does not read the curve itself. It reads 21 numbers that clinicians’ software measures from traces like this one.
      </figcaption>
    </figure>
  )
}

/* ------------------------------------------------------------------------------------------ */

const STEPS = [
  { title: 'Measure', body: '21 values summarise each trace: baseline rate, accelerations, decelerations, variability and the shape of the heart-rate histogram.' },
  { title: 'Classify', body: 'Four models were trained and tuned on 1,690 records. XGBoost scored best in cross-validation and is the one the app uses.' },
  { title: 'Explain', body: 'SHAP values show which measurements pushed each prediction toward Normal, Suspect or Pathological, and by how much.' },
  { title: 'Flag', body: 'Suspect and Pathological results are marked for review, with Pathological ones marked urgent, so nothing worrying sits unread.' },
]

function Matrix({ m }: { m: number[][] }) {
  const max = Math.max(...m.flat())
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[300px] border-separate border-spacing-1 text-center">
        <caption className="sr-only">XGBoost confusion matrix on the held-out set: rows are the experts’ label, columns the model’s prediction</caption>
        <thead>
          <tr>
            <th className="w-24 sm:w-32" />
            <th colSpan={3} className="pb-1 text-left text-sm font-normal text-muted">Model predicted</th>
          </tr>
          <tr>
            <th className="text-left text-sm font-normal text-muted">Experts said</th>
            {CLASSES.map((c) => <th key={c} scope="col" className="pb-1 text-xs font-bold sm:text-sm" style={{ color: CLASS_INK[c] }}>{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {m.map((row, i) => (
            <tr key={CLASSES[i]}>
              <th scope="row" className="pr-2 text-left text-xs font-bold sm:text-sm" style={{ color: CLASS_INK[CLASSES[i]] }}>{CLASSES[i]}</th>
              {row.map((v, j) => {
                const diag = i === j
                const a = v === 0 ? 0 : 0.12 + 0.88 * (v / max) ** 0.45
                return (
                  <td key={j} className="h-16 rounded-md text-xl font-bold"
                    style={{
                      background: diag ? `rgba(15,118,110,${a})` : v ? `rgba(220,60,61,${Math.min(0.08 + v / 40, 0.3)})` : '#ffffff',
                      color: diag && a > 0.5 ? '#fff' : v ? '#0e2a2a' : '#7d9391',
                    }}>
                    {v}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Results({ report }: { report: ModelReport }) {
  const best = report.best_model
  const h = report.holdout[best]
  const m = h.confusion_matrix
  const pathTotal = m[2].reduce((s, v) => s + v, 0)
  const pathCaught = m[2][2]
  const top = Math.max(...MODELS.map((k) => report.holdout[k]?.macro_f1 ?? 0))
  return (
    <div className="grid gap-12 lg:grid-cols-[1.15fr_1fr]">
      <div className="min-w-0">
        <p className="max-w-[60ch] text-lg leading-relaxed">
          On {report.split.holdout} records held back from training, {best} agreed with the experts’ label{' '}
          <strong>{pct(h.accuracy, 1)}</strong> of the time, with a macro-F1 of <strong>{h.macro_f1.toFixed(3)}</strong>.
          It labelled <strong>{pathCaught} of the {pathTotal}</strong> Pathological records Pathological.
        </p>
        <div className="mt-6"><Matrix m={m} /></div>
        <p className="mt-3 max-w-[60ch] text-sm text-muted">
          Most mistakes are Suspect records read as Normal, the hardest boundary in this dataset. The ML laboratory lists every one of them.
        </p>
      </div>
      <div>
        <h3 className="text-base font-bold">Macro-F1 of each model on the same held-out records</h3>
        <p className="mt-1 text-sm text-muted">Macro-F1 weighs the three classes equally, so the rare Pathological class counts as much as Normal.</p>
        <ul className="mt-5 space-y-3.5">
          {MODELS.filter((k) => report.holdout[k]).map((k) => {
            const v = report.holdout[k].macro_f1
            return (
              <li key={k} className="grid grid-cols-[7.5rem_1fr_3.5rem] items-center gap-3 text-sm">
                <span className={k === best ? 'font-bold' : 'text-muted'}>{k}</span>
                <div className="h-3 rounded-r bg-hair" aria-hidden>
                  <div className="h-3 rounded-r" style={{ width: `${(v / top) * 100}%`, background: MODEL_COLOR[k] }} />
                </div>
                <span className={`text-right ${k === best ? 'font-bold' : ''}`}>{v.toFixed(3)}</span>
              </li>
            )
          })}
          <li className="grid grid-cols-[7.5rem_1fr_3.5rem] items-center gap-3 text-sm">
            <span className="text-muted">Always “Normal”</span>
            <div className="h-3 rounded-r bg-hair" aria-hidden>
              <div className="h-3 rounded-r bg-faint/50" style={{ width: `${(report.baseline.macro_f1 / top) * 100}%` }} />
            </div>
            <span className="text-right text-muted">{report.baseline.macro_f1.toFixed(3)}</span>
          </li>
        </ul>
        <p className="mt-4 text-sm text-muted">
          A model that always answers Normal is right {pct(report.baseline.accuracy)} of the time and never finds a Pathological record, which is why accuracy alone is not the headline.
        </p>
      </div>
    </div>
  )
}

const PAGES = [
  { to: '/assess', icon: ClipboardPlus, title: 'New assessment', body: 'Enter the 21 values, load a held-out record, or upload a CSV of many.' },
  { to: '/results', icon: BarChart3, title: 'Prediction results', body: 'Class, confidence for each class, review priority and where each value sits.' },
  { to: '/explain', icon: Sparkles, title: 'Explainable AI', body: 'Which measurements drive the model overall and for a single record.' },
  { to: '/analytics', icon: Activity, title: 'CTG analytics', body: 'How each measurement is distributed across the three classes.' },
  { to: '/lab', icon: FlaskConical, title: 'ML laboratory', body: 'Cross-validation, tuning, class balancing, calibration and every error.' },
  { to: '/history', icon: FileClock, title: 'History and reports', body: 'Search past assessments, export CSV and print a one-page report.' },
]

export default function Landing() {
  const { data: report } = useApi(api.models)

  return (
    <div className="min-h-screen bg-paper">
      <header className="mx-auto flex max-w-[1180px] items-center justify-between px-5 py-5 sm:px-8">
        <div className="flex items-center gap-2.5">
          <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden>
            <rect width="32" height="32" rx="8" fill="#0f766e" />
            <path d="M5 17h5l2.5-6 4 12 3-9 2 3H27" fill="none" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span className="text-[17px] font-bold">FetalGuard AI</span>
        </div>
        <Link to="/overview" className="rounded-lg px-3 py-2 text-sm font-bold text-teal-700 hover:bg-teal-50">Open the dashboard</Link>
      </header>

      <main>
        <section className="mx-auto max-w-[1180px] px-5 pt-10 sm:px-8 sm:pt-16">
          <h1 className="max-w-[20ch] text-[40px] leading-[1.05] font-bold tracking-[-0.02em] sm:text-[62px]">
            Reading fetal heart traces with machine learning
          </h1>
          <p className="mt-6 max-w-[58ch] text-lg leading-relaxed text-muted">
            FetalGuard AI classifies a cardiotocography (CTG) record as Normal, Suspect or Pathological from 21 measurements,
            explains which ones decided it, and flags the records a clinician should look at first.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to="/assess" className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-3 font-bold text-white hover:bg-teal-700">
              <ClipboardPlus size={18} aria-hidden /> Try an assessment
            </Link>
            <Link to="/overview" className="inline-flex items-center gap-2 rounded-lg border border-rule px-5 py-3 font-bold text-ink hover:border-teal-200 hover:bg-teal-50">
              <LayoutDashboard size={18} aria-hidden /> Open the dashboard
            </Link>
          </div>
          <HeroTrace />
        </section>

        <section className="mx-auto mt-28 max-w-[1180px] px-5 sm:px-8" aria-labelledby="how">
          <h2 id="how" className="text-[28px] font-bold tracking-[-0.01em] sm:text-[34px]">How a record is read</h2>
          <ol className="mt-8 grid gap-x-10 gap-y-8 border-t border-rule pt-8 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((s, i) => (
              <li key={s.title}>
                <div className="flex items-baseline gap-3">
                  <span className="text-[15px] font-bold text-teal-600">{i + 1}</span>
                  <h3 className="text-lg font-bold">{s.title}</h3>
                </div>
                <p className="mt-2 text-[15px] leading-relaxed text-muted">{s.body}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="mt-28 bg-page py-20" aria-labelledby="results">
          <div className="mx-auto max-w-[1180px] px-5 sm:px-8">
            <h2 id="results" className="text-[28px] font-bold tracking-[-0.01em] sm:text-[34px]">How it did on records it never saw</h2>
            <div className="mt-8">
              {report ? <Results report={report} /> : <p className="text-muted">Loading the evaluation results.</p>}
            </div>
          </div>
        </section>

        <section className="mx-auto mt-24 max-w-[1180px] px-5 sm:px-8" aria-labelledby="inside">
          <h2 id="inside" className="text-[28px] font-bold tracking-[-0.01em] sm:text-[34px]">What’s in the dashboard</h2>
          <ul className="mt-8 grid border-t border-rule sm:grid-cols-2 lg:grid-cols-3">
            {PAGES.map(({ to, icon: Icon, title, body }) => (
              <li key={to} className="border-b border-rule">
                <Link to={to} className="group flex gap-4 py-6 pr-6">
                  <Icon size={22} className="mt-0.5 shrink-0 text-teal-600" aria-hidden />
                  <span>
                    <span className="block font-bold text-ink group-hover:text-teal-700 group-hover:underline">{title}</span>
                    <span className="mt-1 block text-[15px] leading-relaxed text-muted">{body}</span>
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </section>

        <section className="mx-auto mt-24 max-w-[1180px] px-5 sm:px-8" aria-labelledby="about">
          <div className="grid gap-10 lg:grid-cols-[1fr_1fr]">
            <div>
              <h2 id="about" className="text-[22px] font-bold">The data</h2>
              <p className="mt-3 max-w-[60ch] leading-relaxed text-muted">
                2,126 CTG records from the UCI Cardiotocography dataset, each labelled by expert obstetricians. After removing duplicates,
                2,113 remain: 1,690 for training and 423 held back for the final test. Normal records outnumber Pathological ones nine to one,
                so every model was tuned for macro-F1 rather than accuracy.
              </p>
            </div>
            <div className="rounded-xl border-l-4 border-suspect bg-suspect-bg/60 p-6">
              <h2 className="text-[22px] font-bold">Not for clinical use</h2>
              <p className="mt-3 max-w-[60ch] leading-relaxed text-ink">
                FetalGuard AI is an educational machine learning project. It has not been validated on patients and must not be used
                to make decisions about a pregnancy. Interpreting a CTG is a clinician’s job.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="mx-auto mt-24 flex max-w-[1180px] flex-wrap items-center justify-between gap-4 border-t border-rule px-5 py-8 text-sm text-muted sm:px-8">
        <span>FetalGuard AI, a machine learning term project.</span>
        <span className="flex flex-wrap gap-x-5 gap-y-1">
          <Link to="/overview" className="hover:text-teal-700 hover:underline">Dashboard</Link>
          <Link to="/lab" className="hover:text-teal-700 hover:underline">ML laboratory</Link>
          <a href="https://archive.ics.uci.edu/dataset/193/cardiotocography" className="hover:text-teal-700 hover:underline">UCI dataset</a>
          <a href="https://github.com/abdu11ah11-code/FetalGuard-AI" className="hover:text-teal-700 hover:underline">Source code</a>
        </span>
      </footer>
    </div>
  )
}

