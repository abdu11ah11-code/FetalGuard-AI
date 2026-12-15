import {
  Activity, BarChart3, ClipboardPlus, FileClock, FlaskConical, LayoutDashboard, Menu, Sparkles, X,
} from 'lucide-react'
import { createContext, useContext, useState } from 'react'
import { BrowserRouter, Link, MemoryRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { api, IS_STATIC } from './api'
import { ErrorNote, Loading } from './components/ui'
import { useApi } from './lib'
import Analytics from './pages/Analytics'
import Explain from './pages/Explain'
import History from './pages/History'
import Lab from './pages/Lab'
import Landing from './pages/Landing'
import NewAssessment from './pages/NewAssessment'
import OverviewPage from './pages/Overview'
import Results from './pages/Results'
import type { Meta } from './types'

const MetaContext = createContext<Meta | null>(null)
export const useMeta = () => {
  const m = useContext(MetaContext)
  if (!m) throw new Error('Meta not loaded')
  return m
}

const NAV = [
  { to: '/overview', label: 'Overview', icon: LayoutDashboard },
  { to: '/assess', label: 'New assessment', icon: ClipboardPlus },
  { to: '/analytics', label: 'CTG analytics', icon: Activity },
  { to: '/results', label: 'Prediction results', icon: BarChart3 },
  { to: '/lab', label: 'ML laboratory', icon: FlaskConical },
  { to: '/explain', label: 'Explainable AI', icon: Sparkles },
  { to: '/history', label: 'History and reports', icon: FileClock },
]

function Logo() {
  return (
    <Link to="/" className="flex items-center gap-2.5" aria-label="FetalGuard AI home">
      <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden>
        <rect width="32" height="32" rx="8" fill="#0f766e" />
        <path d="M5 17h5l2.5-6 4 12 3-9 2 3H27" fill="none" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <div className="leading-tight">
        <div className="text-[17px] font-bold">FetalGuard AI</div>
        <div className="text-xs text-muted">CTG classification lab</div>
      </div>
    </Link>
  )
}

function Sidebar({ meta, onNavigate }: { meta: Meta; onNavigate?: () => void }) {
  return (
    <div className="flex h-full flex-col gap-6 p-5">
      <Logo />
      <nav aria-label="Main">
        <ul className="space-y-0.5">
          {NAV.map(({ to, label, icon: Icon }) => (
            <li key={to}>
              <NavLink to={to} onClick={onNavigate}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2 text-[15px] transition-colors ${isActive ? 'bg-teal-50 font-bold text-teal-800' : 'text-muted hover:bg-hair hover:text-ink'}`}>
                <Icon size={18} aria-hidden />
                {label}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <div className="mt-auto space-y-3 text-xs text-muted">
        {IS_STATIC && (
          <div className="rounded-lg bg-teal-50 p-3 text-teal-800">
            <div className="font-bold">Online preview</div>
            Model results are precomputed for the 423 held-out records. Run the local app to score any values.
          </div>
        )}
        <div className="rounded-lg border border-rule p-3">
          <div className="font-bold text-ink">Model in use</div>
          <div>{meta.model}, trained {new Date(meta.trained_at).toLocaleDateString()}</div>
        </div>
        <p>{meta.disclaimer}</p>
      </div>
    </div>
  )
}

function Shell() {
  const { data: meta, error, reload } = useApi(api.meta)
  const [open, setOpen] = useState(false)
  const loc = useLocation()

  if (error) return <div className="mx-auto max-w-xl p-10"><ErrorNote message={error} onRetry={reload} /></div>
  if (!meta) return <div className="p-10"><Loading label="Connecting to the FetalGuard API" /></div>

  return (
    <MetaContext.Provider value={meta}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-paper focus:px-3 focus:py-2">Skip to content</a>
      <div className="min-h-screen lg:grid lg:grid-cols-[16.5rem_1fr]">
        <aside className="no-print sticky top-0 hidden h-screen border-r border-rule bg-paper lg:block">
          <Sidebar meta={meta} />
        </aside>
        <header className="no-print sticky top-0 z-30 flex items-center justify-between border-b border-rule bg-paper px-4 py-3 lg:hidden">
          <Logo />
          <button aria-label="Open menu" onClick={() => setOpen(true)} className="rounded-lg p-2 hover:bg-hair"><Menu /></button>
        </header>
        {open && (
          <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Menu">
            <div className="absolute inset-0 bg-ink/30" onClick={() => setOpen(false)} />
            <div className="absolute inset-y-0 left-0 w-72 bg-paper">
              <button aria-label="Close menu" onClick={() => setOpen(false)} className="absolute right-3 top-4 rounded-lg p-2 hover:bg-hair"><X /></button>
              <Sidebar meta={meta} onNavigate={() => setOpen(false)} />
            </div>
          </div>
        )}
        <main id="main" key={loc.pathname} className="mx-auto w-full max-w-[1240px] px-4 py-7 sm:px-8">
          <Routes>
            <Route path="/overview" element={<OverviewPage />} />
            <Route path="/assess" element={<NewAssessment />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/results" element={<Results />} />
            <Route path="/results/:id" element={<Results />} />
            <Route path="/lab" element={<Lab />} />
            <Route path="/explain" element={<Explain />} />
            <Route path="/history" element={<History />} />
            <Route path="*" element={<p>That page doesn't exist. Use the menu to pick a page.</p>} />
          </Routes>
        </main>
      </div>
    </MetaContext.Provider>
  )
}

export default function App() {
  const Router = IS_STATIC ? MemoryRouter : BrowserRouter
  return (
    <Router>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="*" element={<Shell />} />
      </Routes>
    </Router>
  )
}
