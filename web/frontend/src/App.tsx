import ScorecardWidget from './components/ScorecardWidget'
import WhatIfSliders from './components/WhatIfSliders'
import QuantChatWidget from './components/QuantChatWidget'

function App() {
  return (
    <main className="min-h-screen bg-[#0b0e14] px-4 py-10 text-slate-100 sm:px-8">
      <div className="mx-auto max-w-6xl">
        <header className="mb-8 border-b border-slate-800 pb-6">
          <p className="text-xs font-semibold uppercase tracking-[0.24em] text-cyan-400">
            Terminal Macro-Cuantitativa
          </p>
          <h1 className="mt-3 text-3xl font-semibold tracking-tight text-white">
            Diario, scorecard y análisis interactivo
          </h1>
          <p className="mt-2 text-sm text-slate-400">
            Rendimiento y calibración de las operaciones registradas.
          </p>
        </header>
        <WhatIfSliders />
        <QuantChatWidget />
        <ScorecardWidget />
      </div>
    </main>
  )
}

export default App
