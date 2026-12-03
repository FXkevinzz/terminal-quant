import { useEffect, useState } from 'react'

interface MasterLevel {
  level: string
  price: number
  label: string
  side: 'support' | 'resistance' | 'pivot'
  explicit: boolean
}

interface PreMarketScenario {
  id: 'A' | 'B' | 'C'
  name: string
  trigger: string[]
  invalidation: string
  targets: number[]
}

interface PreMarketAnalysisEvent {
  report_id: string
  master_level: MasterLevel
  scenarios: PreMarketScenario[]
}

const scenarioStyles: Record<PreMarketScenario['id'], string> = {
  A: 'border-emerald-900 bg-emerald-950/20',
  B: 'border-amber-900 bg-amber-950/20',
  C: 'border-rose-900 bg-rose-950/20',
}

const scenarioBadges: Record<PreMarketScenario['id'], string> = {
  A: 'bg-emerald-950 text-emerald-300',
  B: 'bg-amber-950 text-amber-200',
  C: 'bg-rose-950 text-rose-300',
}

function isScenario(value: unknown): value is PreMarketScenario {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const record = value as Record<string, unknown>
  return (
    (record.id === 'A' || record.id === 'B' || record.id === 'C') &&
    typeof record.name === 'string' &&
    Array.isArray(record.trigger) &&
    record.trigger.every((item) => typeof item === 'string') &&
    typeof record.invalidation === 'string' &&
    Array.isArray(record.targets) &&
    record.targets.every((item) => typeof item === 'number' && Number.isFinite(item))
  )
}

function isPreMarketAnalysisEvent(value: unknown): value is PreMarketAnalysisEvent {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const record = value as Record<string, unknown>
  const master = record.master_level
  if (typeof master !== 'object' || master === null) {
    return false
  }
  const masterRecord = master as Record<string, unknown>
  return (
    typeof record.report_id === 'string' &&
    typeof masterRecord.level === 'string' &&
    typeof masterRecord.price === 'number' &&
    Number.isFinite(masterRecord.price) &&
    typeof masterRecord.label === 'string' &&
    (masterRecord.side === 'support' ||
      masterRecord.side === 'resistance' ||
      masterRecord.side === 'pivot') &&
    typeof masterRecord.explicit === 'boolean' &&
    Array.isArray(record.scenarios) &&
    record.scenarios.every(isScenario)
  )
}

function formatPrice(value: number) {
  return new Intl.NumberFormat('es-ES', {
    maximumFractionDigits: 2,
  }).format(value)
}

function PreMarketSkeleton() {
  return (
    <div
      className="animate-pulse space-y-4"
      role="status"
      aria-label="Generando análisis pre-market"
    >
      <div className="rounded-lg border border-slate-800 bg-[#111823] p-4">
        <div className="mb-3 h-2.5 w-1/3 rounded bg-slate-700" />
        <div className="h-8 w-1/4 rounded bg-slate-700" />
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        {['A', 'B', 'C'].map((scenario) => (
          <div
            key={scenario}
            className="space-y-3 rounded-lg border border-slate-800 bg-[#111823] p-3"
          >
            <div className="h-3 w-2/3 rounded bg-slate-700" />
            <div className="h-2.5 w-full rounded bg-slate-800" />
            <div className="h-2.5 w-5/6 rounded bg-slate-800" />
            <div className="h-2.5 w-3/4 rounded bg-slate-800" />
          </div>
        ))}
      </div>
    </div>
  )
}

function PreMarketSummaryWidget() {
  const [analysis, setAnalysis] = useState<PreMarketAnalysisEvent | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    function handleGenerating() {
      setLoading(true)
      setError(null)
    }

    function handleGenerated(event: Event) {
      const detail = (event as CustomEvent<unknown>).detail
      setLoading(false)
      if (!isPreMarketAnalysisEvent(detail)) {
        setError('La respuesta del briefing no contiene el Nivel Maestro y los escenarios esperados.')
        return
      }
      setAnalysis(detail)
      setError(null)
    }

    function handleGenerationFailed(event: Event) {
      const detail = (event as CustomEvent<{ message?: unknown }>).detail
      setLoading(false)
      setError(
        typeof detail?.message === 'string'
          ? detail.message
          : 'No se pudo generar el análisis pre-market.',
      )
    }

    window.addEventListener('pre-market-analysis-generating', handleGenerating)
    window.addEventListener('pre-market-analysis-generated', handleGenerated)
    window.addEventListener('pre-market-analysis-failed', handleGenerationFailed)
    return () => {
      window.removeEventListener('pre-market-analysis-generating', handleGenerating)
      window.removeEventListener('pre-market-analysis-generated', handleGenerated)
      window.removeEventListener('pre-market-analysis-failed', handleGenerationFailed)
    }
  }, [])

  return (
    <section
      aria-labelledby="pre-market-summary-title"
      className="rounded-xl border border-slate-800 bg-[#0b0e14] p-4 shadow-lg shadow-black/10"
    >
      <header className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div>
          <h2
            id="pre-market-summary-title"
            className="text-sm font-bold uppercase tracking-wide text-slate-100"
          >
            Nivel Maestro del Día
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Resultado del último análisis generado desde Cargar Niveles.
          </p>
        </div>
        {analysis && (
          <span className="font-mono text-[10px] text-slate-500">
            {analysis.report_id}
          </span>
        )}
      </header>

      {loading ? (
        <PreMarketSkeleton />
      ) : error ? (
        <p
          className="mb-3 rounded-lg border border-rose-900 bg-rose-950/40 px-3 py-2 text-xs text-rose-200"
          role="alert"
        >
          {error}
        </p>
      ) : !analysis ? (
        <p className="rounded-lg border border-dashed border-slate-700 bg-[#111823] p-4 text-sm text-slate-400">
          Genera un análisis en la pestaña «Cargar Niveles» para mostrar aquí el
          Nivel Maestro y los escenarios A/B/C.
        </p>
      ) : (
        <>
          <div className="mb-4 flex flex-wrap items-end justify-between gap-3 rounded-lg border border-cyan-900/70 bg-cyan-950/20 p-4">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-widest text-cyan-300">
                {analysis.master_level.label}
              </p>
              <p className="mt-1 font-mono text-3xl font-bold tracking-tight text-white">
                {formatPrice(analysis.master_level.price)}
              </p>
            </div>
            <div className="flex flex-wrap gap-2 text-[10px]">
              <span className="rounded border border-cyan-900 px-2 py-1 uppercase text-cyan-200">
                {analysis.master_level.side}
              </span>
              <span className="rounded border border-slate-700 px-2 py-1 text-slate-300">
                {analysis.master_level.explicit ? 'Extraído del texto' : 'Estructural más cercano'}
              </span>
            </div>
          </div>

          <div className="grid gap-3 lg:grid-cols-3">
            {analysis.scenarios.map((scenario) => (
              <article
                key={scenario.id}
                className={`rounded-lg border p-3 ${scenarioStyles[scenario.id]}`}
              >
                <header className="mb-3 flex items-center gap-2">
                  <span
                    className={`rounded px-2 py-1 text-[10px] font-bold ${scenarioBadges[scenario.id]}`}
                  >
                    {scenario.id}
                  </span>
                  <h3 className="text-xs font-bold uppercase tracking-wide text-slate-100">
                    {scenario.name}
                  </h3>
                </header>
                <dl className="space-y-2 text-[11px] leading-relaxed">
                  <div>
                    <dt className="text-slate-500">Condición</dt>
                    <dd className="text-slate-200">{scenario.trigger.join(' ')}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Objetivo</dt>
                    <dd className="font-mono text-slate-200">
                      {scenario.targets.length
                        ? scenario.targets.map(formatPrice).join(' → ')
                        : 'No informado'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Invalidación</dt>
                    <dd className="text-slate-200">{scenario.invalidation}</dd>
                  </div>
                </dl>
              </article>
            ))}
          </div>
        </>
      )}
    </section>
  )
}

export default PreMarketSummaryWidget
