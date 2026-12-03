import { useEffect, useState } from 'react'

interface HistoricalLevels {
  spot: number | null
  put_wall: number | null
  call_wall: number | null
  gamma_flip: number | null
  as_of: string | null
}

interface OrderFlowBias {
  status: string
  label: string
  direction: 'bullish' | 'bearish' | null
  cvd: number | null
  bid_size: number | null
  ask_size: number | null
}

interface GlobalSummary {
  status: 'green' | 'red' | 'yellow'
  label: string
  summary: string
  checked_at: string | null
  sources: {
    cboe: {
      max_pain: number | null
      expiry: string | null
      available: boolean
    }
    duckdb: {
      levels: HistoricalLevels | null
      available: boolean
    }
    atas: {
      connected: boolean
      bias: OrderFlowBias
      available: boolean
    }
  }
  warnings: string[]
}

function isFiniteNumberOrNull(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value))
}

function isGlobalSummary(value: unknown): value is GlobalSummary {
  if (typeof value !== 'object' || value === null) return false
  const record = value as Record<string, unknown>
  const sources = record.sources
  if (typeof sources !== 'object' || sources === null) return false
  const sourceRecords = sources as Record<string, unknown>
  const cboe = sourceRecords.cboe
  const duckdb = sourceRecords.duckdb
  const atas = sourceRecords.atas
  if (
    typeof cboe !== 'object' ||
    cboe === null ||
    typeof duckdb !== 'object' ||
    duckdb === null ||
    typeof atas !== 'object' ||
    atas === null
  ) {
    return false
  }

  const cboeRecord = cboe as Record<string, unknown>
  const duckdbRecord = duckdb as Record<string, unknown>
  const atasRecord = atas as Record<string, unknown>
  const bias = atasRecord.bias
  if (typeof bias !== 'object' || bias === null) return false
  const biasRecord = bias as Record<string, unknown>
  const levels = duckdbRecord.levels
  const validLevels =
    levels === null ||
    (typeof levels === 'object' &&
      levels !== null &&
      isFiniteNumberOrNull((levels as Record<string, unknown>).spot) &&
      isFiniteNumberOrNull((levels as Record<string, unknown>).put_wall) &&
      isFiniteNumberOrNull((levels as Record<string, unknown>).call_wall) &&
      isFiniteNumberOrNull((levels as Record<string, unknown>).gamma_flip) &&
      ((levels as Record<string, unknown>).as_of === null ||
        typeof (levels as Record<string, unknown>).as_of === 'string'))

  return (
    (record.status === 'green' || record.status === 'red' || record.status === 'yellow') &&
    typeof record.label === 'string' &&
    typeof record.summary === 'string' &&
    (record.checked_at === null || typeof record.checked_at === 'string') &&
    isFiniteNumberOrNull(cboeRecord.max_pain) &&
    (cboeRecord.expiry === null || typeof cboeRecord.expiry === 'string') &&
    typeof cboeRecord.available === 'boolean' &&
    typeof duckdbRecord.available === 'boolean' &&
    validLevels &&
    typeof atasRecord.connected === 'boolean' &&
    typeof biasRecord.status === 'string' &&
    typeof biasRecord.label === 'string' &&
    (biasRecord.direction === null ||
      biasRecord.direction === 'bullish' ||
      biasRecord.direction === 'bearish') &&
    isFiniteNumberOrNull(biasRecord.cvd) &&
    isFiniteNumberOrNull(biasRecord.bid_size) &&
    isFiniteNumberOrNull(biasRecord.ask_size) &&
    typeof atasRecord.available === 'boolean' &&
    Array.isArray(record.warnings) &&
    record.warnings.every((warning) => typeof warning === 'string')
  )
}

function formatPrice(value: number | null | undefined) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return new Intl.NumberFormat('es-ES', {
    maximumFractionDigits: 2,
  }).format(value)
}

function GlobalSummarySkeleton() {
  return (
    <div className="animate-pulse space-y-3 rounded-xl border border-slate-800 bg-[#0b0e14] p-4">
      <div className="h-4 w-1/3 rounded bg-slate-700" />
      <div className="h-3 w-2/3 rounded bg-slate-800" />
      <div className="grid gap-3 md:grid-cols-3">
        <div className="h-16 rounded bg-slate-800" />
        <div className="h-16 rounded bg-slate-800" />
        <div className="h-16 rounded bg-slate-800" />
      </div>
    </div>
  )
}

const statusStyles: Record<GlobalSummary['status'], string> = {
  green: 'border-emerald-800 bg-emerald-950/40 text-emerald-200',
  red: 'border-rose-800 bg-rose-950/40 text-rose-200',
  yellow: 'border-amber-800 bg-amber-950/30 text-amber-200',
}

function GlobalSummaryWidget() {
  const [summary, setSummary] = useState<GlobalSummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    let requestPending = false

    async function loadSummary() {
      if (requestPending) return
      requestPending = true
      try {
        const response = await fetch('/api/summary/global', {
          signal: controller.signal,
        })
        if (!response.ok) {
          throw new Error(`Error al cargar confluencia (${response.status})`)
        }
        const payload: unknown = await response.json()
        if (!isGlobalSummary(payload)) {
          throw new Error('La API devolvió un resumen global con formato inválido')
        }
        if (active) {
          setSummary(payload)
          setError(null)
        }
      } catch (requestError) {
        if (controller.signal.aborted) return
        if (active) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : 'No se pudo cargar el resumen global',
          )
        }
      } finally {
        requestPending = false
        if (active) setLoading(false)
      }
    }

    void loadSummary()
    const intervalId = window.setInterval(() => void loadSummary(), 30_000)
    return () => {
      active = false
      controller.abort()
      window.clearInterval(intervalId)
    }
  }, [])

  if (loading && !summary) return <GlobalSummarySkeleton />

  const levels = summary?.sources.duckdb.levels
  const atasBias = summary?.sources.atas.bias

  return (
    <section
      aria-labelledby="global-summary-title"
      className="rounded-xl border border-slate-800 bg-[#0b0e14] p-4 shadow-lg shadow-black/10"
    >
      <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2
            id="global-summary-title"
            className="text-sm font-bold uppercase tracking-wide text-slate-100"
          >
            Resumen Global
          </h2>
          <p className="mt-1 text-[11px] text-slate-400">
            CBOE · niveles históricos DuckDB · order flow ATAS
          </p>
        </div>
        {summary && (
          <span
            className={`rounded border px-2.5 py-1 text-[10px] font-bold tracking-wide ${statusStyles[summary.status]}`}
          >
            {summary.label}
          </span>
        )}
      </header>

      {error && (
        <p
          className="mb-3 rounded-lg border border-amber-900 bg-amber-950/30 px-3 py-2 text-xs text-amber-200"
          role="status"
        >
          {error}
        </p>
      )}

      <p className="mb-3 text-xs leading-relaxed text-slate-300">
        {summary?.summary ?? 'Esperando la primera lectura de las fuentes.'}
      </p>

      <div className="grid gap-2 md:grid-cols-3">
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-3">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            CBOE · Max Pain
          </h3>
          <p className="mt-2 font-mono text-lg font-semibold text-slate-100">
            {formatPrice(summary?.sources.cboe.max_pain)}
          </p>
          <p className="text-[10px] text-slate-500">
            {summary?.sources.cboe.expiry ?? 'Sin vencimiento disponible'}
          </p>
        </article>
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-3">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            DuckDB · Snapshot SPX
          </h3>
          <p className="mt-2 text-[11px] text-slate-300">
            Spot {formatPrice(levels?.spot)} · Put Wall {formatPrice(levels?.put_wall)}
          </p>
          <p className="mt-1 text-[10px] text-slate-500">
            {levels?.as_of ?? 'Niveles históricos no disponibles'}
          </p>
        </article>
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-3">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            ATAS · Sesgo ES
          </h3>
          <p className="mt-2 text-sm font-semibold text-slate-100">
            {atasBias?.label ?? 'Datos no disponibles'}
          </p>
          <p className="mt-1 text-[10px] text-slate-400">
            CVD {atasBias?.cvd == null ? '—' : formatPrice(atasBias.cvd)} · DOM bid/ask{' '}
            {formatPrice(atasBias?.bid_size)} / {formatPrice(atasBias?.ask_size)}
          </p>
        </article>
      </div>

      {summary?.warnings.length ? (
        <ul className="mt-3 space-y-1 text-[10px] text-amber-300" role="status">
          {summary.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      ) : null}
    </section>
  )
}

export default GlobalSummaryWidget
