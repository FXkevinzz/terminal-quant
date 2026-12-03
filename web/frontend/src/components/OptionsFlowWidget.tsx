import { useEffect, useState } from 'react'

interface OptionsFlowResponse {
  symbol: string
  expiry: string
  max_pain: number
  call_open_interest: number
  put_open_interest: number
  strike_count: number
  contract_count: number
  fetched_at: string
  source_timestamp: string | null
  source: string
}

function isOptionsFlowResponse(value: unknown): value is OptionsFlowResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const record = value as Record<string, unknown>
  return (
    record.symbol === 'SPX' &&
    typeof record.expiry === 'string' &&
    typeof record.max_pain === 'number' &&
    Number.isFinite(record.max_pain) &&
    Number.isInteger(record.call_open_interest) &&
    Number.isInteger(record.put_open_interest) &&
    Number.isInteger(record.strike_count) &&
    Number.isInteger(record.contract_count) &&
    typeof record.fetched_at === 'string' &&
    (record.source_timestamp === null ||
      typeof record.source_timestamp === 'string') &&
    typeof record.source === 'string'
  )
}

function formatInteger(value: number) {
  return new Intl.NumberFormat('es-ES').format(value)
}

function OptionsFlowWidget() {
  const [data, setData] = useState<OptionsFlowResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    async function loadOptionsFlow() {
      setLoading(true)
      setError(null)
      try {
        const refreshQuery = refreshKey > 0 ? '?refresh=true' : ''
        const response = await fetch(`/api/options-flow${refreshQuery}`, {
          signal: controller.signal,
        })
        if (!response.ok) {
          throw new Error(`Error al cargar opciones Cboe (${response.status})`)
        }
        const payload: unknown = await response.json()
        if (!isOptionsFlowResponse(payload)) {
          throw new Error('La API devolvió datos de opciones con formato inválido')
        }
        setData(payload)
      } catch (fetchError) {
        if (controller.signal.aborted) {
          return
        }
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : 'No se pudieron cargar los datos de opciones',
        )
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    void loadOptionsFlow()
    return () => controller.abort()
  }, [refreshKey])

  return (
    <section aria-labelledby="options-flow-title">
      <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2
              id="options-flow-title"
              className="text-sm font-bold uppercase tracking-wide text-white"
            >
              Open Interest · SPX
            </h2>
            <span className="rounded border border-amber-800 bg-amber-950/40 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
              Retrasado
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Cboe · Max Pain calculado por vencimiento
          </p>
        </div>
        <button
          type="button"
          onClick={() => setRefreshKey((key) => key + 1)}
          disabled={loading}
          className="rounded border border-slate-700 px-3 py-1.5 text-xs text-slate-300 transition hover:border-cyan-700 hover:text-white disabled:opacity-50"
        >
          Actualizar
        </button>
      </header>

      {error && (
        <p
          className="mb-3 rounded border border-rose-900 bg-rose-950/40 p-3 text-xs text-rose-200"
          role="alert"
        >
          {error}
        </p>
      )}
      {loading && !data && (
        <p className="text-xs text-slate-400" role="status">
          Cargando cadena retrasada...
        </p>
      )}
      {!loading && !error && !data && (
        <p className="text-xs text-slate-400">Sin datos disponibles.</p>
      )}
      {data && (
        <>
          <div className="grid gap-3 sm:grid-cols-3">
            <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
              <h3 className="text-xs text-slate-400">Max Pain · {data.expiry}</h3>
              <p className="mt-2 text-xl font-bold text-purple-300">
                {data.max_pain.toLocaleString('es-ES')}
              </p>
            </article>
            <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
              <h3 className="text-xs text-slate-400">OI Calls</h3>
              <p className="mt-2 text-xl font-bold text-emerald-300">
                {formatInteger(data.call_open_interest)}
              </p>
            </article>
            <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
              <h3 className="text-xs text-slate-400">OI Puts</h3>
              <p className="mt-2 text-xl font-bold text-rose-300">
                {formatInteger(data.put_open_interest)}
              </p>
            </article>
          </div>
          <p className="mt-3 text-[10px] text-slate-500">
            {formatInteger(data.contract_count)} contratos ·{' '}
            {formatInteger(data.strike_count)} strikes · fuente:{' '}
            {data.source_timestamp ?? 'sin timestamp'} · consulta:{' '}
            {new Date(data.fetched_at).toLocaleString('es-ES')}
          </p>
        </>
      )}
    </section>
  )
}

export default OptionsFlowWidget
