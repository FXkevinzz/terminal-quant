import { useCallback, useEffect, useState } from 'react'

interface IndicatorResult {
  indicator_id: string
  values: unknown
}

interface XRayResponse {
  symbol: string
  indicators: Record<string, IndicatorResult>
  indicator_errors: Record<string, string>
  trades: unknown
  trades_error: string | null
  large_trades_filter_applied: boolean
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isIndicatorResult(value: unknown): value is IndicatorResult {
  return (
    isRecord(value) &&
    typeof value.indicator_id === 'string' &&
    'values' in value
  )
}

function isXRayResponse(value: unknown): value is XRayResponse {
  return (
    isRecord(value) &&
    typeof value.symbol === 'string' &&
    isRecord(value.indicators) &&
    Object.values(value.indicators).every(isIndicatorResult) &&
    isRecord(value.indicator_errors) &&
    Object.values(value.indicator_errors).every(
      (error) => typeof error === 'string',
    ) &&
    (value.trades_error === null || typeof value.trades_error === 'string') &&
    typeof value.large_trades_filter_applied === 'boolean' &&
    'trades' in value
  )
}

function normalizedKey(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '')
}

function findField(value: unknown, names: string[]): unknown {
  if (Array.isArray(value)) {
    for (const item of value) {
      const found = findField(item, names)
      if (found !== undefined) {
        return found
      }
    }
    return undefined
  }
  if (!isRecord(value)) {
    return undefined
  }

  const expected = new Set(names.map(normalizedKey))
  for (const [key, nested] of Object.entries(value)) {
    if (expected.has(normalizedKey(key))) {
      return nested
    }
  }
  for (const nested of Object.values(value)) {
    const found = findField(nested, names)
    if (found !== undefined) {
      return found
    }
  }
  return undefined
}

function displayValue(value: unknown): string {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return new Intl.NumberFormat('es-ES', {
      maximumFractionDigits: 2,
    }).format(value)
  }
  if (typeof value === 'string' && value.trim()) {
    return value
  }
  if (isRecord(value) || Array.isArray(value)) {
    return JSON.stringify(value)
  }
  return 'No disponible'
}

function hedgePressureValue(value: unknown) {
  const pressure = findField(value, [
    'hedgePressure',
    'pressure',
    'value',
    'current',
    'latest',
  ])
  const raw = pressure ?? value
  if (typeof raw !== 'number' || !Number.isFinite(raw)) {
    return { text: displayValue(raw), direction: null }
  }
  return {
    text: `${raw > 0 ? '+' : ''}${displayValue(raw)}`,
    direction: raw > 0 ? 'Bullish' : raw < 0 ? 'Bearish' : 'Neutral',
  }
}

function expectedMoveValue(value: unknown) {
  const low = findField(value, [
    'low',
    'lower',
    'lowerBound',
    'moveLow',
    'expectedLow',
    'from',
  ])
  const high = findField(value, [
    'high',
    'upper',
    'upperBound',
    'moveHigh',
    'expectedHigh',
    'to',
  ])
  if (low !== undefined && high !== undefined) {
    return `${displayValue(low)} - ${displayValue(high)}`
  }
  const expectedMove = findField(value, [
    'expectedMove',
    'expected_move',
    'move',
    'range',
    'value',
    'current',
    'latest',
  ])
  return displayValue(expectedMove ?? value)
}

function tradesList(value: unknown): unknown[] {
  if (Array.isArray(value)) {
    return value
  }
  const rows = findField(value, ['trades', 'items', 'executions', 'results'])
  return Array.isArray(rows) ? rows : value === null ? [] : [value]
}

function tradeSummary(value: unknown): string {
  if (!isRecord(value)) {
    return displayValue(value)
  }
  const parts = [
    findField(value, ['side', 'aggressor']),
    findField(value, ['size', 'volume', 'quantity', 'qty']),
    findField(value, ['price', 'tradePrice']),
  ]
    .filter((part) => part !== undefined && part !== null)
    .map(displayValue)
  return parts.length ? parts.join(' · ') : displayValue(value)
}

function XRayWidget() {
  const [symbol, setSymbol] = useState<'ES' | 'NQ'>('ES')
  const [data, setData] = useState<XRayResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshKey, setRefreshKey] = useState(0)

  const loadXRay = useCallback(async (signal: AbortSignal) => {
    try {
      const response = await fetch(
        `/api/atas/xray?symbol=${encodeURIComponent(symbol)}`,
        { signal },
      )
      if (!response.ok) {
        const detail: unknown = await response.json().catch(() => null)
        const message =
          isRecord(detail) && typeof detail.detail === 'string'
            ? detail.detail
            : `Error al cargar ATAS X-Ray (${response.status})`
        throw new Error(message)
      }
      const payload: unknown = await response.json()
      if (!isXRayResponse(payload)) {
        throw new Error('La API devolvió datos X-Ray con formato inválido')
      }
      setError(null)
      setData(payload)
    } catch (requestError) {
      if (signal.aborted) {
        return
      }
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'No se pudieron cargar los datos X-Ray',
      )
      setData(null)
    } finally {
      if (!signal.aborted) {
        setLoading(false)
      }
    }
  }, [symbol])

  useEffect(() => {
    const controller = new AbortController()
    const requestId = window.setTimeout(
      () => void loadXRay(controller.signal),
      0,
    )
    return () => {
      window.clearTimeout(requestId)
      controller.abort()
    }
  }, [loadXRay, refreshKey])

  const indicatorValue = (key: string) => data?.indicators[key]?.values
  const indicatorError = (key: string) => data?.indicator_errors[key]
  const hedge = hedgePressureValue(indicatorValue('hedge_pressure'))
  const expectedMove = expectedMoveValue(indicatorValue('expected_move'))
  const volumeProfile = indicatorValue('volume_profile')
  const poc = findField(volumeProfile, ['poc', 'pointOfControl'])
  const vah = findField(volumeProfile, ['vah', 'valueAreaHigh'])
  const val = findField(volumeProfile, ['val', 'valueAreaLow'])
  const trades = tradesList(data?.trades)

  return (
    <section
      aria-labelledby="xray-title"
      className="rounded-xl border border-slate-800 bg-[#0b0e14] p-4 shadow-lg shadow-black/10"
    >
      <header className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="xray-title"
            className="text-sm font-bold uppercase tracking-wide text-white"
          >
            ATAS Options X-Ray
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Indicadores personalizados y ejecuciones del gráfico activo
          </p>
        </div>
        <div className="flex items-center gap-2">
          <label htmlFor="xray-symbol" className="text-xs text-slate-400">
            Símbolo
          </label>
          <select
            id="xray-symbol"
            value={symbol}
            onChange={(event) => {
              const nextSymbol = event.currentTarget.value
              if (
                (nextSymbol === 'ES' || nextSymbol === 'NQ') &&
                nextSymbol !== symbol
              ) {
                setLoading(true)
                setError(null)
                setSymbol(nextSymbol)
              }
            }}
            className="rounded border border-slate-700 bg-[#111823] px-2 py-1 text-xs text-slate-200"
          >
            <option value="ES">ES</option>
            <option value="NQ">NQ</option>
          </select>
          <button
            type="button"
            onClick={() => {
              setLoading(true)
              setError(null)
              setRefreshKey((key) => key + 1)
            }}
            disabled={loading}
            className="rounded border border-slate-700 px-3 py-1.5 text-xs text-slate-300 transition hover:border-cyan-700 hover:text-white disabled:opacity-50"
          >
            Actualizar
          </button>
        </div>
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
          Consultando indicadores ATAS…
        </p>
      )}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
          <h3 className="text-xs text-slate-400">Hedge Pressure</h3>
          <p className="mt-2 break-words text-xl font-bold text-cyan-200">
            {indicatorError('hedge_pressure')
              ? 'No disponible'
              : hedge.text}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {indicatorError('hedge_pressure') ?? hedge.direction ?? ' '}
          </p>
        </article>
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
          <h3 className="text-xs text-slate-400">Expected Move</h3>
          <p className="mt-2 break-words text-xl font-bold text-purple-200">
            {indicatorError('expected_move')
              ? 'No disponible'
              : expectedMove}
          </p>
          {indicatorError('expected_move') && (
            <p className="mt-1 text-xs text-amber-300">
              {indicatorError('expected_move')}
            </p>
          )}
        </article>
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
          <h3 className="text-xs text-slate-400">Volume Profile &amp; TPO</h3>
          <dl className="mt-2 space-y-1 text-sm">
            <div className="flex justify-between gap-2">
              <dt className="text-slate-400">POC</dt>
              <dd className="font-semibold text-amber-200">
                {displayValue(poc)}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-400">VAH</dt>
              <dd className="font-semibold text-emerald-200">
                {displayValue(vah)}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-400">VAL</dt>
              <dd className="font-semibold text-rose-200">
                {displayValue(val)}
              </dd>
            </div>
          </dl>
          {indicatorError('volume_profile') && (
            <p className="mt-2 text-xs text-amber-300">
              {indicatorError('volume_profile')}
            </p>
          )}
        </article>
        <article className="rounded-lg border border-slate-800 bg-[#111823] p-4">
          <h3 className="text-xs text-slate-400">Ejecuciones recientes</h3>
          {data?.trades_error ? (
            <p className="mt-2 text-xs text-amber-300">{data.trades_error}</p>
          ) : trades.length ? (
            <>
              <ul className="mt-2 space-y-1 text-xs text-slate-200">
                {trades.slice(0, 5).map((trade, index) => (
                  <li
                    key={`${index}-${JSON.stringify(trade)}`}
                    className="break-words border-b border-slate-800 pb-1 last:border-0"
                  >
                    {tradeSummary(trade)}
                  </li>
                ))}
              </ul>
              {!data?.large_trades_filter_applied && (
                <p className="mt-2 text-[10px] text-slate-500">
                  El servidor no anunció un filtro de tamaño grande.
                </p>
              )}
            </>
          ) : (
            <p className="mt-2 text-xs text-slate-500">
              {loading ? 'Consultando…' : 'Sin ejecuciones disponibles.'}
            </p>
          )}
        </article>
      </div>
    </section>
  )
}

export default XRayWidget
