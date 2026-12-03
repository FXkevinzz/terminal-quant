import { useCallback, useEffect, useRef, useState } from 'react'

type StrategyKey = 'pairs_trading' | 'seasonality' | 'globex' | 'breakout' | 'order_flow'
type SignalDirection = 'long' | 'short' | 'alert'

interface StrategySignal {
  strategy: StrategyKey
  direction: SignalDirection
  title: string
  message: string
  symbol?: string
  updated_at?: string
}

interface SignalsResponse {
  signals: StrategySignal[]
  market_data_error?: string | null
}

interface LiveQuoteResponse {
  connected: boolean
  status: string
  symbol: string
  last: number | null
  best_bid: number | null
  best_ask: number | null
  checked_at: string
  error: { code: string; message: string } | null
}

const strategyLabels: Record<StrategyKey, string> = {
  pairs_trading: 'Pairs Trading',
  seasonality: 'Estacionalidad',
  globex: 'Globex',
  breakout: 'Breakouts',
  order_flow: 'ATAS / Order Flow',
}

const directionStyles: Record<
  SignalDirection,
  { label: string; className: string }
> = {
  long: {
    label: 'LONG',
    className: 'border-emerald-800 bg-emerald-950/50 text-emerald-300',
  },
  short: {
    label: 'SHORT',
    className: 'border-rose-800 bg-rose-950/50 text-rose-300',
  },
  alert: {
    label: 'ALERTA',
    className: 'border-amber-700 bg-amber-950/50 text-amber-200',
  },
}

function isStrategySignal(value: unknown): value is StrategySignal {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  return (
    (record.strategy === 'pairs_trading' ||
      record.strategy === 'seasonality' ||
      record.strategy === 'globex' ||
      record.strategy === 'breakout' ||
      record.strategy === 'order_flow') &&
    (record.direction === 'long' ||
      record.direction === 'short' ||
      record.direction === 'alert') &&
    typeof record.title === 'string' &&
    typeof record.message === 'string' &&
    (record.symbol === undefined || typeof record.symbol === 'string') &&
    (record.updated_at === undefined || typeof record.updated_at === 'string')
  )
}

function isSignalsResponse(value: unknown): value is SignalsResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  return (
    Array.isArray(record.signals) &&
    record.signals.every(isStrategySignal) &&
    (record.market_data_error === undefined ||
      record.market_data_error === null ||
      typeof record.market_data_error === 'string')
  )
}

function isLiveQuoteResponse(value: unknown): value is LiveQuoteResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  const isPrice = (price: unknown) =>
    price === null || (typeof price === 'number' && Number.isFinite(price))
  const error = record.error
  return (
    typeof record.connected === 'boolean' &&
    typeof record.status === 'string' &&
    typeof record.symbol === 'string' &&
    isPrice(record.last) &&
    isPrice(record.best_bid) &&
    isPrice(record.best_ask) &&
    typeof record.checked_at === 'string' &&
    (error === null ||
      (typeof error === 'object' &&
        error !== null &&
        typeof (error as Record<string, unknown>).code === 'string' &&
        typeof (error as Record<string, unknown>).message === 'string'))
  )
}

function formatUpdatedAt(value?: string) {
  if (!value) {
    return null
  }

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) {
    return value
  }

  return new Intl.DateTimeFormat('es-ES', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  }).format(date)
}

function formatPrice(value: number | null) {
  if (value === null || !Number.isFinite(value)) {
    return '—'
  }
  return new Intl.NumberFormat('es-ES', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value)
}

function SignalSkeleton() {
  return (
    <div
      className="animate-pulse space-y-2"
      role="status"
      aria-label="Cargando señales"
    >
      <span className="block h-3 w-3/4 rounded bg-slate-700" />
      <span className="block h-2.5 w-1/2 rounded bg-slate-800" />
      <span className="block h-2.5 w-full rounded bg-slate-800" />
      <span className="block h-2.5 w-5/6 rounded bg-slate-800" />
    </div>
  )
}

function QuantSignalsWidget() {
  const [signals, setSignals] = useState<StrategySignal[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [lastUpdated, setLastUpdated] = useState<string | null>(null)
  const [marketDataError, setMarketDataError] = useState<string | null>(null)
  const [liveQuote, setLiveQuote] = useState<LiveQuoteResponse | null>(null)
  const [liveQuoteError, setLiveQuoteError] = useState<string | null>(null)
  const hasAttempted = useRef(false)
  const activeRequest = useRef<AbortController | null>(null)
  const activeLiveRequest = useRef<AbortController | null>(null)

  const loadSignals = useCallback(async () => {
    activeRequest.current?.abort()
    const controller = new AbortController()
    activeRequest.current = controller
    if (hasAttempted.current) {
      setRefreshing(true)
    }

    try {
      const response = await fetch('/api/strategies/signals', {
        signal: controller.signal,
      })
      if (!response.ok) {
        throw new Error(`Error al cargar señales (${response.status})`)
      }

      const payload: unknown = await response.json()
      if (!isSignalsResponse(payload)) {
        throw new Error('La API devolvió señales con un formato inválido')
      }

      setSignals(payload.signals)
      setMarketDataError(payload.market_data_error ?? null)
      setError(null)
      setLastUpdated(new Date().toISOString())
    } catch (requestError) {
      if (controller.signal.aborted) {
        return
      }
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'No se pudieron cargar las señales',
      )
    } finally {
      if (!controller.signal.aborted) {
        hasAttempted.current = true
        setLoading(false)
        setRefreshing(false)
      }
    }
  }, [])

  const loadLiveQuote = useCallback(async () => {
    activeLiveRequest.current?.abort()
    const controller = new AbortController()
    activeLiveRequest.current = controller

    try {
      const response = await fetch('/api/atas/live?symbol=ES', {
        signal: controller.signal,
      })
      if (!response.ok) {
        throw new Error(`Error al cargar cotización (${response.status})`)
      }

      const payload: unknown = await response.json()
      if (!isLiveQuoteResponse(payload)) {
        throw new Error('La API devolvió una cotización con formato inválido')
      }
      if (!payload.connected) {
        setLiveQuote(null)
        setLiveQuoteError(
          payload.error?.message ?? 'Cotización ATAS no disponible',
        )
        return
      }

      setLiveQuote(payload)
      setLiveQuoteError(null)
    } catch (requestError) {
      if (controller.signal.aborted) {
        return
      }
      setLiveQuote(null)
      setLiveQuoteError(
        requestError instanceof Error
          ? requestError.message
          : 'No se pudo cargar la cotización',
      )
    }
  }, [])

  useEffect(() => {
    const initialRequestId = window.setTimeout(() => {
      void loadSignals()
      void loadLiveQuote()
    }, 0)

    const signalsIntervalId = window.setInterval(
      () => void loadSignals(),
      30_000,
    )
    const quoteIntervalId = window.setInterval(
      () => void loadLiveQuote(),
      5_000,
    )
    return () => {
      window.clearTimeout(initialRequestId)
      window.clearInterval(signalsIntervalId)
      window.clearInterval(quoteIntervalId)
      activeRequest.current?.abort()
      activeLiveRequest.current?.abort()
    }
  }, [loadLiveQuote, loadSignals])

  return (
    <section
      aria-labelledby="quant-signals-title"
      className="rounded-xl border border-slate-800 bg-[#0b0e14] p-4 shadow-lg shadow-black/10"
    >
      <header className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="quant-signals-title"
            className="text-sm font-bold uppercase tracking-wide text-slate-100"
          >
            Señales Quant
            <span className="ml-2 font-mono text-cyan-300">
              {liveQuote
                ? `${liveQuote.symbol} ${formatPrice(liveQuote.last)}`
                : 'ES —'}
            </span>
          </h2>
          <p
            className={`mt-1 text-xs ${marketDataError ? 'text-amber-300' : 'text-slate-400'}`}
            title={marketDataError ?? undefined}
          >
            {marketDataError
              ? `ATAS: ${marketDataError}`
              : liveQuoteError
                ? `Precio en vivo no disponible · señales cada 30 segundos`
                : 'Precio en vivo cada 5 segundos · señales cada 30 segundos'}
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-[10px] text-slate-500">
            {lastUpdated
              ? `Actualizado ${formatUpdatedAt(lastUpdated)}`
              : loading
                ? 'Conectando…'
                : 'Sin actualización'}
          </span>
          <button
            type="button"
            onClick={() => void loadSignals()}
            disabled={loading || refreshing}
            className="rounded border border-slate-700 px-2.5 py-1 text-[10px] font-semibold text-slate-300 transition hover:border-cyan-700 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {refreshing ? 'Actualizando…' : '↻ Actualizar'}
          </button>
        </div>
      </header>

      {error && (
        <p
          className="mb-3 rounded-lg border border-rose-900 bg-rose-950/40 px-3 py-2 text-xs text-rose-200"
          role="alert"
        >
          {error}
        </p>
      )}
      {liveQuoteError && (
        <p
          className="mb-3 rounded-lg border border-amber-900 bg-amber-950/30 px-3 py-2 text-xs text-amber-200"
          role="status"
        >
          {liveQuoteError}
        </p>
      )}

      <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-5">
        {(Object.keys(strategyLabels) as StrategyKey[]).map((strategy) => {
          const strategySignals = signals.filter((signal) => signal.strategy === strategy)
          return (
            <article
              key={strategy}
              className="min-w-0 rounded-lg border border-slate-800 bg-[#111823] p-3"
            >
              <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-300">
                {strategyLabels[strategy]}
              </h3>
              {loading ? (
                <SignalSkeleton />
              ) : strategySignals.length ? (
                <ul className="space-y-2">
                  {strategySignals.map((signal, index) => {
                    const direction = directionStyles[signal.direction]
                    return (
                      <li
                        key={`${signal.strategy}-${signal.symbol ?? 'market'}-${signal.updated_at ?? index}-${index}`}
                        className="rounded-md border border-slate-800 bg-[#0b0e14] p-2"
                      >
                        <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                          <span className="truncate text-xs font-semibold text-slate-100">
                            {signal.title}
                          </span>
                          <span
                            className={`shrink-0 rounded border px-1.5 py-0.5 text-[9px] font-bold tracking-wide ${direction.className}`}
                          >
                            {direction.label}
                          </span>
                        </div>
                        {signal.symbol && (
                          <p className="mb-1 font-mono text-[10px] text-cyan-300">
                            {signal.symbol}
                          </p>
                        )}
                        <p className="break-words text-[11px] leading-relaxed text-slate-400">
                          {signal.message}
                        </p>
                        {signal.updated_at && (
                          <p className="mt-2 font-mono text-[9px] text-slate-600">
                            {formatUpdatedAt(signal.updated_at)}
                          </p>
                        )}
                      </li>
                    )
                  })}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">
                  {error ? 'Datos no disponibles' : 'Sin señal activa'}
                </p>
              )}
            </article>
          )
        })}
      </div>
    </section>
  )
}

export default QuantSignalsWidget
