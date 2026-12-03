import { useEffect, useState } from 'react'
import type { CandlestickData, UTCTimestamp } from 'lightweight-charts'
import PriceChartWidget, { type PriceChartLevels } from './PriceChartWidget'

interface CandleResponse {
  time: number
  open: number
  high: number
  low: number
  close: number
}

interface PriceChartResponse {
  symbol: string
  interval_seconds: number
  source: string
  bars: CandleResponse[]
}

interface OptionsChainSummary {
  symbol: string
  spot: number
  zero_gamma_dia: number | null
  wall_gamma_dia: {
    call_wall: number | null
    put_wall: number | null
    max_pain?: number | null
  }
}

interface CboeOptionsSummary {
  max_pain: number
  expiry: string
}

interface OptionsChainUpdate {
  symbol: string
  summary: OptionsChainSummary
  optionsFlow: CboeOptionsSummary | null
}

interface PriceChartData {
  symbol: string
  bars: CandlestickData<UTCTimestamp>[]
  levels: PriceChartLevels
  maxPainExpiry: string
  source: string
}

function isPriceChartResponse(
  value: unknown,
  expectedSymbol: string,
): value is PriceChartResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const record = value as Record<string, unknown>
  return (
    record.symbol === expectedSymbol &&
    record.interval_seconds === 900 &&
    record.source === 'atas' &&
    Array.isArray(record.bars) &&
    record.bars.length > 0 &&
    record.bars.every((bar: unknown) => {
      if (typeof bar !== 'object' || bar === null) {
        return false
      }
      const candle = bar as Record<string, unknown>
      return (
        Number.isInteger(candle.time) &&
        ['open', 'high', 'low', 'close'].every(
          (field) =>
            typeof candle[field] === 'number' &&
            Number.isFinite(candle[field]),
        )
      )
    })
  )
}

function isOptionsChainUpdate(value: unknown): value is OptionsChainUpdate {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const record = value as Record<string, unknown>
  const summary = record.summary
  if (
    (record.symbol !== 'ES' && record.symbol !== 'NQ') ||
    typeof summary !== 'object' ||
    summary === null
  ) {
    return false
  }

  const summaryRecord = summary as Record<string, unknown>
  const walls = summaryRecord.wall_gamma_dia
  if (
    summaryRecord.symbol !== record.symbol ||
    typeof summaryRecord.spot !== 'number' ||
    !Number.isFinite(summaryRecord.spot) ||
    (summaryRecord.zero_gamma_dia !== null &&
      (typeof summaryRecord.zero_gamma_dia !== 'number' || !Number.isFinite(summaryRecord.zero_gamma_dia))) ||
    typeof walls !== 'object' ||
    walls === null
  ) {
    return false
  }

  const wallRecord = walls as Record<string, unknown>
  const validWall = (wall: unknown) =>
    wall === null || (typeof wall === 'number' && Number.isFinite(wall))
  const optionsFlow = record.optionsFlow
  const validOptionsFlow =
    optionsFlow === null ||
    (typeof optionsFlow === 'object' &&
      optionsFlow !== null &&
      typeof (optionsFlow as Record<string, unknown>).max_pain === 'number' &&
      Number.isFinite((optionsFlow as Record<string, unknown>).max_pain) &&
      typeof (optionsFlow as Record<string, unknown>).expiry === 'string')

  return (
    validWall(wallRecord.call_wall) &&
    validWall(wallRecord.put_wall) &&
    validOptionsFlow
  )
}

function PriceChartIsland() {
  const [data, setData] = useState<PriceChartData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let activeRequest: AbortController | null = null

    async function loadChart(update: OptionsChainUpdate) {
      activeRequest?.abort()
      const controller = new AbortController()
      activeRequest = controller
      setLoading(true)
      setError(null)

      try {
        const chartUrl = new URL('/api/price-chart', window.location.origin)
        chartUrl.searchParams.set('symbol', update.symbol)
        chartUrl.searchParams.set('interval_seconds', '900')
        chartUrl.searchParams.set('limit', '102')

        const response = await fetch(chartUrl, { signal: controller.signal })
        if (!response.ok) {
          throw new Error(`Error al cargar velas ${update.symbol} (${response.status})`)
        }
        const payload: unknown = await response.json()
        if (!isPriceChartResponse(payload, update.symbol)) {
          throw new Error('La API devolvió velas con formato inválido')
        }

        const maxPainScale = 1
        setData({
          symbol: update.symbol,
          bars: payload.bars.map((bar) => ({
            time: bar.time as UTCTimestamp,
            open: bar.open,
            high: bar.high,
            low: bar.low,
            close: bar.close,
          })),
          levels: {
            callWall: update.summary.wall_gamma_dia.call_wall,
            putWall: update.summary.wall_gamma_dia.put_wall,
            gammaFlip: update.summary.zero_gamma_dia,
            // Max pain of the same chain (ES/NQ points), not the SPX one from Cboe.
            maxPain: update.summary.wall_gamma_dia.max_pain != null
              ? update.summary.wall_gamma_dia.max_pain * maxPainScale
              : null,
          },
          maxPainExpiry: 'vencimiento del día',
          source: payload.source,
        })
      } catch (fetchError) {
        if (controller.signal.aborted) {
          return
        }
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : 'No se pudo cargar el gráfico de opciones',
        )
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    function handleOptionsUpdate(event: Event) {
      const detail = (event as CustomEvent<unknown>).detail
      if (!isOptionsChainUpdate(detail)) {
        setError('Los datos de la cadena no tienen el formato esperado')
        setLoading(false)
        return
      }
      void loadChart(detail)
    }

    window.addEventListener('options-chain-data-updated', handleOptionsUpdate)
    return () => {
      activeRequest?.abort()
      window.removeEventListener('options-chain-data-updated', handleOptionsUpdate)
    }
  }, [])

  return (
    <div className="rounded border border-slate-800 bg-[#0b0e14] p-4">
      {loading && !data && (
        <p className="text-xs text-slate-400" role="status">
          Esperando datos de la cadena SPX...
        </p>
      )}
      {error && (
        <p className="text-xs text-rose-200" role="alert">
          {error}
        </p>
      )}
      {data && (
        <PriceChartWidget
          symbol={data.symbol}
          bars={data.bars}
          levels={data.levels}
          maxPainExpiry={data.maxPainExpiry}
          source={data.source}
        />
      )}
    </div>
  )
}

export default PriceChartIsland
