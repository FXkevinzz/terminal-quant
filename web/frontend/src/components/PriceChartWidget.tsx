import { useEffect, useRef } from 'react'
import {
  CandlestickSeries,
  ColorType,
  createChart,
  LineStyle,
  type CandlestickData,
  type UTCTimestamp,
} from 'lightweight-charts'

export interface PriceChartLevels {
  callWall: number | null
  putWall: number | null
  gammaFlip: number | null
  maxPain: number | null
}

interface PriceChartWidgetProps {
  symbol: string
  bars: CandlestickData<UTCTimestamp>[]
  levels: PriceChartLevels
  maxPainExpiry: string
  source: string
}

const lineDefinitions = [
  { key: 'callWall', label: 'Call Wall', color: '#ef4444' },
  { key: 'putWall', label: 'Put Wall', color: '#22c55e' },
  { key: 'gammaFlip', label: 'Gamma Flip', color: '#a855f7' },
  { key: 'maxPain', label: 'Max Pain', color: '#facc15' },
] as const

function formatPrice(price: number | null) {
  return price === null
    ? 'No disponible'
    : price.toLocaleString('es-ES', { maximumFractionDigits: 2 })
}

function PriceChartWidget({
  symbol,
  bars,
  levels,
  maxPainExpiry,
  source,
}: PriceChartWidgetProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const container = chartContainerRef.current
    if (!container || bars.length === 0) {
      return
    }

    const chart = createChart(container, {
      width: Math.max(container.clientWidth, 320),
      height: 360,
      layout: {
        background: { type: ColorType.Solid, color: '#0b0e14' },
        textColor: '#94a3b8',
      },
      grid: {
        vertLines: { color: '#1e293b' },
        horzLines: { color: '#1e293b' },
      },
      rightPriceScale: { borderColor: '#334155' },
      timeScale: {
        borderColor: '#334155',
        timeVisible: true,
        secondsVisible: false,
      },
      localization: {
        locale: 'es-ES',
        priceFormatter: (price: number) =>
          price.toLocaleString('es-ES', { maximumFractionDigits: 2 }),
      },
    })

    const candles = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderUpColor: '#22c55e',
      borderDownColor: '#ef4444',
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    })
    candles.setData(bars)

    for (const definition of lineDefinitions) {
      const price = levels[definition.key]
      if (price === null || !Number.isFinite(price)) {
        continue
      }
      candles.createPriceLine({
        price,
        color: definition.color,
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: definition.label,
      })
    }
    chart.timeScale().fitContent()

    const resizeObserver =
      typeof ResizeObserver === 'undefined'
        ? null
        : new ResizeObserver(() => {
            chart.applyOptions({ width: Math.max(container.clientWidth, 320) })
          })
    resizeObserver?.observe(container)

    return () => {
      resizeObserver?.disconnect()
      chart.remove()
    }
  }, [bars, levels])

  return (
    <section aria-labelledby="price-chart-title">
      <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2
              id="price-chart-title"
              className="text-sm font-bold uppercase tracking-wide text-white"
            >
              {symbol} · Velas de 15 minutos
            </h2>
            {source === 'synthetic_demo' ? (
              <span className="rounded border border-amber-800 bg-amber-950/40 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
                DATOS SINTÉTICOS · DEMO
              </span>
            ) : (
              <span className="rounded border border-emerald-800 bg-emerald-950/40 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                DATOS REALES · ATAS
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {bars.length} velas · niveles de la cadena de opciones (muros por gamma, flip y max pain del vencimiento del día) ·{' '}
            {source === 'synthetic_demo' ? 'solo demostración' : 'serie continua de ATAS'}
          </p>
        </div>
      </header>

      <div
        ref={chartContainerRef}
        className="h-[360px] w-full overflow-hidden rounded-lg border border-slate-800"
        aria-label={`Gráfico de velas ${symbol} con niveles clave`}
      />

      <ul className="mt-4 grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
        {lineDefinitions.map((definition) => {
          const value = levels[definition.key]
          return (
            <li
              key={definition.key}
              className="flex items-center gap-2 rounded border border-slate-800 bg-[#111823] px-3 py-2"
            >
              <span
                className="h-0.5 w-5 shrink-0"
                style={{ backgroundColor: definition.color }}
                aria-hidden="true"
              />
              <span className="min-w-0 text-xs text-slate-300">
                {definition.label}
                {definition.key === 'maxPain' && maxPainExpiry
                  ? ` · ${maxPainExpiry}`
                  : ''}
              </span>
              <span className="ml-auto text-xs font-semibold text-white">
                {formatPrice(value)}
              </span>
            </li>
          )
        })}
      </ul>
      {source === 'synthetic_demo' && (
        <p className="mt-3 text-[10px] text-amber-300/80">
          Las velas son ficticias para validar la visualización y no representan precios
          históricos ni deben usarse para tomar decisiones de trading.
        </p>
      )}
    </section>
  )
}

export default PriceChartWidget
