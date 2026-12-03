import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CandlestickSeries,
  ColorType,
  createChart,
  HistogramSeries,
  LineSeries,
  LineStyle,
  type IChartApi,
  type UTCTimestamp,
} from 'lightweight-charts'

type Symbol = 'ES' | 'NQ'

interface Bar {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
  delta: number
}

interface StrikeRow {
  strike: number
  call_oi: number
  put_oi: number
  call_gex: number
  put_gex: number
  net_gex: number
}

interface Exposure {
  forward: number
  total_gex: number
  total_dex: number
  total_vex: number
  total_cex: number
  gamma_flip: number | null
  call_wall: number | null
  put_wall: number | null
  call_wall_oi: number | null
  put_wall_oi: number | null
  max_pain: number | null
  atm_iv: number | null
  expected_move_1sd: number | null
  expected_move_horizon_days: number | null
  regime: string
  options_used: number
  options_skipped: number
  iv_sources: Record<string, number>
  expirations: string[]
  strikes: StrikeRow[]
  gamma_curve: { spot: number; gex: number }[]
  flip_zone: [number, number] | null
  flip_scenarios: Record<string, number | null>
  regime_confidence: 'robust' | 'ambiguous' | 'unknown'
  gamma_flip_at_close: number | null
  session_close: string | null
  expected_move_session: number | null
  by_expiry: { expiration: string; days: number; options: number; gex: number; share: number; gamma_flip: number | null }[]
  nodes: { strike: number; net_gex: number; distance: number; distance_em: number | null; kind: 'freno' | 'acelerador' }[]
}

interface H6Report {
  status: 'insuficiente' | 'evaluada'
  snapshots: number
  paired_sessions: number
  min_sessions: number
  min_per_regime: number
  groups: Record<string, { n: number; mean_surprise: number | null; mean_range_em: number | null }>
  primary_p: number | null
  passed: boolean | null
  notes: string[]
}

interface HedgePoint {
  time: number
  mm_delta_change: number | null
  moving_average: number | null
  from_price: number | null
  from_flow: number | null
}

interface BigTrade {
  time: number
  price: number
  size: number | null
  side: 'buy' | 'sell' | null
}

function nearestAuctions(data: Dashboard, price: number | null, count = 4): number[] {
  const levels = (data.unfinished_auctions ?? []).map((level) => level.price)
  if (price === null) return levels.slice(-count)
  return [...levels].sort((a, b) => Math.abs(a - price) - Math.abs(b - price)).slice(0, count)
}

function vwapHint(data: Dashboard, price: number | null): string | undefined {
  const bands = data.vwap_bands
  const vwap = bands?.vwap ?? data.session.vwap
  if (price === null || vwap === null || vwap === undefined) return undefined
  const side = price >= vwap ? 'Precio sobre VWAP' : 'Precio bajo VWAP'
  return bands?.upper_2 != null && bands.lower_2 != null ? `${side} · ±2σ ${fmt(bands.lower_2)} – ${fmt(bands.upper_2)}` : side
}

interface Dashboard {
  symbol: Symbol
  collected_at: string
  connected: boolean
  stale: boolean | null
  market_time: number | null
  last_price: number | null
  data_source: { type?: string; isDelayed?: boolean } | null
  bars: Bar[]
  session: { cvd: number | null; volume: number | null; vwap: number | null; high: number | null; low: number | null }
  hedge_pressure: HedgePoint[]
  volume_profile: { poc: number | null; vah: number | null; val: number | null; complete: boolean } | null
  big_trades: BigTrade[]
  big_trades_summary: { buy_volume: number; sell_volume: number; count: number }
  vwap_bands: { vwap: number | null; upper_1: number | null; lower_1: number | null; upper_2: number | null; lower_2: number | null } | null
  unfinished_auctions: { price: number; since: number | null }[]
  xray_iv: number | null
  exposure: Exposure | null
  errors: Record<string, string>
  warnings: string[]
}

const REFRESH_MS = 10_000

const fmt = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined || !Number.isFinite(value)
    ? '—'
    : value.toLocaleString('es-ES', { maximumFractionDigits: digits, minimumFractionDigits: 0 })

const fmtMoney = (value: number | null | undefined) => {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  const abs = Math.abs(value)
  if (abs >= 1e9) return `${(value / 1e9).toFixed(2)} B$`
  if (abs >= 1e6) return `${(value / 1e6).toFixed(1)} M$`
  return `${(value / 1e3).toFixed(0)} K$`
}

const fmtTime = (seconds: number | null) =>
  seconds === null
    ? '—'
    : new Date(seconds * 1000).toLocaleString('es-ES', {
        timeZone: 'America/New_York',
        hour: '2-digit',
        minute: '2-digit',
        day: '2-digit',
        month: '2-digit',
      })

function Kpi({ label, value, hint, tone = 'neutral' }: { label: string; value: string; hint?: string; tone?: 'pos' | 'neg' | 'neutral' | 'warn' }) {
  const color = {
    pos: 'text-emerald-400',
    neg: 'text-rose-400',
    warn: 'text-amber-300',
    neutral: 'text-white',
  }[tone]
  return (
    <div className="rounded border border-slate-800 bg-[#111823] px-3 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">{label}</div>
      <div className={`font-mono text-base font-bold ${color}`}>{value}</div>
      {hint && <div className="text-[10px] text-slate-500">{hint}</div>}
    </div>
  )
}

interface LevelLine {
  price: number | null
  title: string
  color: string
  style?: LineStyle
}

function PriceChart({ bars, levels }: { bars: Bar[]; levels: LevelLine[] }) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)

  useEffect(() => {
    const container = containerRef.current
    if (!container || bars.length === 0) return
    const chart = createChart(container, {
      width: Math.max(container.clientWidth, 320),
      height: 560,
      layout: { background: { type: ColorType.Solid, color: '#0b0e14' }, textColor: '#94a3b8' },
      grid: { vertLines: { color: '#162032' }, horzLines: { color: '#162032' } },
      rightPriceScale: { borderColor: '#334155' },
      timeScale: { borderColor: '#334155', timeVisible: true, secondsVisible: false },
      localization: {
        locale: 'es-ES',
        priceFormatter: (price: number) => price.toLocaleString('es-ES', { maximumFractionDigits: 2 }),
      },
    })
    chartRef.current = chart
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e', downColor: '#ef4444', borderUpColor: '#22c55e',
      borderDownColor: '#ef4444', wickUpColor: '#22c55e', wickDownColor: '#ef4444',
    })
    candles.setData(bars.map((bar) => ({
      time: bar.time as UTCTimestamp, open: bar.open, high: bar.high, low: bar.low, close: bar.close,
    })))
    for (const level of levels) {
      if (level.price === null || !Number.isFinite(level.price)) continue
      candles.createPriceLine({
        price: level.price, color: level.color, lineWidth: 2,
        lineStyle: level.style ?? LineStyle.Dashed, axisLabelVisible: true, title: level.title,
      })
    }
    const delta = chart.addSeries(HistogramSeries, { priceFormat: { type: 'volume' } }, 1)
    delta.setData(bars.map((bar) => ({
      time: bar.time as UTCTimestamp, value: bar.delta, color: bar.delta >= 0 ? '#22c55e88' : '#ef444488',
    })))
    chart.panes()[1]?.setHeight(110)
    chart.timeScale().fitContent()
    const observer = typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(() => chart.applyOptions({ width: Math.max(container.clientWidth, 320) }))
    observer?.observe(container)
    return () => {
      observer?.disconnect()
      chart.remove()
      chartRef.current = null
    }
  }, [bars, levels])

  return <div ref={containerRef} className="h-[560px] w-full overflow-hidden rounded border border-slate-800" />
}

function HedgeChart({ points }: { points: HedgePoint[] }) {
  const containerRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const container = containerRef.current
    if (!container || points.length === 0) return
    const chart = createChart(container, {
      width: Math.max(container.clientWidth, 280),
      height: 220,
      layout: { background: { type: ColorType.Solid, color: '#0b0e14' }, textColor: '#94a3b8' },
      grid: { vertLines: { color: '#162032' }, horzLines: { color: '#162032' } },
      timeScale: { timeVisible: true, borderColor: '#334155' },
      rightPriceScale: { borderColor: '#334155' },
    })
    const series: [keyof HedgePoint, string, string][] = [
      ['mm_delta_change', '#e2e8f0', 'MM Δ'],
      ['moving_average', '#facc15', 'Media'],
      ['from_price', '#a855f7', 'Por precio'],
      ['from_flow', '#38bdf8', 'Por flujo'],
    ]
    for (const [key, color, title] of series) {
      const line = chart.addSeries(LineSeries, { color, lineWidth: key === 'mm_delta_change' ? 2 : 1, title })
      line.setData(points
        .filter((point) => typeof point[key] === 'number')
        .map((point) => ({ time: point.time as UTCTimestamp, value: point[key] as number })))
    }
    chart.timeScale().fitContent()
    const observer = typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(() => chart.applyOptions({ width: Math.max(container.clientWidth, 280) }))
    observer?.observe(container)
    return () => {
      observer?.disconnect()
      chart.remove()
    }
  }, [points])
  return <div ref={containerRef} className="h-[220px] w-full overflow-hidden rounded border border-slate-800" />
}

function GexProfile({ exposure, price }: { exposure: Exposure; price: number | null }) {
  const rows = [...exposure.strikes].sort((a, b) => b.strike - a.strike)
  const maxAbs = Math.max(1, ...rows.map((row) => Math.max(Math.abs(row.call_gex), Math.abs(row.put_gex))))
  const marker = (strike: number) => {
    const tags = []
    if (strike === exposure.call_wall) tags.push('CW')
    if (strike === exposure.put_wall) tags.push('PW')
    if (strike === exposure.max_pain) tags.push('MP')
    return tags.join(' ')
  }
  const step = rows.length > 1 ? Math.abs(rows[0].strike - rows[1].strike) : 5
  return (
    <div className="h-[560px] overflow-y-auto rounded border border-slate-800 bg-[#0b0e14] p-2 font-mono text-[10px]">
      <div className="sticky top-0 mb-1 flex justify-between bg-[#0b0e14] pb-1 text-slate-400">
        <span>Strike</span><span>Puts ◀ GEX ▶ Calls</span><span>Neto</span>
      </div>
      {rows.map((row) => {
        const isSpot = price !== null && Math.abs(row.strike - price) < step / 2
        const isFlip = exposure.gamma_flip !== null && Math.abs(row.strike - exposure.gamma_flip) < step / 2
        return (
          <div
            key={row.strike}
            className={`flex items-center gap-1 py-[1px] ${isSpot ? 'bg-sky-950/60' : ''} ${isFlip ? 'border-y border-fuchsia-500/60' : ''}`}
            title={`Call OI ${fmt(row.call_oi, 0)} · Put OI ${fmt(row.put_oi, 0)}`}
          >
            <span className={`w-12 text-right ${isSpot ? 'font-bold text-sky-300' : 'text-slate-300'}`}>{fmt(row.strike, 2)}</span>
            <div className="flex flex-1 items-center">
              <div className="flex h-3 flex-1 justify-end">
                <div className="h-3 bg-rose-500/80" style={{ width: `${(Math.abs(row.put_gex) / maxAbs) * 100}%` }} />
              </div>
              <div className="h-3 w-px bg-slate-600" />
              <div className="flex h-3 flex-1">
                <div className="h-3 bg-emerald-500/80" style={{ width: `${(row.call_gex / maxAbs) * 100}%` }} />
              </div>
            </div>
            <span className={`w-14 text-right ${row.net_gex >= 0 ? 'text-emerald-300' : 'text-rose-300'}`}>{fmtMoney(row.net_gex)}</span>
            <span className="w-8 text-amber-300">{marker(row.strike)}</span>
          </div>
        )
      })}
    </div>
  )
}

interface GuardAccount {
  account_id: string
  status: 'OK' | 'PRECAUCIÓN' | 'ESPERAR' | 'PARAR'
  reasons: string[]
  day_pnl: number
  decisions: number
  loss_budget_left: number
}

const GUARD_STYLE: Record<string, string> = {
  OK: 'border-emerald-800 bg-emerald-950/40 text-emerald-300',
  'PRECAUCIÓN': 'border-amber-700 bg-amber-950/40 text-amber-200',
  ESPERAR: 'border-sky-700 bg-sky-950/40 text-sky-200',
  PARAR: 'border-rose-600 bg-rose-950/70 text-rose-200',
}

function GuardBanner() {
  const [guard, setGuard] = useState<{ overall: string; accounts: GuardAccount[] } | null>(null)
  useEffect(() => {
    let alive = true
    const load = () =>
      fetch('/api/guard/today?refresh=true')
        .then((response) => (response.ok ? response.json() : null))
        .then((data) => { if (alive) setGuard(data) })
        .catch(() => { if (alive) setGuard(null) })
    const first = window.setTimeout(load, 0)
    const timer = window.setInterval(load, 60_000)
    return () => { alive = false; window.clearTimeout(first); window.clearInterval(timer) }
  }, [])
  if (!guard || !guard.accounts.length) return null
  return (
    <div className={`rounded border px-3 py-2 text-xs ${GUARD_STYLE[guard.overall] ?? ''}`}>
      <b className="mr-2">🧯 Guardián: {guard.overall}</b>
      {guard.accounts.map((account) => (
        <span key={account.account_id} className="mr-4 font-mono">
          {account.account_id.slice(-6)} · {account.day_pnl.toFixed(2)} $ · {account.decisions} dec. · margen {account.loss_budget_left.toFixed(0)} $
          {account.reasons.length ? ` · ${account.reasons.join(' · ')}` : ''}
        </span>
      ))}
    </div>
  )
}

const SCENARIO_LABELS: Record<string, string> = {
  base: 'Base',
  'iv_-20%': 'IV −20 %',
  'iv_+20%': 'IV +20 %',
  sin_vencimiento_cercano: 'Sin vto. cercano',
}

function GammaCurve({ exposure, price }: { exposure: Exposure; price: number | null }) {
  const curve = exposure.gamma_curve
  if (curve.length < 2) return <div className="text-xs text-slate-500">Sin curva.</div>
  const width = 640
  const height = 220
  const pad = { left: 8, right: 8, top: 10, bottom: 22 }
  const xs = curve.map((point) => point.spot)
  const ys = curve.map((point) => point.gex)
  const xMin = Math.min(...xs)
  const xMax = Math.max(...xs)
  const yAbs = Math.max(1, ...ys.map(Math.abs))
  const x = (spot: number) => pad.left + ((spot - xMin) / (xMax - xMin)) * (width - pad.left - pad.right)
  const y = (gex: number) => pad.top + (1 - (gex + yAbs) / (2 * yAbs)) * (height - pad.top - pad.bottom)
  const line = curve.map((point, index) => `${index ? 'L' : 'M'}${x(point.spot).toFixed(1)},${y(point.gex).toFixed(1)}`).join(' ')
  const zero = y(0)
  const area = `${line} L${x(xMax).toFixed(1)},${zero} L${x(xMin).toFixed(1)},${zero} Z`
  const zone = exposure.flip_zone
  const inRange = (value: number | null | undefined): value is number => value != null && value >= xMin && value <= xMax
  const ticks = Array.from({ length: 5 }, (_, index) => xMin + ((xMax - xMin) * index) / 4)
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-[220px] w-full rounded border border-slate-800 bg-[#0b0e14]" role="img" aria-label="Curva de GEX total según el precio del futuro">
      <defs>
        <clipPath id="gex-above"><rect x="0" y="0" width={width} height={zero} /></clipPath>
        <clipPath id="gex-below"><rect x="0" y={zero} width={width} height={height - zero} /></clipPath>
      </defs>
      {zone && (
        <rect x={x(Math.max(zone[0], xMin))} y={pad.top} width={Math.max(2, x(Math.min(zone[1], xMax)) - x(Math.max(zone[0], xMin)))} height={height - pad.top - pad.bottom} fill="#d946ef22" />
      )}
      <path d={area} fill="#10b98155" clipPath="url(#gex-above)" />
      <path d={area} fill="#f43f5e55" clipPath="url(#gex-below)" />
      <path d={line} fill="none" stroke="#e2e8f0" strokeWidth="1.5" />
      <line x1={pad.left} x2={width - pad.right} y1={zero} y2={zero} stroke="#475569" strokeDasharray="3 3" />
      {inRange(exposure.gamma_flip) && (
        <line x1={x(exposure.gamma_flip)} x2={x(exposure.gamma_flip)} y1={pad.top} y2={height - pad.bottom} stroke="#d946ef" strokeWidth="1.5" />
      )}
      {inRange(exposure.gamma_flip_at_close) && (
        <line x1={x(exposure.gamma_flip_at_close)} x2={x(exposure.gamma_flip_at_close)} y1={pad.top} y2={height - pad.bottom} stroke="#d946ef" strokeDasharray="4 3" />
      )}
      {inRange(price) && (
        <>
          <line x1={x(price)} x2={x(price)} y1={pad.top} y2={height - pad.bottom} stroke="#38bdf8" strokeWidth="1.5" />
          <text x={x(price) + 3} y={pad.top + 10} fill="#38bdf8" fontSize="10">precio</text>
        </>
      )}
      {ticks.map((tick) => (
        <text key={tick} x={x(tick)} y={height - 6} fill="#64748b" fontSize="10" textAnchor="middle">{tick.toFixed(0)}</text>
      ))}
      <text x={pad.left + 2} y={pad.top + 10} fill="#10b981" fontSize="10">GEX + (frena)</text>
      <text x={pad.left + 2} y={height - pad.bottom - 4} fill="#f43f5e" fontSize="10">GEX − (acelera)</text>
    </svg>
  )
}

function ExpiryTable({ exposure }: { exposure: Exposure }) {
  return (
    <table className="w-full font-mono text-[11px]">
      <thead className="bg-[#111823] text-slate-400">
        <tr><th className="px-2 py-1 text-left">Vencimiento</th><th className="text-right">Días</th><th className="text-right">GEX</th><th className="text-right">Peso</th><th className="px-2 text-right">Flip propio</th></tr>
      </thead>
      <tbody>
        {exposure.by_expiry.map((row) => (
          <tr key={row.expiration} className="border-t border-slate-800">
            <td className="px-2 py-0.5">{row.expiration}{row.days < 1 ? ' · 0DTE' : ''}</td>
            <td className="text-right">{fmt(row.days, 1)}</td>
            <td className={`text-right ${row.gex >= 0 ? 'text-emerald-300' : 'text-rose-300'}`}>{fmtMoney(row.gex)}</td>
            <td className="text-right">
              <span className="inline-block h-2 bg-sky-500/70 align-middle" style={{ width: `${Math.round(row.share * 40)}px` }} /> {fmt(row.share * 100, 0)}%
            </td>
            <td className="px-2 text-right">{fmt(row.gamma_flip, 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function NodeLadder({ exposure }: { exposure: Exposure }) {
  const nodes = [...exposure.nodes].sort((a, b) => b.strike - a.strike)
  return (
    <table className="w-full font-mono text-[11px]">
      <thead className="bg-[#111823] text-slate-400">
        <tr><th className="px-2 py-1 text-left">Strike</th><th className="text-left">Tipo</th><th className="text-right">GEX neto</th><th className="text-right">Distancia</th><th className="px-2 text-right">en mov. esp.</th></tr>
      </thead>
      <tbody>
        {nodes.map((node) => (
          <tr key={node.strike} className="border-t border-slate-800">
            <td className="px-2 py-0.5 font-bold">{fmt(node.strike, 0)}</td>
            <td className={node.kind === 'freno' ? 'text-emerald-300' : 'text-rose-300'}>{node.kind === 'freno' ? 'Freno' : 'Acelerador'}</td>
            <td className="text-right">{fmtMoney(node.net_gex)}</td>
            <td className="text-right">{node.distance >= 0 ? '+' : ''}{fmt(node.distance, 1)}</td>
            <td className="px-2 text-right">{node.distance_em === null ? '—' : `${node.distance_em >= 0 ? '+' : ''}${fmt(node.distance_em, 2)}σ`}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function H6Status({ symbol }: { symbol: Symbol }) {
  const [report, setReport] = useState<H6Report | null>(null)
  useEffect(() => {
    let alive = true
    fetch(`/api/studies/gex-regime?symbol=${symbol}`)
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => { if (alive) setReport(data as H6Report | null) })
      .catch(() => { if (alive) setReport(null) })
    return () => { alive = false }
  }, [symbol])
  if (!report) return null
  const progress = Math.min(1, report.paired_sessions / report.min_sessions)
  return (
    <div className="rounded border border-slate-800 bg-[#111823] px-3 py-2 text-[11px] text-slate-300">
      <div className="mb-1 flex items-center justify-between">
        <b className="text-white">H6 · ¿el régimen gamma predice la volatilidad de mañana mejor que HAR?</b>
        <span className={`rounded px-2 py-0.5 text-[10px] font-bold ${
          report.status === 'insuficiente' ? 'bg-slate-800 text-slate-300' : report.passed ? 'bg-emerald-950 text-emerald-300' : 'bg-rose-950 text-rose-300'}`}
        >
          {report.status === 'insuficiente' ? 'RECOGIENDO DATOS' : report.passed ? 'CONFIRMADA' : 'RECHAZADA'}
        </span>
      </div>
      <div className="mb-1 h-1.5 w-full rounded bg-slate-800"><div className="h-1.5 rounded bg-sky-500" style={{ width: `${progress * 100}%` }} /></div>
      <div>
        {report.paired_sessions} de {report.min_sessions} sesiones con instantánea de cierre
        ({report.groups.negative?.n ?? 0} negativas / {report.groups.positive?.n ?? 0} positivas; mínimo {report.min_per_regime} por régimen).
        {report.status === 'evaluada' && ` p = ${fmt(report.primary_p, 3)}.`}
      </div>
      <div className="text-[10px] text-slate-500">
        Prerregistrada el 2026-11-28. Hasta llegar a la muestra mínima el GEX es contexto, no una señal validada.
      </div>
    </div>
  )
}

function AtasLiveWidget() {
  const [symbol, setSymbol] = useState<Symbol>('ES')
  const [data, setData] = useState<Dashboard | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [auto, setAuto] = useState(true)

  const load = useCallback(async (force = false) => {
    setLoading(true)
    try {
      const response = await fetch(`/api/atas/live-dashboard?symbol=${symbol}${force ? '&refresh=true' : ''}`)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      setData((await response.json()) as Dashboard)
      setError(null)
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : 'Error al cargar ATAS')
    } finally {
      setLoading(false)
    }
  }, [symbol])

  useEffect(() => {
    // Schedule (not call) the first load so no state is set synchronously in the effect.
    const first = window.setTimeout(() => void load(), 0)
    const timer = auto ? window.setInterval(() => void load(), REFRESH_MS) : undefined
    return () => {
      window.clearTimeout(first)
      if (timer !== undefined) window.clearInterval(timer)
    }
  }, [load, auto])

  const exposure = data?.exposure ?? null
  const price = data?.last_price ?? null
  const levels = useMemo<LevelLine[]>(() => {
    if (!data) return []
    const em = exposure?.expected_move_session ?? exposure?.expected_move_1sd ?? null
    const zone = exposure?.flip_zone ?? null
    return [
      { price: exposure?.gamma_flip ?? null, title: 'Gamma Flip', color: '#d946ef', style: LineStyle.Solid },
      { price: zone ? zone[0] : null, title: 'Zona flip', color: '#d946ef66', style: LineStyle.SparseDotted },
      { price: zone ? zone[1] : null, title: 'Zona flip', color: '#d946ef66', style: LineStyle.SparseDotted },
      { price: exposure?.call_wall ?? null, title: 'Call Wall', color: '#22c55e' },
      { price: exposure?.put_wall ?? null, title: 'Put Wall', color: '#ef4444' },
      { price: exposure?.max_pain ?? null, title: 'Max Pain', color: '#facc15', style: LineStyle.Dotted },
      { price: data.volume_profile?.poc ?? null, title: 'POC', color: '#f97316', style: LineStyle.Dotted },
      { price: data.volume_profile?.vah ?? null, title: 'VAH', color: '#fb923c88', style: LineStyle.SparseDotted },
      { price: data.volume_profile?.val ?? null, title: 'VAL', color: '#fb923c88', style: LineStyle.SparseDotted },
      { price: data.vwap_bands?.vwap ?? data.session.vwap, title: 'VWAP', color: '#e879f9', style: LineStyle.Dotted },
      { price: data.vwap_bands?.upper_1 ?? null, title: 'VWAP +1σ', color: '#e879f966', style: LineStyle.SparseDotted },
      { price: data.vwap_bands?.lower_1 ?? null, title: 'VWAP -1σ', color: '#e879f966', style: LineStyle.SparseDotted },
      { price: data.vwap_bands?.upper_2 ?? null, title: 'VWAP +2σ', color: '#e879f9aa', style: LineStyle.Dashed },
      { price: data.vwap_bands?.lower_2 ?? null, title: 'VWAP -2σ', color: '#e879f9aa', style: LineStyle.Dashed },
      ...nearestAuctions(data, price).map((p) => ({ price: p, title: 'UA', color: '#22d3ee', style: LineStyle.Dotted })),
      { price: em !== null && price !== null ? price + em : null, title: '+1σ', color: '#64748b', style: LineStyle.SparseDotted },
      { price: em !== null && price !== null ? price - em : null, title: '-1σ', color: '#64748b', style: LineStyle.SparseDotted },
    ]
  }, [data, exposure, price])

  const flipDistance = exposure?.gamma_flip != null && price !== null ? price - exposure.gamma_flip : null
  const hedge = data?.hedge_pressure.at(-1) ?? null
  const errors = Object.entries(data?.errors ?? {})

  return (
    <section className="space-y-3 text-slate-200">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-sm font-extrabold uppercase tracking-widest text-white">📡 ATAS en vivo</h2>
          <div className="flex overflow-hidden rounded border border-slate-700">
            {(['ES', 'NQ'] as Symbol[]).map((option) => (
              <button
                key={option}
                type="button"
                onClick={() => setSymbol(option)}
                className={`px-3 py-1 text-xs font-bold ${symbol === option ? 'bg-sky-600 text-white' : 'bg-[#111823] text-slate-400 hover:text-white'}`}
              >
                {option}
              </button>
            ))}
          </div>
          <span className={`rounded px-2 py-0.5 text-[10px] font-bold ${
            !data ? 'bg-slate-800 text-slate-400'
              : !data.connected ? 'bg-rose-950 text-rose-300'
                : data.stale ? 'bg-amber-950 text-amber-300' : 'bg-emerald-950 text-emerald-300'}`}
          >
            {!data ? 'CARGANDO' : !data.connected ? 'ATAS DESCONECTADO' : data.stale ? 'MERCADO CERRADO / SIN TICKS' : 'EN VIVO'}
          </span>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-slate-400">
          <span>Última vela: {fmtTime(data?.market_time ?? null)} NY · {data?.data_source?.type ?? '—'}{data?.data_source?.isDelayed ? ' (retrasado)' : ''}</span>
          <label className="flex items-center gap-1">
            <input type="checkbox" checked={auto} onChange={(event) => setAuto(event.target.checked)} /> Auto 10 s
          </label>
          <button type="button" onClick={() => void load(true)} className="rounded border border-slate-700 px-2 py-1 text-white hover:bg-slate-800" disabled={loading}>
            {loading ? '…' : '↻ Actualizar'}
          </button>
        </div>
      </header>

      <GuardBanner />
      {error && <div className="rounded border border-rose-800 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">{error}</div>}
      {data?.warnings.map((warning) => (
        <div key={warning} className="rounded border border-amber-800 bg-amber-950/30 px-3 py-1.5 text-[11px] text-amber-200">⚠ {warning}</div>
      ))}
      {errors.length > 0 && (
        <details className="rounded border border-slate-800 bg-[#111823] px-3 py-1.5 text-[11px] text-slate-400">
          <summary>{errors.length} fuente(s) de ATAS no disponibles</summary>
          {errors.map(([key, message]) => <div key={key}><b>{key}</b>: {message}</div>)}
        </details>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-8">
            <Kpi label={`${symbol} último`} value={fmt(price)} hint={`Sesión ${fmt(data.session.low)} – ${fmt(data.session.high)}`} />
            <Kpi
              label="Régimen gamma"
              value={exposure ? `${exposure.regime === 'positive' ? 'POSITIVO' : 'NEGATIVO'}${exposure.regime_confidence === 'ambiguous' ? ' ?' : ''}` : '—'}
              hint={exposure
                ? `${exposure.regime === 'positive' ? 'Reversión a la media' : 'Movimientos amplificados'} · ${exposure.regime_confidence === 'robust' ? 'robusto' : exposure.regime_confidence === 'ambiguous' ? 'ambiguo (precio dentro de la zona)' : 'sin flip'}`
                : 'Sin cadena de opciones'}
              tone={exposure ? (exposure.regime_confidence === 'ambiguous' ? 'warn' : exposure.regime === 'positive' ? 'pos' : 'neg') : 'neutral'}
            />
            <Kpi
              label="Gamma Flip · zona"
              value={fmt(exposure?.gamma_flip, 1)}
              hint={exposure?.flip_zone
                ? `Zona ${fmt(exposure.flip_zone[0], 0)}–${fmt(exposure.flip_zone[1], 0)}${flipDistance === null ? '' : ` · ${flipDistance >= 0 ? '+' : ''}${fmt(flipDistance, 1)} pts`}`
                : flipDistance === null ? undefined : `${flipDistance >= 0 ? '+' : ''}${fmt(flipDistance)} pts del precio`}
              tone="warn"
            />
            <Kpi
              label="Flip al cierre"
              value={fmt(exposure?.gamma_flip_at_close, 1)}
              hint="Con el paso del tiempo (charm) y sin las opciones que vencen hoy"
            />
            <Kpi
              label="Mov. esperado sesión"
              value={exposure?.expected_move_session ? `±${fmt(exposure.expected_move_session, 1)}` : '—'}
              hint={exposure?.session_close ? `Hasta ${new Date(exposure.session_close).toLocaleString('es-ES', { timeZone: 'America/New_York', weekday: 'short', hour: '2-digit', minute: '2-digit' })} NY` : undefined}
            />
            <Kpi label="Call / Put Wall (GEX)" value={`${fmt(exposure?.call_wall, 0)} / ${fmt(exposure?.put_wall, 0)}`} hint={`Por OI: ${fmt(exposure?.call_wall_oi, 0)} / ${fmt(exposure?.put_wall_oi, 0)}`} />
            <Kpi label="Max Pain" value={fmt(exposure?.max_pain, 0)} />
            <Kpi
              label="Mov. esperado 1σ"
              value={exposure?.expected_move_1sd ? `±${fmt(exposure.expected_move_1sd, 1)}` : '—'}
              hint={exposure?.atm_iv ? `IV ATM ${fmt(exposure.atm_iv * 100, 1)}% · ${fmt(exposure.expected_move_horizon_days, 1)} d` : undefined}
            />
            <Kpi label="GEX total (1%)" value={fmtMoney(exposure?.total_gex)} tone={exposure ? (exposure.total_gex >= 0 ? 'pos' : 'neg') : 'neutral'} hint={`DEX ${fmtMoney(exposure?.total_dex)}`} />
            <Kpi label="Vanna / Charm" value={`${fmtMoney(exposure?.total_vex)}`} hint={`Charm/día ${fmtMoney(exposure?.total_cex)}`} />
            <Kpi label="CVD sesión" value={fmt(data.session.cvd, 0)} tone={(data.session.cvd ?? 0) >= 0 ? 'pos' : 'neg'} hint={`Vol ${fmt(data.session.volume, 0)}`} />
            <Kpi label="VWAP (gráfico ATAS)" value={fmt(data.vwap_bands?.vwap ?? data.session.vwap)} hint={vwapHint(data, price)} />
            <Kpi label="POC / Value Area" value={fmt(data.volume_profile?.poc)} hint={`VA ${fmt(data.volume_profile?.val)} – ${fmt(data.volume_profile?.vah)}`} />
            <Kpi
              label="Hedge Pressure (MM Δ)"
              value={fmt(hedge?.mm_delta_change, 0)}
              tone={(hedge?.mm_delta_change ?? 0) >= 0 ? 'pos' : 'neg'}
              hint={hedge ? `Precio ${fmt(hedge.from_price, 0)} · Flujo ${fmt(hedge.from_flow, 0)}` : 'Indicador no disponible'}
            />
            <Kpi
              label="Unfinished Auction sin tocar"
              value={`${(data.unfinished_auctions ?? []).length}`}
              hint={nearestAuctions(data, price).map((p) => fmt(p)).join(' · ') || 'Ninguna en el gráfico'}
            />
            <Kpi label="IV X-Ray" value={data.xray_iv != null ? `${fmt(data.xray_iv, 1)}%` : '—'} hint={data.xray_iv != null ? 'Panel Implied Volatility (Data)' : 'Solo ES (pestaña Data)'} />
            <Kpi
              label="Opciones usadas"
              value={exposure ? `${exposure.options_used}` : '—'}
              hint={exposure ? `IV: ${Object.entries(exposure.iv_sources).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(', ')}` : undefined}
            />
            <Kpi label="Vencimientos" value={exposure ? `${exposure.expirations.length}` : '—'} hint={exposure?.expirations.join(' · ')} />
            <Kpi label="Actualizado" value={new Date(data.collected_at).toLocaleTimeString('es-ES')} hint="Hora local" />
          </div>

          <div className="grid gap-3 xl:grid-cols-[minmax(0,2fr)_minmax(320px,1fr)]">
            <div>
              <div className="mb-1 text-[11px] text-slate-400">{symbol} · velas de 1 minuto con niveles de opciones, Volume Profile y VWAP · delta por vela abajo</div>
              {data.bars.length ? <PriceChart bars={data.bars} levels={levels} /> : <div className="text-xs text-slate-500">Sin barras.</div>}
            </div>
            <div>
              <div className="mb-1 text-[11px] text-slate-400">Perfil GEX por strike (dealers · $ por 1% de movimiento) · CW/PW/MP marcados · franja = precio</div>
              {exposure ? <GexProfile exposure={exposure} price={price} /> : (
                <div className="flex h-[560px] items-center justify-center rounded border border-slate-800 text-center text-xs text-slate-500">
                  Abre un Options Board de {symbol} en ATAS para ver la exposición por strike.
                </div>
              )}
            </div>
          </div>

          {exposure && (
            <>
              <div className="grid gap-3 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
                <div>
                  <div className="mb-1 text-[11px] text-slate-400">
                    Curva gamma · GEX total si el futuro estuviera en cada precio · franja = zona del flip · línea discontinua = flip al cierre
                  </div>
                  <GammaCurve exposure={exposure} price={price} />
                  <div className="mt-1 flex flex-wrap gap-2 text-[10px] text-slate-400">
                    {Object.entries(exposure.flip_scenarios).map(([name, value]) => (
                      <span key={name} className="rounded border border-slate-800 px-1.5 py-0.5">{SCENARIO_LABELS[name] ?? name}: <b className="text-slate-200">{fmt(value, 1)}</b></span>
                    ))}
                  </div>
                </div>
                <div className="space-y-2">
                  <div>
                    <div className="mb-1 text-[11px] text-slate-400">Nodos GEX · freno = los dealers frenan el movimiento · acelerador = lo amplifican</div>
                    <div className="rounded border border-slate-800"><NodeLadder exposure={exposure} /></div>
                  </div>
                  <div>
                    <div className="mb-1 text-[11px] text-slate-400">GEX por vencimiento (al precio actual)</div>
                    <div className="rounded border border-slate-800"><ExpiryTable exposure={exposure} /></div>
                  </div>
                </div>
              </div>
              <H6Status symbol={symbol} />
            </>
          )}

          <div className="grid gap-3 lg:grid-cols-2">
            <div>
              <div className="mb-1 text-[11px] text-slate-400">Options X-Ray · Hedge Pressure (cambio de delta de los market makers; parte por precio vs. por flujo de clientes)</div>
              {data.hedge_pressure.length ? <HedgeChart points={data.hedge_pressure} /> : <div className="text-xs text-slate-500">Indicador no disponible para {symbol}.</div>}
            </div>
            {data.big_trades.length > 0 && <div>
              <div className="mb-1 text-[11px] text-slate-400">Big Trades recientes</div>
              <div className="h-[220px] overflow-y-auto rounded border border-slate-800">
                <table className="w-full font-mono text-[11px]">
                  <thead className="sticky top-0 bg-[#111823] text-slate-400">
                    <tr><th className="px-2 py-1 text-left">Hora NY</th><th className="text-right">Precio</th><th className="text-right">Lotes</th><th className="px-2 text-left">Lado</th></tr>
                  </thead>
                  <tbody>
                    {[...data.big_trades].reverse().map((trade, index) => (
                      <tr key={`${trade.time}-${index}`} className="border-t border-slate-800">
                        <td className="px-2 py-0.5">{fmtTime(trade.time)}</td>
                        <td className="text-right">{fmt(trade.price)}</td>
                        <td className="text-right">{fmt(trade.size, 0)}</td>
                        <td className={`px-2 font-bold ${trade.side === 'buy' ? 'text-emerald-400' : trade.side === 'sell' ? 'text-rose-400' : 'text-slate-400'}`}>
                          {trade.side === 'buy' ? 'COMPRA' : trade.side === 'sell' ? 'VENTA' : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>}
          </div>
          <p className="text-[10px] text-slate-500">
            GEX/DEX/Vanna/Charm se estiman con la convención estándar (dealers largos en calls y cortos en puts) sobre el Open Interest del Options Board de ATAS;
            son una aproximación del posicionamiento, no posiciones observadas. El flip es un resultado del modelo: por eso se muestra como zona (IV ±20 % y sin el vencimiento
            cercano). Cada lectura, y la cadena bruta, se graban para medir después si el precio respeta estos niveles (H6).
          </p>
        </>
      )}
    </section>
  )
}

export default AtasLiveWidget
