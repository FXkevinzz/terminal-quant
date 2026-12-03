import { useEffect, useState } from 'react'

interface ScorecardResponse {
  brier_score: number | null
  total_trades: number
  hit_rate_30d: number | null
}

function isScorecardResponse(value: unknown): value is ScorecardResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  const validRate = (rate: unknown) =>
    rate === null ||
    (typeof rate === 'number' && Number.isFinite(rate) && rate >= 0 && rate <= 1)

  return (
    (record.brier_score === null ||
      (typeof record.brier_score === 'number' && Number.isFinite(record.brier_score))) &&
    Number.isInteger(record.total_trades) &&
    (record.total_trades as number) >= 0 &&
    validRate(record.hit_rate_30d)
  )
}

const scorecardUrl = '/api/scorecard'

function ScorecardWidget() {
  const [scorecard, setScorecard] = useState<ScorecardResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const controller = new AbortController()

    async function loadScorecard() {
      try {
        const response = await fetch(scorecardUrl, { signal: controller.signal })
        if (!response.ok) {
          throw new Error(`Error al cargar scorecard (${response.status})`)
        }

        const payload: unknown = await response.json()
        if (!isScorecardResponse(payload)) {
          throw new Error('La API devolvió un scorecard con formato inválido')
        }

        setScorecard(payload)
      } catch (fetchError) {
        if (controller.signal.aborted) {
          return
        }
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : 'No se pudo cargar el scorecard',
        )
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    void loadScorecard()
    return () => controller.abort()
  }, [])

  const unavailable = error
    ? 'No disponible'
    : loading
      ? 'Cargando...'
      : 'Sin datos suficientes'
  const brierValue =
    scorecard?.brier_score === null
      ? unavailable
      : scorecard?.brier_score.toFixed(3) ?? unavailable
  const hitRateValue =
    scorecard?.hit_rate_30d === null
      ? unavailable
      : scorecard?.hit_rate_30d !== undefined
        ? new Intl.NumberFormat('es-ES', {
            style: 'percent',
            maximumFractionDigits: 1,
          }).format(scorecard.hit_rate_30d)
        : unavailable

  const metrics = [
    { label: 'Brier Score', value: brierValue, detail: 'Menor es mejor' },
    {
      label: 'Total de Trades',
      value: scorecard ? scorecard.total_trades.toLocaleString('es-ES') : unavailable,
      detail: 'Registros históricos',
    },
    { label: 'Hit Rate · 30 días', value: hitRateValue, detail: 'Tasa de aciertos' },
  ]

  return (
    <section aria-labelledby="scorecard-title">
      <div className="mb-5">
        <h2 id="scorecard-title" className="text-lg font-semibold text-white">
          Scorecard actual
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Métricas calculadas a partir del diario y del historial de sesiones.
        </p>
      </div>

      {error && (
        <p
          className="mb-4 rounded-lg border border-rose-900 bg-rose-950/40 px-4 py-3 text-sm text-rose-200"
          role="alert"
        >
          {error}
        </p>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {metrics.map((metric) => (
          <article
            key={metric.label}
            className="rounded-xl border border-slate-800 bg-[#111823] p-5 shadow-lg shadow-black/10"
          >
            <h3 className="text-sm font-medium text-slate-400">{metric.label}</h3>
            <p className="mt-4 min-h-9 text-2xl font-semibold tracking-tight text-white">
              {metric.value}
            </p>
            <p className="mt-2 text-xs text-slate-500">{metric.detail}</p>
          </article>
        ))}
      </div>
    </section>
  )
}

export default ScorecardWidget
