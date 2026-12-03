import { useEffect, useState } from 'react'

interface WhatIfResult {
  scenario: 'A' | 'B' | 'C'
  bias_score: number
  bias_label: string
  bias_confidence: number
  simulated_nq_price: number
  simulated_gex: number
  simulated_vix: number
  term_structure: string
  recommended_size: string
  active_flags: string[]
  summary_impact: string
}

function isWhatIfResult(value: unknown): value is WhatIfResult {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  return (
    (record.scenario === 'A' || record.scenario === 'B' || record.scenario === 'C') &&
    typeof record.bias_score === 'number' &&
    Number.isFinite(record.bias_score) &&
    typeof record.bias_label === 'string' &&
    typeof record.bias_confidence === 'number' &&
    Number.isFinite(record.bias_confidence) &&
    typeof record.simulated_nq_price === 'number' &&
    typeof record.simulated_gex === 'number' &&
    typeof record.simulated_vix === 'number' &&
    typeof record.term_structure === 'string' &&
    typeof record.recommended_size === 'string' &&
    Array.isArray(record.active_flags) &&
    record.active_flags.every((flag: unknown) => typeof flag === 'string') &&
    typeof record.summary_impact === 'string'
  )
}

const calculateUrl = '/api/what-if/calculate'

function WhatIfSliders() {
  const [nqPrice, setNqPrice] = useState(27040)
  const [gex, setGex] = useState(0)
  const [vix, setVix] = useState(27)
  const [result, setResult] = useState<WhatIfResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const controller = new AbortController()

    const timeoutId = window.setTimeout(async () => {
      try {
        const response = await fetch(calculateUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ nq_price: nqPrice, gex, vix }),
          signal: controller.signal,
        })
        if (!response.ok) {
          throw new Error(`Error al recalcular escenario (${response.status})`)
        }

        const payload: unknown = await response.json()
        if (!isWhatIfResult(payload)) {
          throw new Error('La API devolvió un resultado What-If inválido')
        }

        setResult(payload)
      } catch (fetchError) {
        if (controller.signal.aborted) {
          return
        }
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : 'No se pudo recalcular el escenario',
        )
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }, 250)

    return () => {
      window.clearTimeout(timeoutId)
      controller.abort()
    }
  }, [nqPrice, gex, vix])

  const updateNqPrice = (value: number) => {
    setLoading(true)
    setError(null)
    setNqPrice(value)
  }
  const updateGex = (value: number) => {
    setLoading(true)
    setError(null)
    setGex(value)
  }
  const updateVix = (value: number) => {
    setLoading(true)
    setError(null)
    setVix(value)
  }

  const sliders = [
    {
      id: 'nq-price',
      label: 'Precio NQ · proxy NDX',
      value: nqPrice,
      min: 20000,
      max: 35000,
      step: 10,
      format: (value: number) => value.toLocaleString('es-ES'),
      onChange: updateNqPrice,
    },
    {
      id: 'gex',
      label: 'GEX normalizado',
      value: gex,
      min: -100,
      max: 100,
      step: 1,
      format: (value: number) => `${value > 0 ? '+' : ''}${value}`,
      onChange: updateGex,
    },
    {
      id: 'vix',
      label: 'VIX',
      value: vix,
      min: 10,
      max: 80,
      step: 0.5,
      format: (value: number) => value.toFixed(1),
      onChange: updateVix,
    },
  ]

  return (
    <section
      aria-labelledby="what-if-title"
      className="mb-8 rounded-xl border border-slate-800 bg-[#111823] p-5 shadow-lg shadow-black/10"
    >
      <header className="mb-6">
        <h2 id="what-if-title" className="text-lg font-semibold text-white">
          Simulación What-If
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Ajusta precio, gamma y volatilidad para recalcular sesgo y escenario.
          El precio NQ usa niveles NDX como proxy; el signo de GEX define el
          régimen gamma y el escenario sigue los umbrales de sesgo ±15.
        </p>
      </header>

      <div className="grid gap-6 md:grid-cols-3">
        {sliders.map((slider) => (
          <div key={slider.id}>
            <label
              htmlFor={slider.id}
              className="mb-3 flex items-center justify-between gap-3 text-sm font-medium text-slate-300"
            >
              <span>{slider.label}</span>
              <span className="font-mono text-cyan-300">
                {slider.format(slider.value)}
              </span>
            </label>
            <input
              id={slider.id}
              type="range"
              min={slider.min}
              max={slider.max}
              step={slider.step}
              value={slider.value}
              onChange={(event) => slider.onChange(Number(event.currentTarget.value))}
              className="h-2 w-full cursor-pointer accent-cyan-400"
              aria-valuetext={slider.format(slider.value)}
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-500">
              <span>{slider.format(slider.min)}</span>
              <span>{slider.format(slider.max)}</span>
            </div>
          </div>
        ))}
      </div>

      <div
        className="mt-6 rounded-lg border border-slate-800 bg-[#0b0e14] p-4"
        aria-live="polite"
      >
        {error && (
          <p className="text-sm text-rose-300" role="alert">
            {error}
          </p>
        )}
        {loading && !error && (
          <p className="text-sm text-slate-400" role="status">
            Recalculando escenario...
          </p>
        )}
        {!loading && !error && result && (
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Escenario simulado
              </p>
              <p className="mt-1 text-xl font-semibold text-white">
                {result.scenario}
                <span className="ml-2 text-sm font-medium text-slate-300">
                  · Sesgo {result.bias_label} ({result.bias_score > 0 ? '+' : ''}
                  {result.bias_score})
                </span>
              </p>
              <p className="mt-2 text-sm text-slate-400">{result.summary_impact}</p>
            </div>
            <div className="shrink-0 rounded-lg border border-cyan-900/70 bg-cyan-950/30 px-3 py-2 text-sm">
              <span className="text-slate-400">Confianza </span>
              <span className="font-semibold text-cyan-300">
                {result.bias_confidence}%
              </span>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}

export default WhatIfSliders
