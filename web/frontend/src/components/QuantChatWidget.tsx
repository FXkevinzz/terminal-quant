import { type FormEvent, useEffect, useRef, useState } from 'react'

interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  text: string
}

interface ChatResponse {
  query: string
  response: string
}

function isChatResponse(value: unknown): value is ChatResponse {
  if (typeof value !== 'object' || value === null) {
    return false
  }

  const record = value as Record<string, unknown>
  return typeof record.query === 'string' && typeof record.response === 'string'
}

const chatUrl = '/api/chat/query'

function QuantChatWidget() {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 0,
      role: 'assistant',
      text: 'Consulta el régimen, los niveles, el sesgo o una simulación What-If.',
    },
  ])
  const [query, setQuery] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const nextMessageId = useRef(1)
  const historyEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    historyEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function submitQuery(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const trimmedQuery = query.trim()
    if (!trimmedQuery || loading) {
      return
    }

    const userMessage: ChatMessage = {
      id: nextMessageId.current++,
      role: 'user',
      text: trimmedQuery,
    }
    setMessages((currentMessages) => [...currentMessages, userMessage])
    setQuery('')
    setError(null)
    setLoading(true)

    try {
      const response = await fetch(chatUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: trimmedQuery }),
      })
      if (!response.ok) {
        throw new Error(`Error al consultar Quant Chat (${response.status})`)
      }

      const payload: unknown = await response.json()
      if (!isChatResponse(payload)) {
        throw new Error('La API devolvió una respuesta de chat inválida')
      }

      setMessages((currentMessages) => [
        ...currentMessages,
        {
          id: nextMessageId.current++,
          role: 'assistant',
          text: payload.response,
        },
      ])
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'No se pudo completar la consulta',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <section
      aria-labelledby="quant-chat-title"
      className="mb-8 rounded-xl border border-slate-800 bg-[#111823] p-5 shadow-lg shadow-black/10"
    >
      <header className="mb-4 flex items-center justify-between gap-4">
        <div>
          <h2 id="quant-chat-title" className="text-lg font-semibold text-white">
            Quant Chat
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Consultas de solo lectura sobre el contexto cuantitativo actual.
          </p>
        </div>
        <span className="shrink-0 rounded-full border border-emerald-900 bg-emerald-950/40 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wide text-emerald-300">
          Solo lectura
        </span>
      </header>

      <div
        className="mb-4 max-h-80 space-y-3 overflow-y-auto rounded-lg border border-slate-800 bg-[#0b0e14] p-4"
        role="log"
        aria-label="Historial de mensajes"
        aria-live="polite"
      >
        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}
          >
            <p
              className={`max-w-[90%] whitespace-pre-wrap break-words rounded-xl px-4 py-3 text-sm ${
                message.role === 'user'
                  ? 'bg-cyan-950/70 text-cyan-100'
                  : 'border border-slate-800 bg-[#111823] text-slate-200'
              }`}
            >
              {message.text}
            </p>
          </div>
        ))}
        {loading && (
          <p className="text-sm text-slate-500" role="status">
            Consultando el motor cuantitativo...
          </p>
        )}
        <div ref={historyEndRef} />
      </div>

      {error && (
        <p
          className="mb-3 rounded-lg border border-rose-900 bg-rose-950/40 px-4 py-3 text-sm text-rose-200"
          role="alert"
        >
          {error}
        </p>
      )}

      <form className="flex gap-3" onSubmit={(event) => void submitQuery(event)}>
        <label className="sr-only" htmlFor="quant-chat-query">
          Escribe una consulta
        </label>
        <input
          id="quant-chat-query"
          type="text"
          value={query}
          onChange={(event) => setQuery(event.currentTarget.value)}
          placeholder="Ej.: ¿Cuál es el sesgo actual?"
          autoComplete="off"
          maxLength={500}
          disabled={loading}
          className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-[#0b0e14] px-4 py-3 text-sm text-slate-100 outline-none placeholder:text-slate-500 focus:border-cyan-700 focus:ring-2 focus:ring-cyan-950 disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="rounded-lg bg-cyan-700 px-4 py-3 text-sm font-semibold text-white transition-colors hover:bg-cyan-600 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Enviar
        </button>
      </form>
    </section>
  )
}

export default QuantChatWidget
