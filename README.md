# Terminal Macro-Cuantitativa de Opciones

Terminal profesional para un trader intradía de índices (`NQ/MNQ`, `ES/MES`) que opera con gamma (`GEX`), order flow y teoría de subasta (`AMT`).

## Principio Rector
Los números los calcula el código determinista y auditable; el LLM solo redacta narrativa a partir de números ya calculados en el `BriefingContext` v0.1 y no puede inventar niveles, precios ni estadísticas.

## Fases de Implementación
- [x] **Fase 0 · Fundaciones:** Arquitectura base, contrato de datos `BriefingContext` v0.1, almacén DuckDB/SQLite/Parquet, parser GEX Levels V4, parser manual CSV/texto de confluencia, control de calidad y semáforo de frescura de datos.
- [x] **Fase 1 · Briefing manual + redacción:** Plantillas Jinja2 (10 secciones y Modo Compacto), validador post-LLM con locale español y tolerancia configurable, conversor de Basis MNQ/MES y cliente paginado GEX Levels.
- [x] **Fase 1.5 · Operación del briefing:** Diff automático contra briefing anterior, golden tests deterministas en 4 regímenes (Normal, FOMC, Post-Shock, OPEX), ciclo de vida (`draft` → `reviewed` → `approved` → `sent`), auditoría y exportadores multiformato (Telegram/Discord, HTML/PDF, Markdown).
- [x] **Fase 2 · Ingesta macro, volatilidad y calendario:** FRED / ALFRED point-in-time con vintages (`realtime_start`/`realtime_end`), calendario económico, estructura a plazo de volatilidad (`contango`/`backwardation`/`flat`), Expected Move $\pm 1\sigma$, percentiles históricos del VIX desde 1990 y detector de venta correlacionada sin refugio.
- [x] **Fase 3 · Motor cuantitativo y de sesgo:** Analítica de gamma (distancias a flip/walls y zonas de barrida), motor de sesgo determinista (-100..+100 con pesos YAML), evaluador declarativo de flags de riesgo (`size_minimo`, `no_overnight`, etc.), generador automático de escenarios A/B/C anclados 100% a niveles reales y estado `no_trade`.
- [x] **Fase 4 · Dashboard interactivo (backend completado):** API FastAPI, sliders What-If reactivos, chat quant de solo lectura y subida drag & drop de niveles.
- [ ] **Fase 5 · Diario, scorecard y backtest (en progreso):** Diario de trades, calibración, Brier score, motor point-in-time y holdout dataset. Hecho: backtest de estrategias point-in-time con costes, diario de señales reales, Brier Skill Score, cointegración y control FDR. Pendiente: cargar histórico real suficiente de ES/NQ.
- [ ] **Fase 6 · Machine Learning:** Modelos explicables (calibración, walk-forward), detección de drift, supervisión de pesos.

## Ejecución y Pruebas
```bash
pip install -e ".[dev]"

# 1. Exportar esquema JSON del BriefingContext
python scripts/export_schema.py

# 2. Lint (reglas de corrección) y suite de tests
ruff check .
pytest -q tests/

# 3. Sembrar datos sinteticos aislados y ejecutar el backtester Point-in-Time
python scripts/seed_historical_data.py
```
El script crea cinco `BriefingContext` y diez barras OHLC en una base DuckDB temporal; no modifica el historial real de `data/clean/`.

Los tests se ejecutan aislados: `tests/conftest.py` redirige todas las rutas de datos a un directorio temporal y bloquea la red externa, por lo que no tocan `data/` ni dependen de feeds en vivo.

### Configuración (`.env`)
| Variable | Por defecto | Uso |
|---|---|---|
| `SQLITE_DB_PATH` | `data/app.db` | Estado operativo (briefings, diario de señales, contexto activo) |
| `DUCKDB_PATH` | `data/clean/historical.duckdb` | Histórico analítico (`market_bars`, `gex_snapshots`) |
| `ORDER_FLOW_DUCKDB_PATH` | `data/historical.duckdb` | Ticks/DOM del listener UDP de ATAS |
| `DATA_RAW_DIR` / `DATA_CLEAN_DIR` | `data/raw` / `data/clean` | Snapshots crudos y cachés JSON |
| `CORS_ALLOWED_ORIGINS` | `127.0.0.1`/`localhost` en 8000 y 5173 | Orígenes de navegador que pueden llamar a la API |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost,backend` | Cabeceras `Host` aceptadas (anti DNS-rebinding) |

Las rutas relativas se resuelven desde la raíz del proyecto. Si abres el dashboard desde otro equipo de la red, añade su host a `ALLOWED_HOSTS` y su origen a `CORS_ALLOWED_ORIGINS`.

### Seguridad de la API local
Cualquier web abierta en el mismo navegador puede enviar peticiones a `127.0.0.1:8000`. Por eso: CORS solo admite los orígenes configurados, el `Host` se valida contra `ALLOWED_HOSTS`, y toda petición POST/PUT/PATCH/DELETE de un navegador debe venir del mismo origen o de un origen permitido (si no, `403`). Los clientes sin cabecera `Origin` (curl, scripts) no se ven afectados.

### Contexto activo y datos de demostración
La API arranca con el último contexto guardado (tabla `active_context`, se actualiza al cargar niveles en «Cargar Niveles»). Si no hay ninguno, usa el contexto de referencia del 6-nov-2026, lo indica en `GET /api/health` (`context.source = "reference"`) y el dashboard muestra una franja **DATOS DE DEMOSTRACIÓN**.

## Datos reales y evaluación cuantitativa

### 1. Importar histórico de barras (imprescindible)
Las estrategias y su backtest necesitan barras reales de ES y NQ. Exporta velas (1 o 15 min) desde ATAS, NinjaTrader, Sierra Chart, Databento, etc.:
```bash
# Simulación (no escribe): muestra rango y nº de velas de 15 min resultantes
python scripts/import_bars_csv.py data/imports/nq_1m.csv --symbol NQ --tz America/New_York
# Escritura idempotente en market_bars
python scripts/import_bars_csv.py data/imports/nq_1m.csv --symbol NQ --tz America/New_York --apply
python scripts/import_bars_csv.py data/imports/es_1m.csv --symbol ES --tz America/New_York --apply
```
Acepta columnas `timestamp`/`datetime` o `date`+`time`, más `open, high, low, close`; remuestrea a 15 min, rechaza OHLC incoherente y no duplica velas existentes. Usa `--timestamp-is-close` si tu plataforma sella la vela al cierre. Orientativamente, la estacionalidad necesita ≥ 8 semanas y el pairs ≥ 100 velas comunes ES/NQ.

### 2. Backtest de estrategias (`GET /api/backtest`)
Reproduce las cuatro estrategias vela a vela con exactamente la ventana de datos que tendría el motor en vivo en ese instante (point-in-time). Modelo de ejecución: entrada en la apertura de la vela siguiente, salida al cierre tras `holding_bars` velas, una posición por estrategia (sin solapamiento, para no inflar el t-test), slippage en ticks y comisión por lado y por pata; el pairs se evalúa como spread ponderado por β. Cada operación se etiqueta con el régimen GEX conocido en la entrada.

Por estrategia devuelve, neto de costes y en puntos básicos: N, tasa de acierto con intervalo de Wilson, media con IC bootstrap al 95 %, t-test (p-valor), profit factor, drawdown, estabilidad walk-forward (proporción de folds cronológicos positivos) y un veredicto. **Con menos de 30 operaciones el veredicto es «muestra insuficiente»**: ninguna métrica es interpretable. Se muestra en la pestaña de backtesting («Backtest de Estrategias»).

### 3. Diario de señales reales (`GET /api/strategies/journal`)
Cada setup long/short que muestra el panel de Señales Quant se registra una vez (tabla `signal_journal`) con si ATAS lo confirmó. Después se evalúa con el mismo modelo de ejecución y costes, separando confirmadas y no confirmadas: así se mide con datos propios si el filtro de confirmación ATAS aporta valor.

### 4. Rigor estadístico de las señales
- **Pairs NQ/ES**: spread en log-precios con β por MCO; solo emite señal si el test de cointegración Engle-Granger rechaza raíz unitaria al 5 % y la vida media de reversión cabe en la ventana. Entrada con |z| ≥ 2.
- **Estacionalidad**: t-test por bloque de 15 min y corrección de Benjamini-Hochberg sobre todos los bloques del mismo día de la semana (q ≤ 10 %), además de un retorno medio mínimo. Sin la corrección, ~5 % de los bloques de puro ruido parecerían «significativos».
- **Backtest de escenarios GEX** (`PointInTimeBacktester`): además del Brier OOS reporta el Brier Skill Score frente a probabilidades uniformes y frente a la climatología del entrenamiento, el IC bootstrap de la mejora y N por régimen.
- `app/quant/stats.py` implementa ADF, Engle-Granger, vida media, Benjamini-Hochberg, Wilson y bootstrap; sus resultados están validados contra `statsmodels` en `tests/test_quant/test_stats.py`.

### Pulso macro y veda por noticias
`GET /api/macro/pulse` indica `calendar_source`/`news_source` (`live` o `fallback`) y `data_warnings`. Si el calendario en vivo no responde, la veda nunca muestra «operatividad permitida»: pide verificar manualmente la agenda. Los titulares de muestra se marcan `[MUESTRA]` y no alimentan el índice de sentimiento.

### Ingesta del histórico `gex-backtest-v1`
Validar el JSON y la cobertura sin escribir en DuckDB:
```bash
python scripts/ingest_historical_data.py --assume-event-time-as-received
```
Para importar y ejecutar el backtest:
```bash
python scripts/ingest_historical_data.py --assume-event-time-as-received --apply
```
El importador conserva cada observación original, normaliza el régimen y genera OHLC sintético de 15 minutos desde `spot`. El formato no incluye `received_at`; la opción explícita anterior asume disponibilidad instantánea en `datetime_utc`, por lo que este backtest no modela latencia de publicación. Los intervalos sin observaciones no se rellenan y las sesiones incompletas se excluyen.

### Open Interest y Max Pain de Cboe
El endpoint `GET /api/options-flow` consulta la cadena SPX retrasada de Cboe, agrega el Open Interest de calls y puts para el vencimiento no expirado más próximo y calcula Max Pain para ese vencimiento. La respuesta se almacena en caché durante cinco minutos; `?refresh=true` solicita una actualización inmediata. El widget está en la pestaña **Cadena de Opciones & CME** y su Max Pain también se muestra en la tabla de muros y en el gráfico. Cboe no publica en esta integración una garantía de tiempo real ni un retraso exacto: usa los datos como referencia retrasada, no como cotización ejecutable.

### Gráfico de precio SPX
El dashboard abre en la pestaña **Cadena de Opciones & CME**. El gráfico recibe Call Wall, Put Wall, Gamma Flip y Max Pain de la misma respuesta de cadena/Cboe que alimenta la tabla. El widget actual aún usa velas SPX/SPY sintéticas con `demo=true`, porque el histórico disponible contiene barras NQ, no SPX/ES. No hay barras ES con volumen ni cotizaciones ES/SPX sincronizadas: Basis ES−SPX, VWAP, Volume Profile/POC/HVN y confluencias permanecen pendientes de un feed real y no se deben interpretar como disponibles.

### Briefing pre-market desde texto
En **Cargar Niveles**, pega un reporte o notas y pulsa **Procesar Texto y Generar Análisis** para obtener el Markdown pre-market. `POST /api/briefing/generate` extrae spot, G-Flip, muros GEX, niveles R/S, contexto overnight, VIX, basis y rango esperado; devuelve advertencias cuando el texto no contiene datos suficientes. Los escenarios requieren spot, G-Flip, Call Wall y Put Wall del instrumento elegido. El Nivel Maestro explícito del texto tiene prioridad; de lo contrario se selecciona entre los niveles estructurales más cercanos al spot, con desempate basado en dirección y punto medio overnight. La conversión a MNQ solo aparece si se dispone de niveles NDX y basis NQ−NDX. El render es local y determinista; no envía el texto a un LLM.

### Envío de briefing a Telegram
El botón **Telegram** envía el Markdown del último análisis pre-market generado mediante `POST /api/telegram/send`. Copia `.env.example` a `.env` en la raíz del proyecto y configura las credenciales de tu bot y chat:
```dotenv
TELEGRAM_BOT_TOKEN=123456789:token_proporcionado_por_BotFather
TELEGRAM_CHAT_ID=123456789
```
El bot debe poder enviar mensajes al chat configurado. No compartas ni subas el archivo `.env`; el token da acceso al bot. Si falta alguna variable, la API devuelve un error claro sin intentar el envío. Los reportes largos se dividen en mensajes de hasta 4.000 caracteres.
También puedes usar el icono de engranaje junto al botón Telegram para guardar ambos valores desde la interfaz. `POST /api/settings/telegram` solo acepta solicitudes locales del mismo origen, actualiza esas dos claves de forma atómica y no devuelve ni registra los secretos.

### Bundle React del dashboard institucional
El dashboard original se sirve desde `web/index.html`; el gráfico de precio, Options Flow, Scorecard, ML y What-If se montan como islas React con estilos aislados. Home incluye el resumen global de CBOE, niveles históricos GEX de DuckDB y order flow ATAS; Noticias y Calendario se mantienen colapsados hasta que se solicitan. Scorecard, ML Insights y What-If permanecen agrupados en el panel Laboratorio. Para generar los assets al ejecutar FastAPI localmente:
```bash
cd web/frontend
npm ci
npm run build:widgets
```
Vite genera un único JS y CSS en `dist-islands/`, servidos por FastAPI bajo `/static`. La imagen Docker del backend construye estos assets automáticamente.

### Señales Quant
`GET /api/strategies/signals` calcula los setups históricos sobre velas de 15 minutos de `market_bars` en DuckDB y los confirma con quote, CVD y DOM en vivo desde ATAS MCP. Cada señal incluye `metrics` con la evidencia estadística (z-score, β, ADF, q-valor, N) y se registra en el diario de señales. Un setup sin confirmación completa se conserva como `alert` (amarillo, “Esperando Confirmación”); solo una cotización utilizable, CVD alineado y desequilibrio DOM a favor permiten una señal `long` o `short`. Pairs Trading NQ/ES requiere confirmación para ambas patas. Las cuatro estrategias son Pairs Trading NQ/ES, estacionalidad, reversión Globex y breakout NQ. Los umbrales son heurísticos y no representan asesoría ni garantía de rendimiento.

### ATAS AI Connect MCP
Copia `.env.example` a `.env` en la raíz y configura `ATAS_MCP_TOKEN` localmente; no compartas ni subas ese archivo. El backend usa el SDK oficial Python `mcp` contra `http://127.0.0.1:4823/mcp` y consulta las herramientas de lectura `market_get_quote` y `market_get_dom`. Si ATAS no anuncia una herramienta CVD dedicada, el backend deriva `CVD = cumulativeAsksVolume - cumulativeBidsVolume`. Un analizador del backend consulta ES/NQ en segundo plano cada 10 segundos, conserva lecturas independientes por símbolo y evalúa el sesgo DOM/CVD sin depender de que el dashboard esté abierto. `GET /api/atas/status?symbol=ES` comprueba la conexión; `GET /api/atas/live?symbol=ES` sirve la última cotización cacheada para la UI, que refresca la vista cada 5 segundos y las señales históricas cada 30 segundos. Si ATAS está cerrado o el token no es válido, las respuestas informan el error sin revelar el token.

#### Pestaña «ATAS en vivo» (`GET /api/atas/live-dashboard?symbol=ES|NQ`)
Pantalla completa con todo lo que ATAS expone como números, refrescada cada 10 s:
- **Velas de 1 min con delta** del gráfico de 1 min del símbolo, CVD, volumen y VWAP de la sesión Globex (desde las 18:00 NY).
- **Exposición de opciones calculada desde la cadena del Options Board de ATAS** (Rithmic): GEX, DEX, Vanna y Charm por strike, Gamma Flip, Call/Put Wall (por GEX y por OI), Max Pain, IV ATM y movimiento esperado 1σ. Si ATAS no envía IV/griegas (mercado cerrado o subyacente sin datos), la IV se resuelve con Black-76 desde el precio de cada opción (mid si hay bid/ask, si no el último). Convención: dealers largos en calls y cortos en puts; es una estimación, no posiciones observadas.
- **Options X-Ray: Hedge Pressure** (cambio de delta de los market makers, separado en parte por precio y parte por flujo de clientes), **Volume Profile & TPO** (POC, value area) y **Big Trades** (precio, lotes, compra/venta).

Requisitos en ATAS: AI Connect (MCP) activo, un gráfico de 1 min del símbolo y, para la exposición, un **Options Board** del subyacente con las series seleccionadas. Los indicadores se localizan por tipo en cualquier gráfico del símbolo. GEX Levels, Strike Profile, Expected Move, Flow Delta, Market State, Icebergs, Sweeps y Stops **no exponen valores por MCP** (solo dibujan): sus equivalentes se calculan aquí desde la cadena o no están disponibles.

Seguridad: el módulo solo usa herramientas de lectura (`READ_ONLY_TOOLS` en `app/ingest/atas_live_provider.py`); no puede enviar órdenes ni cambiar ajustes de ATAS. Los tests bloquean el puerto 4823 para no tocar nunca el ATAS real.

**Grabador**: con la API en marcha, cada 30 s guarda en `data/clean/atas_live.duckdb` (`ATAS_LIVE_DUCKDB_PATH`) una fila por vela nueva en `atas_gex_levels` y `atas_flow`, y el perfil por strike cada 5 min en `atas_gex_strikes`. No graba con el mercado cerrado. Desactívalo con `ATAS_LIVE_RECORDER=0`. Este histórico propio es la base para medir si el precio respeta los niveles GEX y si el Hedge Pressure o el CVD anticipan el movimiento. Además guarda la **cadena bruta** (`atas_option_chain`) para poder recalcular cualquier nivel con un modelo mejor, y el mantenimiento diario graba una instantánea de cierre (`snapshot_kind = daily`) aunque el mercado esté cerrado.

**GEX v2** (pestaña ATAS en vivo): curva gamma (GEX total si el futuro estuviera en cada precio), **zona del flip** (flip recalculado con IV ±20 % y sin el vencimiento cercano; el régimen es *robusto* sólo si el precio queda del mismo lado en todos los escenarios), flip al cierre (charm y vencimientos de hoy fuera), movimiento esperado hasta el cierre de la sesión, GEX por vencimiento (peso del 0DTE) y escalera de nodos freno/acelerador en unidades de movimiento esperado. La hipótesis **H6** (prerregistrada, `GET /api/studies/gex-regime`) mide si el régimen de cierre mejora la previsión HAR-RV de la sesión siguiente; no se evalúa hasta tener 60 sesiones (15 por régimen).

El panel Options X-Ray consulta `GET /api/atas/xray?symbol=ES` (también admite `NQ`). Resuelve el gráfico activo con `workspace_get_overview`, busca los indicadores en `module_get_details` y lee sus valores con `indicators_get_values`; también solicita las ejecuciones recientes con `trades_list`. El filtro de operaciones grandes solo se activa si el esquema MCP anuncia un parámetro compatible. Los valores ausentes o las herramientas no disponibles se muestran como tales, sin datos sustitutos.

### Inicio local en Windows
Ejecuta `Iniciar_Terminal.bat` desde la raíz del proyecto. Activa `.venv`, construye el bundle React, inicia Uvicorn y abre `http://127.0.0.1:8000` cuando `/api/health` responde.

### Mantenimiento diario, copias y calidad de datos
`python -m scripts.daily_maintenance` ejecuta, en este orden y de forma independiente:
1. velas de 1 min de ES/NQ desde ATAS (últimos 5 días, gráfico temporal que se cierra al terminar),
2. serie continua de 15 min (~600 días, ajustada por roll),
3. diario de operaciones,
4. copia de seguridad **consistente y verificada** de todas las bases de datos (DuckDB con `COPY FROM DATABASE`, SQLite con su API de backup; se comparan filas tabla a tabla) en `BACKUP_DIR` (por defecto `%USERPROFILE%\TradingQuantBackups`, fuera de OneDrive), conservando las 14 últimas,
5. controles de calidad (actualidad en minutos de mercado del calendario CME, OHLC coherente, saltos anómalos, cobertura, coherencia market_bars/atas_bars, rolls, grabador en vivo, diario, copias, ubicación en OneDrive), guardados en `data/clean/quality/`.

Con `--notify` envía una alerta por Telegram solo si algo falla; `--skip-atas` hace solo copia y controles. El panel «Salud de datos» de la pestaña Backtesting muestra el estado y el último mantenimiento (`GET /api/health/data`).

Para programarlo todos los días (sin permisos de administrador): `powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1` (por defecto a las 17:30 hora local; ATAS debe estar abierto para importar). Se elimina con `-Remove`.

### Cadena de opciones (pestaña 2)

Calculada con la cadena real del Options Board de ATAS (ES o NQ; Rithmic = datos de CME): GEX del día y total, zero gamma, muros por gamma y por open interest, max pain, IV ATM, straddle, P/C, skew 25Δ, perfil por strike, curva gamma, estructura de IV y OI por strike con equivalentes SPX/SPY por basis teórico de carry. Si ATAS no envía la cadena, la pestaña lo dice (HTTP 503) en lugar de mostrar números. Los antiguos clientes «calibrados» de Yahoo y CME devolvían cifras fijas copiadas de capturas (spot 7.592,40, GEX +3.002 M…) y se eliminaron. Los análogos usan sesiones reales de ES (volatilidad realizada) y el régimen gamma grabado; se descartan grupos con menos de 10 sesiones.

### Análisis diario por Telegram

`python -m scripts.send_brief` envía el análisis (GEX en vivo de ATAS, plan de volatilidad HAR, guardián de sesión); `--dry-run` sólo lo muestra. `scripts\install_brief_task.ps1` lo programa de lunes a viernes a las 09:00 de Nueva York (tarea «TradingQuant - Analisis apertura NY», registro en `data/clean/quality/brief.log`): como Windows programa en hora local y Nueva York cambia de horario, la tarea se lanza en las dos horas locales posibles y sólo envía la que cae a las 9 NY, una vez al día. El guardián avisa además por Telegram cuando una cuenta llega a PARAR mientras la API está en marcha (`GUARD_TELEGRAM=0` lo desactiva).

### Revisión de la sesión

Panel en Home y `python -m scripts.send_review` (`--day`, `--dry-run`). El mantenimiento diario se ejecuta a las 16:15 (tras el cierre, normalmente aún con ATAS conectado) y a las 17:30 de respaldo; importa el diario y las velas y guarda la revisión del día. La tarea «TradingQuant - Revision de la sesion» (`scripts\install_review_task.ps1`, lunes a viernes 18:00) sólo la envía por Telegram, así que funciona en redes que bloquean la conexión de ATAS; si la laptop está apagada se envía al encenderla y, si Telegram falla, reintenta cada 30 min. Los días sin operaciones no envía nada.

## Estructura del Proyecto
- `app/briefing/`: Contrato de datos `BriefingContext` Pydantic v2 y validaciones probabilísticas.
- `app/ingest/`: Parsers para formato GEX Levels V4 (pipe-delimited), CSV manual y texto de confluencias de griegas (5G/7G/8G).
- `app/quant/`: Evaluación de calidad de datos, análisis de escenarios, señales deterministas y estrategias Quant.
- `app/storage/`: Capa inmutable cruda (`data/raw/`), analítica columnar (`DuckDB`) y estado relacional (`SQLite`).
- `config/`: Configuración del sistema (`settings.yaml`) y reglas de riesgo declarativas (`risk_flags.yaml`).
- `docs/`: Esquema JSON (`briefing_context.schema.json`), fórmulas matemáticas explícitas (`formulas.md`), y ADRs (`docs/adr/`).
- `tests/`: Batería de pruebas unitarias, fixtures golden reales (6-nov-2026) y tests de esquemas.
