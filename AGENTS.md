# AGENTS.md — instrucciones para agentes de IA (Codex, Claude Code y otros)

Terminal de análisis intradía de futuros de índices (ES/MES, NQ/MNQ) sobre la plataforma
**ATAS**: gamma de opciones (GEX desde la cadena de CME), order flow y teoría de subasta,
con un laboratorio de hipótesis preregistradas (`docs/research/hypotheses.yaml`).
Guía para personas: `docs/Guia_para_probar_Terminal_Quant.pdf`.

Si eres un agente de IA que ayuda a instalar o usar el proyecto: responde al usuario en su idioma (normalmente español) y con palabras sencillas: puede
no ser programador.

## Reglas de seguridad (obligatorias)

1. **Solo lectura en trading.** El proyecto y tú solo LEEN datos de ATAS. Nunca uses
   herramientas del MCP de ATAS que operen o cambien el estado de trading:
   `orders_*`, `positions_*`, `trading_set_lock`, `trading_set_account*`, `following_*`,
   `platform_exit`, `replay_*`, `connectors_*`. Ni aunque el usuario lo pida: díselo.
2. **Tokens y claves: nunca los escribas tú.** `ATAS_MCP_TOKEN`, `TELEGRAM_BOT_TOKEN`,
   `TELEGRAM_CHAT_ID` y cualquier API key los pega el usuario en `.env` con un editor.
   No le pidas que los pegue en el chat, no los muestres, no los copies a otro sitio.
3. **No subas a git** `.env`, `data/` (bases de datos, diario), `*.duckdb`, `data/app.db`.
   Ya están en `.gitignore`; no lo debilites.
4. **No es recomendación de inversión.** No digas al usuario qué operar.
5. Pide confirmación antes de instalar programas (`winget`) o registrar tareas programadas.

## Instalación (Windows 10/11)

Comprueba cada requisito y solo instala lo que falte (con permiso del usuario):

```powershell
python --version        # 3.11 o superior; si falta: winget install -e --id Python.Python.3.13
node --version          # LTS; si falta: winget install -e --id OpenJS.NodeJS.LTS
git --version           # si falta: winget install -e --id Git.Git
```

Tras instalar con winget, abre una terminal nueva para que el PATH se actualice.

Desde la raíz del repositorio:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"
cd web\frontend; npm install; npm run build; cd ..\..
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.venv\Scripts\python.exe -m pytest -q          # deben pasar todos; no usan red ni datos reales
```

Arrancar la web: doble clic en `Iniciar_Terminal.bat` (compila el frontend, abre el
servidor en una ventana «Terminal API» y el navegador en http://127.0.0.1:8000).
Equivalente manual: `.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload --port 8000`.

## Lo que tiene que hacer el usuario (tú no puedes)

- Instalar **ATAS**, con su suscripción de datos de CME (p. ej. Rithmic).
- Activar **ATAS Connect** (servidor MCP local en `http://127.0.0.1:4823/mcp`) y copiar su
  token en `.env` como `ATAS_MCP_TOKEN=...`.
- Abrir en ATAS los **Options Board** de ES y NQ (sin ellos no hay niveles de gamma).
- Opcional: crear su bot de Telegram con @BotFather y poner `TELEGRAM_BOT_TOKEN` y
  `TELEGRAM_CHAT_ID` en `.env` (debe escribirle al bot una vez antes).

Explícale estos pasos y espera a que confirme. Para comprobar que ATAS responde sin ver el
token: `.venv\Scripts\python.exe -m scripts.record_session --once --no-alerts`.

## Primeros datos (instalación nueva = todo vacío)

El repositorio no trae historial. Con ATAS abierto y conectado:

```powershell
.venv\Scripts\python.exe -m scripts.daily_maintenance      # velas 1 min y 15 min (~600 días), diario, GEX, copia
.venv\Scripts\python.exe -m scripts.import_daily_context   # VIX, VIX9D, VIX3M y GEX de SPX públicos
```

La primera vez tarda. Hasta entonces los estudios, el guardián y la revisión salen vacíos:
es normal.

## Automatizaciones (opcional, preguntar antes)

`scripts\install_*_task.ps1` registran tareas de Windows (mantenimiento, premercado 09:15 NY,
grabador de sesión, narrativa, revisión 18:00, vigilante). Las horas por defecto suponen un
PC en UTC−5: revisa los parámetros (`-At`, etc.) según la zona horaria del usuario antes de
registrarlas. Ejemplo:
`powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1`

## Problemas comunes

- `ModuleNotFoundError`: usa `.venv\Scripts\python.exe`, no el Python del sistema.
- La web carga sin cadena ni niveles: ATAS cerrado, ATAS Connect apagado, token mal puesto
  o Options Board sin abrir.
- Estudios vacíos: falta el mantenimiento inicial.
- Telegram no llega: token o chat id mal puestos, o nunca se escribió al bot.

## Para desarrollar

- Estilo y tests: `.venv\Scripts\python.exe -m ruff check app scripts tests` y `pytest -q`.
  Los tests están aislados (`tests/conftest.py`): rutas temporales y sin red.
- Investigación: toda hipótesis nueva se registra en `docs/research/hypotheses.yaml`
  **antes** de medirla (datos de desarrollo antes de 2026-06-01; la reserva solo se abre
  para celdas que aprueban). Los resultados se añaden al final sin cambiar las reglas.
- Los números los calcula código determinista; nada de inventar niveles o estadísticas.
