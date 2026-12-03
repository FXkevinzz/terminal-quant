"""
FastAPI Backend Application for the Macro-Quantitative Options Terminal.
Exposes REST endpoints for:
- Current and historical briefings.
- Real-time what-if simulation.
- Read-only quant chat.
- Manual file upload and level parsing with editable preview.
- System health and data freshness semaphores.
- Serves the Single-Page Interactive Trading Dashboard.
"""

import asyncio
import os
import ipaddress
import json
import logging
import math
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Mapping, Optional
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import duckdb
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from app.api.chat_tools import QuantChatEngine
from app.api.security import allowed_hosts, allowed_origins, build_origin_guard
from app.api.what_if import WhatIfRequest, simulate_what_if
from app.backtest.custom_json_parser import CustomJsonBacktestEngine
from app.briefing.generator import BriefingGenerator
from app.briefing.post_close_evaluator import evaluate_session
from app.briefing.schemas import (
    BiasLabel,
    BiasSummary,
    BasisQuote,
    BriefingContext,
    DataHealth,
    GammaRegime,
    ImpliedMove,
    InstrumentLevels,
    MarketRegime,
    OverallHealthStatus,
    PriceLevel,
    SessionType,
)
from app.briefing.workflow import BriefingWorkflow
from app.ingest.atas_mcp_provider import (
    ATAS_MCP_ENV_PATH,
    AtasMcpError,
    AtasMcpProvider,
    load_atas_mcp_environment,
)
from app.ingest.atas_xray_provider import AtasXRayProvider
from app.ingest.gex_levels_parser import parse_gex_levels_v4_line
from app.ingest.text_briefing_parser import TextBriefingExtraction, parse_text_briefing
from app.ingest.free_apis.cboe_provider import (
    CboeOptionsProvider,
    CboeProviderError,
    OptionsFlowSummary,
)
from app.ingest.manual_csv_parser import (
    parse_confluence_text,
    parse_manual_csv,
    parse_multi_instrument_confluence_text,
)
from app.quant.analog_library import AnalogLibraryEngine, AnalogQuery
from app.quant.atas_analyzer import AtasAnalyzer
from app.quant.atas_live import AtasLiveService, recorder_enabled
from app.quant.peer_comparator import compare_terminal_vs_senior
from app.quant.scorecard import compute_scorecard
from app.quant.scenarios import generate_pre_market_scenarios
from app.quant.signal_journal import evaluate_journal, record_signals
from app.quant.trade_journal import analyze, enrich, load_saved_items, normalize
from app.quant.source_contrast import SourceContrastEngine
from app.quant.strategy_backtest import (
    STRATEGY_GENERATORS,
    CostModel,
    StrategyBacktestResult,
    build_regime_lookup,
    equity_curve,
    load_backtest_bars,
    regime_breakdown,
    run_strategy_backtest,
    summarize,
)
from app.quant.strategies import (
    QuantStrategyEngine,
    apply_atas_confirmation,
    generate_live_order_flow_signal,
)
from app.ingest.macro_news import MacroNewsEngine
from app.notifications.telegram_service import (
    TelegramConfigurationError,
    TelegramDeliveryError,
    TelegramSettingsError,
    save_telegram_credentials,
    send_telegram_message,
)
from app.quant.journal import Scorecard
from app.briefing.reference_context import get_golden_briefing_context_20261106
from app.storage.db import (
    DUCKDB_PATH,
    SQLITE_DB_PATH,
    get_trade_records,
    init_storage,
    load_active_context,
    save_active_context,
)


logger = logging.getLogger(__name__)
atas_analyzer = AtasAnalyzer()
atas_live_service = AtasLiveService(record=recorder_enabled())


def log_atas_mcp_configuration():
    if load_atas_mcp_environment():
        logger.info(
            "ATAS_MCP_TOKEN disponible desde la configuración local (valor oculto); archivo: %s",
            ATAS_MCP_ENV_PATH,
        )
    else:
        logger.warning(
            "ATAS_MCP_TOKEN no disponible; revisa el archivo .env de la raíz: %s",
            ATAS_MCP_ENV_PATH,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    log_atas_mcp_configuration()
    tasks = [
        asyncio.create_task(atas_analyzer.run(), name="atas-order-flow-analyzer"),
    ]
    if recorder_enabled():
        tasks.append(asyncio.create_task(atas_live_service.run(), name="atas-live-recorder"))
    from app.quant.session_guard import alerts_enabled, default_watcher

    if alerts_enabled():
        tasks.append(asyncio.create_task(default_watcher().run(), name="session-guard-telegram"))
    if signal_ledger_enabled():
        tasks.append(asyncio.create_task(signal_ledger_loop(), name="signal-ledger"))
        # H8/H9 take ~40 s the first time: compute them in the background at startup.
        tasks.append(asyncio.create_task(asyncio.to_thread(_warm_signal_studies), name="warm-studies"))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="Terminal Macro-Cuantitativa de Opciones",
    version="0.1.0",
    description="Backend API y Dashboard para Trader Intradía de Índices (NQ, ES, SPX, QQQ)",
    lifespan=lifespan,
)

_ALLOWED_ORIGINS = allowed_origins()
# Starlette runs the last-added middleware first: CORS answers preflights,
# then the Host check, then the origin guard for state-changing requests.
app.middleware("http")(build_origin_guard(_ALLOWED_ORIGINS))
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts())
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.mount(
    "/static",
    StaticFiles(directory=Path("web/frontend/dist-islands"), check_dir=False),
    name="dashboard-assets",
)

# Initialize storage on startup
init_storage()

def _load_initial_context() -> tuple[BriefingContext, str]:
    """Restore the last saved working context, or fall back to the reference demo."""
    stored = load_active_context()
    if stored:
        try:
            return BriefingContext.model_validate_json(stored), "persisted"
        except ValueError:
            logger.warning("El contexto guardado no es válido; se ignora.", exc_info=True)
    logger.warning(
        "No hay contexto activo guardado: se usa el contexto de referencia del "
        "2026-11-06 (datos de demostración, no de mercado actual)."
    )
    return get_golden_briefing_context_20261106(), "reference"


# Active in-memory context: last saved working context, else the reference demo.
# CONTEXT_SOURCE tells clients which one they are looking at.
CURRENT_CONTEXT, CONTEXT_SOURCE = _load_initial_context()
workflow = BriefingWorkflow()
generator = BriefingGenerator()
strategy_engine = QuantStrategyEngine()
NEW_YORK = ZoneInfo("America/New_York")
MAX_FUTURES_TICK_AGE_SECONDS = 300


class ChatQueryRequest(BaseModel):
    query: str


class TransitionRequest(BaseModel):
    action: str  # review, approve, send
    user: str = "trader"


class WhatIfApiRequest(BaseModel):
    spot: Optional[float] = None
    vix: Optional[float] = None
    vix3m: Optional[float] = None
    basis: Optional[float] = None


class WhatIfCalculateRequest(BaseModel):
    nq_price: float = Field(gt=0)
    gex: float = Field(ge=-100, le=100)
    vix: float = Field(ge=10, le=80)


class TelegramSendRequest(BaseModel):
    markdown: str = Field(min_length=1)


class TelegramSettingsRequest(BaseModel):
    token: SecretStr
    chat_id: str = Field(min_length=1, max_length=128)


@app.get("/api/health")
def get_system_health():
    """
    Returns data health semaphores and system status.
    """
    return {
        "status": "online",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall_health": CURRENT_CONTEXT.data_health.overall.value,
        "sources": [s.model_dump() for s in CURRENT_CONTEXT.data_health.per_source],
        "active_flags": CURRENT_CONTEXT.bias.flags,
        "context": {
            "source": CONTEXT_SOURCE,
            "report_id": CURRENT_CONTEXT.report_id,
            "generated_at": CURRENT_CONTEXT.generated_at.isoformat(),
        },
    }


@app.get("/api/atas/status")
async def get_atas_status(symbol: str = Query(default="ES", min_length=1, max_length=32)):
    """Return local ATAS MCP connectivity and a recent quote, without exposing credentials."""
    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        quote = await AtasMcpProvider().get_quote(symbol=symbol.strip().upper())
    except AtasMcpError as exc:
        return {
            "connected": False,
            "status": "disconnected",
            "quote": None,
            "error": {"code": exc.code, "message": str(exc)},
            "checked_at": checked_at,
        }
    return {
        "connected": True,
        "status": "connected",
        "quote": quote,
        "error": None,
        "checked_at": checked_at,
    }


@app.get("/api/atas/live")
async def get_atas_live(symbol: str = Query(default="ES", min_length=1, max_length=32)):
    """Return the latest cached ATAS quote without opening another MCP session."""
    normalized_symbol = symbol.strip().upper()
    checked_at = datetime.now(timezone.utc).isoformat()
    snapshot = atas_analyzer.latest_snapshots.get(normalized_symbol)
    quote = snapshot.get("quote") if snapshot else None
    if not isinstance(quote, Mapping):
        symbol_summary = atas_analyzer.summary()["symbols"].get(normalized_symbol, {})
        error = symbol_summary.get("error") or atas_analyzer.connection_error
        return {
            "connected": False,
            "status": "unavailable",
            "symbol": normalized_symbol,
            "last": None,
            "best_bid": None,
            "best_ask": None,
            "checked_at": checked_at,
            "error": {
                "code": "quote_unavailable",
                "message": error or "Esperando la primera lectura MCP de ATAS.",
            },
        }

    return {
        "connected": True,
        "status": "connected",
        "symbol": normalized_symbol,
        "last": quote.get("last"),
        "best_bid": quote.get("best_bid"),
        "best_ask": quote.get("best_ask"),
        "cumulative_bids_volume": quote.get("cumulative_bids_volume"),
        "cumulative_asks_volume": quote.get("cumulative_asks_volume"),
        "cvd": quote.get("cvd"),
        "checked_at": checked_at,
        "error": None,
    }


@app.get("/api/atas/xray")
async def get_atas_xray(
    symbol: str = Query(default="ES", min_length=1, max_length=32),
):
    """Return custom X-Ray indicator values and recent ATAS trades."""
    normalized_symbol = symbol.strip().upper()
    if normalized_symbol not in {"ES", "NQ"}:
        raise HTTPException(status_code=422, detail="symbol debe ser ES o NQ.")
    try:
        return await AtasXRayProvider().get_xray_snapshot(
            symbol=normalized_symbol,
            trade_limit=10,
        )
    except AtasMcpError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/atas/live-dashboard")
async def get_atas_live_dashboard(
    symbol: str = Query(default="ES", pattern="^(ES|NQ)$"),
    refresh: bool = False,
):
    """Everything ATAS exposes as numbers for one symbol, refreshed at most every 10 s.

    Bars with delta, session CVD/VWAP, X-Ray Hedge Pressure, Volume Profile,
    big trades and the dealer exposure (GEX/DEX/VEX/CEX, gamma flip, walls,
    max pain, expected move) computed from the Options Board chain.
    """
    return await atas_live_service.get(symbol, force=refresh)


@app.get("/api/strategies/signals")
async def get_strategy_signals():
    """Combine DuckDB setups with the shared cached ATAS confirmation snapshot."""
    signals = strategy_engine.generate_signals()
    symbols = {"ES", "NQ"}
    for signal in signals:
        if signal.strategy == "pairs_trading":
            symbols.update(("ES", "NQ"))
        elif signal.symbol and signal.symbol.upper() in {"ES", "NQ"}:
            symbols.add(signal.symbol.upper())

    all_snapshots = atas_analyzer.latest_snapshots
    snapshots = {
        symbol: snapshot
        for symbol, snapshot in all_snapshots.items()
        if symbol in symbols and snapshot is not None
    }
    connection_error = atas_analyzer.connection_error

    confirmed_signals = apply_atas_confirmation(
        signals,
        snapshots,
        connection_error=connection_error,
    )
    try:
        record_signals(
            signals, confirmed_signals, getattr(strategy_engine, "last_bars", [])
        )
    except sqlite3.Error:
        logger.warning("No se pudo registrar el diario de señales.", exc_info=True)
    order_flow_signals = [
        signal
        for symbol in sorted(symbols)
        if (
            signal := generate_live_order_flow_signal(
                symbol,
                snapshots.get(symbol),
            )
        )
        is not None
    ]
    market_data_errors = []
    symbol_errors: dict[str, list[str]] = {}
    if connection_error:
        market_data_errors.append(connection_error)
    required_symbols = {
        signal.symbol.upper()
        for signal in signals
        if signal.symbol and signal.symbol.upper() in {"ES", "NQ"}
    }
    if any(signal.strategy == "pairs_trading" for signal in signals):
        required_symbols.update(("ES", "NQ"))
    for symbol, snapshot in snapshots.items():
        if symbol not in required_symbols:
            continue
        errors = snapshot.get("errors", {})
        if isinstance(errors, Mapping):
            symbol_messages = [
                f"{category.upper()}: {message}"
                for category, message in errors.items()
                if message
            ]
            if symbol_messages:
                symbol_errors[symbol] = symbol_messages
                if symbol == "ES":
                    market_data_errors.extend(
                        f"{symbol} {message}" for message in symbol_messages
                    )
    analyzer_symbols = atas_analyzer.summary().get("symbols", {})
    if isinstance(analyzer_symbols, Mapping):
        for symbol in required_symbols.difference(snapshots):
            symbol_state = analyzer_symbols.get(symbol)
            message = (
                symbol_state.get("error")
                if isinstance(symbol_state, Mapping)
                else None
            )
            if not message:
                continue
            symbol_errors.setdefault(symbol, [str(message)])
            if symbol == "ES" and not connection_error:
                market_data_errors.append(f"ES {message}")
    return {
        "signals": [
            signal.model_dump(mode="json")
            for signal in (*confirmed_signals, *order_flow_signals)
        ],
        "market_data_error": "; ".join(dict.fromkeys(market_data_errors)) or None,
        "symbol_errors": symbol_errors,
    }


def _latest_historical_gex_levels() -> tuple[dict[str, Any] | None, str | None]:
    connection = None
    try:
        connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        row = connection.execute(
            """
            SELECT spot, put_wall, call_wall, gamma_flip,
                   COALESCE(received_at, timestamp) AS as_of
            FROM gex_snapshots
            WHERE UPPER(unit) = 'SPX'
              AND (spot IS NOT NULL OR put_wall IS NOT NULL OR call_wall IS NOT NULL)
            ORDER BY as_of DESC NULLS LAST
            LIMIT 1
            """
        ).fetchone()
    except duckdb.Error as exc:
        logger.warning("Historical GEX levels are unavailable: %s", exc)
        return None, "No se pudieron leer niveles históricos de DuckDB."
    finally:
        if connection is not None:
            connection.close()

    if row is None:
        return None, None
    spot, put_wall, call_wall, gamma_flip, as_of = row
    return {
        "spot": spot,
        "put_wall": put_wall,
        "call_wall": call_wall,
        "gamma_flip": gamma_flip,
        "as_of": as_of.isoformat() if isinstance(as_of, datetime) else None,
    }, None


@app.get("/api/summary/global")
def get_global_summary():
    """Combine cached ATAS flow with Cboe Max Pain and the latest DuckDB GEX snapshot."""
    historical_levels, historical_error = _latest_historical_gex_levels()
    cboe_max_pain = None
    cboe_expiry = None
    cboe_error = None
    try:
        cboe_summary = cboe_options_provider.get_summary()
    except CboeProviderError as exc:
        logger.warning("Cboe Max Pain is unavailable for global summary: %s", exc)
        cboe_error = "CBOE Max Pain no disponible."
    else:
        cboe_max_pain = cboe_summary.max_pain
        cboe_expiry = cboe_summary.expiry.isoformat()

    atas_summary = atas_analyzer.summary()
    es_flow = atas_summary["symbols"]["ES"]
    bias = es_flow["bias"]
    spot = historical_levels.get("spot") if historical_levels else None
    put_wall = historical_levels.get("put_wall") if historical_levels else None
    price_above_put_wall = (
        spot > put_wall
        if isinstance(spot, (int, float))
        and isinstance(put_wall, (int, float))
        and spot != put_wall
        else None
    )
    max_pain_above_spot = (
        cboe_max_pain > spot
        if isinstance(cboe_max_pain, (int, float))
        and isinstance(spot, (int, float))
        and cboe_max_pain != spot
        else None
    )

    bullish = (
        price_above_put_wall is True
        and max_pain_above_spot is True
        and bias["direction"] == "bullish"
    )
    bearish = (
        price_above_put_wall is False
        and max_pain_above_spot is False
        and bias["direction"] == "bearish"
    )
    if bullish:
        status, label = "green", "CONFLUENCIA ALCISTA"
    elif bearish:
        status, label = "red", "CONFLUENCIA BAJISTA"
    else:
        status, label = "yellow", "CONFLUENCIA MIXTA / INCOMPLETA"

    details = []
    if price_above_put_wall is True:
        details.append("Precio histórico sobre Put Wall")
    elif price_above_put_wall is False:
        details.append("Precio histórico bajo Put Wall")
    if max_pain_above_spot is True:
        details.append("Max Pain arriba")
    elif max_pain_above_spot is False:
        details.append("Max Pain no está arriba")
    if bias["direction"] == "bullish":
        details.append("CVD positivo y DOM comprador")
    elif bias["direction"] == "bearish":
        details.append("CVD negativo y DOM vendedor")
    elif bias["status"] == "divergent":
        details.append("CVD y DOM divergen")

    warnings = [
        warning
        for warning in (historical_error, cboe_error, es_flow["error"])
        if warning
    ]
    return {
        "status": status,
        "label": label,
        "summary": "; ".join(details) if details else "Esperando fuentes de datos.",
        "checked_at": atas_summary["checked_at"],
        "sources": {
            "cboe": {
                "max_pain": cboe_max_pain,
                "expiry": cboe_expiry,
                "available": cboe_max_pain is not None,
            },
            "duckdb": {
                "levels": historical_levels,
                "available": historical_levels is not None,
            },
            "atas": {
                "connected": atas_summary["connected"],
                "bias": bias,
                "available": bias["status"] != "unavailable",
            },
        },
        "warnings": warnings,
    }


@app.get("/api/briefings/latest")
def get_latest_briefing():
    """
    Returns the latest generated briefing.
    """
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM briefings ORDER BY generated_at DESC LIMIT 1")
        row = cur.fetchone()
        if row:
            return dict(row)

    # Fallback to generating one
    res = generator.generate(CURRENT_CONTEXT, use_llm=False)
    return res


@app.post("/api/briefings/generate")
def generate_new_briefing(use_llm: bool = False):
    """
    Generates a fresh briefing from CURRENT_CONTEXT.
    """
    res = generator.generate(CURRENT_CONTEXT, use_llm=use_llm)
    return res


@app.post("/api/briefings/{report_id}/transition")
def transition_briefing(report_id: str, req: TransitionRequest):
    """
    Handles briefing lifecycle: draft -> reviewed -> approved -> sent.
    """
    action = req.action.lower()
    if action == "review":
        ok = workflow.mark_reviewed(report_id, user=req.user)
    elif action == "approve":
        ok = workflow.approve_briefing(report_id, user=req.user)
    elif action == "send":
        ok = workflow.mark_sent(report_id, channel="telegram")
    else:
        raise HTTPException(status_code=400, detail=f"Invalid action '{action}'")

    if not ok:
        raise HTTPException(status_code=400, detail="Transition rejected by workflow rules.")

    return {"status": "success", "action": action, "report_id": report_id}


@app.post("/api/telegram/send")
def api_send_telegram_message(req: TelegramSendRequest):
    """Send a generated pre-market Markdown report to the configured Telegram chat."""
    if not req.markdown.strip():
        raise HTTPException(status_code=400, detail="El contenido Markdown está vacío.")
    try:
        messages_sent = send_telegram_message(req.markdown)
    except TelegramConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TelegramDeliveryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "sent", "messages_sent": messages_sent}


def _is_local_settings_request(request: Request) -> bool:
    client_host = request.client.host if request.client else ""
    try:
        if not ipaddress.ip_address(client_host).is_loopback:
            return False
    except ValueError:
        return False

    origin = request.headers.get("origin")
    if origin:
        parsed_origin = urlsplit(origin)
        request_host = request.headers.get("host", "")
        if (
            parsed_origin.scheme not in {"http", "https"}
            or parsed_origin.netloc.lower() != request_host.lower()
        ):
            return False

    fetch_site = request.headers.get("sec-fetch-site")
    return fetch_site in (None, "same-origin", "none")


@app.post("/api/settings/telegram")
def api_save_telegram_settings(
    req: TelegramSettingsRequest,
    request: Request,
):
    """Save Telegram credentials to the local .env without returning the values."""
    if not _is_local_settings_request(request):
        raise HTTPException(
            status_code=403,
            detail="La configuración de Telegram solo se puede guardar desde este equipo.",
        )
    try:
        save_telegram_credentials(
            req.token.get_secret_value(),
            req.chat_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TelegramSettingsError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "saved", "configured": True}


@app.get("/api/instruments/{symbol}/levels")
def get_instrument_levels(symbol: str):
    """
    Returns levels for symbol.
    """
    sym = symbol.upper()
    inst = CURRENT_CONTEXT.instruments.get(sym)
    if not inst:
        raise HTTPException(status_code=404, detail=f"Instrument {sym} not found.")
    return inst.model_dump()


@app.post("/api/what-if/simulate")
def api_what_if_simulate(req: WhatIfApiRequest):
    """
    Simulates market changes through the quant engine.
    """
    wi_req = WhatIfRequest(spot=req.spot, vix=req.vix, vix3m=req.vix3m, basis=req.basis)
    res = simulate_what_if(CURRENT_CONTEXT, wi_req)
    return res


@app.post("/api/what-if/calculate")
def api_what_if_calculate(req: WhatIfCalculateRequest):
    """Recalculate the NQ-proxy scenario and bias for slider inputs."""
    if "NDX" not in CURRENT_CONTEXT.instruments:
        raise HTTPException(
            status_code=503,
            detail="NDX reference levels are unavailable for the NQ proxy.",
        )

    if req.gex > 0:
        gamma_regime = GammaRegime.POSITIVE
    elif req.gex < 0:
        gamma_regime = GammaRegime.NEGATIVE
    else:
        gamma_regime = GammaRegime.NEUTRAL

    result = simulate_what_if(
        CURRENT_CONTEXT,
        WhatIfRequest(
            spot=req.nq_price,
            vix=req.vix,
            instrument="NDX",
            gamma_regime=gamma_regime,
        ),
    )
    if result.bias_score >= 15:
        scenario = "A"
    elif result.bias_score <= -15:
        scenario = "B"
    else:
        scenario = "C"

    return {
        "scenario": scenario,
        "bias_score": result.bias_score,
        "bias_label": result.bias_label,
        "bias_confidence": result.bias_confidence,
        "simulated_nq_price": result.simulated_spot,
        "simulated_gex": req.gex,
        "simulated_vix": result.simulated_vix,
        "term_structure": result.term_structure,
        "recommended_size": result.recommended_size,
        "active_flags": result.active_flags,
        "summary_impact": result.summary_impact,
    }


@app.post("/api/chat")
@app.post("/api/chat/query")
def api_quant_chat(req: ChatQueryRequest):
    """
    Read-only chat calling quant tools.
    """
    chat_eng = QuantChatEngine(CURRENT_CONTEXT)
    answer = chat_eng.process_query(req.query)
    return {"query": req.query, "response": answer}


@app.post("/api/upload/levels")
async def upload_levels(file: UploadFile = File(...)):
    """
    Accepts CSV or text levels file, parses, and returns preview.
    """
    content = await file.read()
    text = content.decode("utf-8")

    if "," in text and "instrument" in text.lower():
        levels, errors = parse_manual_csv(text)
    else:
        now = datetime.now(timezone.utc)
        levels = parse_confluence_text(text, default_instrument="NDX", ref_timestamp=now)
        errors = []

    return {
        "filename": file.filename,
        "parsed_count": len(levels),
        "errors": errors,
        "preview": [lvl.model_dump() for lvl in levels[:20]],
    }


class UploadTextRequest(BaseModel):
    text: str
    default_instrument: str = "SPX"


class BriefingGenerateRequest(BaseModel):
    text: str = Field(min_length=1)
    default_instrument: str = "SPX"
    mnq_basis: Optional[float] = None


def _report_id(now: datetime) -> str:
    local = now.astimezone(NEW_YORK)
    return f"BRF-{local:%Y%m%d}-PRE-{local:%H%M}"


def _day_context(base: BriefingContext, now: datetime, keep: set[str]) -> tuple[BriefingContext, list[str]]:
    """Context for today's report.

    Same New York day: keep everything and re-stamp it. Another day: start
    clean -- facts that belong to that day (VIX, closes, events, scenarios,
    bias, narrative inputs) are dropped and only the instruments being
    uploaded now are kept (their old price is used only to split supports
    from resistances until a new price arrives).
    """
    notes: list[str] = []
    same_day = base.generated_at.astimezone(NEW_YORK).date() == now.astimezone(NEW_YORK).date()
    if same_day:
        return base.model_copy(update={"report_id": _report_id(now), "generated_at": now}), notes
    instruments = {symbol: base.instruments[symbol] for symbol in keep if symbol in base.instruments}
    for symbol, inst in instruments.items():
        notes.append(
            f"{symbol}: sin precio nuevo en el texto; se usa el del {inst.spot_ts.astimezone(NEW_YORK):%d-%m} "
            f"({inst.spot:,.2f}) sólo para separar soportes y resistencias."
        )
    fresh = BriefingContext(
        report_id=_report_id(now),
        generated_at=now,
        session=SessionType.PREMARKET,
        data_health=DataHealth(overall=OverallHealthStatus.DEGRADED),
        regime=MarketRegime(gamma_regime=GammaRegime.NEUTRAL),
        bias=BiasSummary(score=0, label=BiasLabel.NEUTRAL, confidence=0),
        instruments=instruments,
        warnings=["Niveles cargados a mano: la frescura de las cotizaciones no está verificada."],
    )
    return fresh, notes


@app.post("/api/upload/text")
def upload_raw_text(req: UploadTextRequest):
    """
    Accepts raw text pasted directly by the user:
    - GEX Levels V4 pipe-delimited snapshots (SPX|V=4|UNIT=SPX|...)
    - Multi-instrument confluence text (NDX, SPX with quotes)
    - Unquoted lines (PRECIO DESCRIPCION)
    Starts (or updates) today's report with these levels and regenerates the briefing.
    """
    global CURRENT_CONTEXT, CONTEXT_SOURCE
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto de niveles está vacío.")

    now = datetime.now(timezone.utc)
    parsed_by_inst: Dict[str, List[PriceLevel]] = {}
    snapshots = []

    # 1. GEX Levels V4 pipe strings (carry their own spot, walls and regime)
    if "|" in text and ("V=" in text or "SPOT=" in text or "PW=" in text or "CW=" in text):
        for line in text.splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            try:
                snap = parse_gex_levels_v4_line(line)
            except Exception:
                continue
            unit = snap.unit.upper()
            parsed_by_inst.setdefault(unit, []).extend(snap.to_price_levels())
            snapshots.append(snap)

    # 2. Multi-instrument confluence format
    if not parsed_by_inst:
        parsed_by_inst = parse_multi_instrument_confluence_text(
            text, default_instrument=req.default_instrument, ref_timestamp=now
        )

    # 3. Single block confluence
    if not parsed_by_inst:
        single_levels = parse_confluence_text(text, default_instrument=req.default_instrument, ref_timestamp=now)
        if single_levels:
            parsed_by_inst = {req.default_instrument.upper(): single_levels}

    # 4. Unquoted lines: e.g. 7350 Put Wall / 7500 Call Wall
    if not parsed_by_inst:
        import re
        fallback_levels = []
        for line in text.splitlines():
            line = line.strip()
            m = re.match(r'^\s*([0-9]+(?:\.[0-9]+)?)\s+(.+)$', line)
            if m:
                p = float(m.group(1))
                d = m.group(2).strip()
                l_type = "technical"
                if "call wall" in d.lower():
                    l_type = "call_wall"
                elif "put wall" in d.lower():
                    l_type = "put_wall"
                elif "max pain" in d.lower():
                    l_type = "max_pain"
                fallback_levels.append(
                    PriceLevel(
                        price=p,
                        type=l_type,
                        source="manual_unquoted",
                        ts=now,
                        strength=4 if "wall" in d.lower() else 3,
                        description=d,
                    )
                )
        if fallback_levels:
            parsed_by_inst = {req.default_instrument.upper(): fallback_levels}

    if not parsed_by_inst:
        raise HTTPException(
            status_code=400,
            detail="No se reconocieron niveles válidos. Formatos soportados: GEX Levels V4 (|), Confluencias (PRECIO \"DESCRIPCIÓN\") o lista libre (PRECIO DESCRIPCIÓN).",
        )

    with_spot = {snap.unit.upper() for snap in snapshots}
    context, notes = _day_context(CURRENT_CONTEXT, now, keep=set(parsed_by_inst) - with_spot)

    for snap in snapshots:
        unit = snap.unit.upper()
        inst = context.instruments.get(unit)
        if inst is None:
            inst = InstrumentLevels(symbol=unit, spot=snap.spot, spot_ts=snap.timestamp)
            context.instruments[unit] = inst
        inst.spot = snap.spot
        inst.spot_ts = snap.timestamp
        inst.call_wall_major = snap.call_wall
        inst.put_wall_major = snap.put_wall
        g_flip = snap.calculate_g_flip()
        if g_flip:
            inst.g_flip = g_flip
        inst.expected_move_1sigma = snap.expected_move_sigma
        if snap.regime:
            r_str = snap.regime.lower()
            if "negative" in r_str:
                context.regime.gamma_regime = GammaRegime.NEGATIVE
            elif "positive" in r_str:
                context.regime.gamma_regime = GammaRegime.POSITIVE
            else:
                context.regime.gamma_regime = GammaRegime.NEUTRAL
        if snap.expected_move_sigma and snap.spot:
            context.regime.implied_move = ImpliedMove(
                sigma_multiple=1.0,
                low=round(snap.spot - snap.expected_move_sigma, 2),
                high=round(snap.spot + snap.expected_move_sigma, 2),
                method="gex_levels_v4",
            )

    total_parsed = sum(len(lvls) for lvls in parsed_by_inst.values())
    preview_dict = {}
    skipped = []
    for inst_sym, levels in parsed_by_inst.items():
        preview_dict[inst_sym] = [lvl.model_dump() for lvl in levels]
        inst = context.instruments.get(inst_sym)
        if inst is None:
            skipped.append(inst_sym)
            continue
        spot = inst.spot
        inst.resistances = [l for l in levels if l.price > spot]
        inst.supports = [l for l in levels if l.price <= spot]
        for l in levels:
            if l.type == "call_wall":
                inst.call_wall_major = l.price
            elif l.type in ("put_wall", "put_wall_major"):
                inst.put_wall_major = l.price
            elif l.type == "g_flip":
                inst.g_flip = l.price
            elif l.type == "max_pain":
                inst.max_pain = l.price
    if skipped:
        notes.append(
            f"Sin precio para {', '.join(skipped)}: incluye el spot (por ejemplo una línea GEX Levels V4 con SPOT=) "
            "para poder asignar sus niveles."
        )
    context.warnings.extend(note for note in notes if note not in context.warnings)

    CURRENT_CONTEXT = context
    res = generator.generate(CURRENT_CONTEXT, use_llm=False)
    save_active_context(CURRENT_CONTEXT.model_dump_json())
    CONTEXT_SOURCE = "persisted"

    return {
        "status": "success",
        "total_parsed": total_parsed,
        "instruments_updated": [symbol for symbol in parsed_by_inst if symbol not in skipped],
        "preview": preview_dict,
        "briefing_report_id": res["report_id"],
        "notes": notes,
    }


def _build_pre_market_context(
    extraction: TextBriefingExtraction,
    default_instrument: str,
    mnq_basis: Optional[float] = None,
) -> BriefingContext:
    now = datetime.now(timezone.utc)
    symbol = default_instrument.upper()
    parsed = extraction.instruments.get(symbol)
    if parsed is None:
        raise HTTPException(
            status_code=422,
            detail=f"No se encontraron datos para {symbol}.",
        )

    if (
        parsed.spot is None
        or parsed.g_flip is None
        or parsed.call_wall is None
        or parsed.put_wall is None
    ):
        missing = [
            name
            for name, value in (
                ("spot", parsed.spot),
                ("G-Flip", parsed.g_flip),
                ("Call Wall", parsed.call_wall),
                ("Put Wall", parsed.put_wall),
            )
            if value is None
        ]
        raise HTTPException(
            status_code=422,
            detail=f"Faltan datos necesarios para generar escenarios de {symbol}: {', '.join(missing)}.",
        )

    spot = parsed.spot
    g_flip = parsed.g_flip
    call_wall = parsed.call_wall
    put_wall = parsed.put_wall
    if put_wall >= call_wall:
        raise HTTPException(
            status_code=422,
            detail="El Put Wall debe estar por debajo del Call Wall para generar el escenario de rango.",
        )

    instrument = InstrumentLevels(
        symbol=symbol,
        spot=spot,
        spot_ts=now,
        resistances=[
            PriceLevel(
                price=price,
                type="call_wall" if price == call_wall else "technical",
                source="manual_text",
                ts=now,
                strength=5 if price == call_wall else 3,
            )
            for price in sorted(set(parsed.resistances + [call_wall]))
        ],
        supports=[
            PriceLevel(
                price=price,
                type="put_wall" if price == put_wall else "technical",
                source="manual_text",
                ts=now,
                strength=5 if price == put_wall else 3,
            )
            for price in sorted(set(parsed.supports + [put_wall]), reverse=True)
        ],
        g_flip=g_flip,
        put_wall_major=put_wall,
        call_wall_major=call_wall,
        max_pain=parsed.max_pain,
        prior_close=extraction.yesterday_close,
    )

    analysis = generate_pre_market_scenarios(
        instrument=instrument,
        explicit_master_level=extraction.explicit_master_level,
        overnight_high=extraction.overnight_high,
        overnight_low=extraction.overnight_low,
        price_direction=extraction.price_direction,
    )

    instruments: Dict[str, InstrumentLevels] = {}
    for inst_symbol, inst_data in extraction.instruments.items():
        if inst_data.spot is None:
            continue
        instruments[inst_symbol] = InstrumentLevels(
            symbol=inst_symbol,
            spot=inst_data.spot,
            spot_ts=now,
            g_flip=inst_data.g_flip,
            put_wall_major=inst_data.put_wall,
            call_wall_major=inst_data.call_wall,
            max_pain=inst_data.max_pain,
            resistances=[
                PriceLevel(
                    price=price,
                    type="technical",
                    source="manual_text",
                    ts=now,
                    strength=3,
                )
                for price in inst_data.resistances
            ],
            supports=[
                PriceLevel(
                    price=price,
                    type="technical",
                    source="manual_text",
                    ts=now,
                    strength=3,
                )
                for price in inst_data.supports
            ],
        )
    
    instruments[symbol] = instrument
    warnings = [
        "Datos extraídos de texto manual; la frescura de las cotizaciones no está verificada.",
        *extraction.warnings,
        *analysis.warnings,
    ]

    return BriefingContext(
        report_id=f"PM-{now.strftime('%Y%m%dT%H%M%SZ')}",
        generated_at=now,
        session=SessionType.PREMARKET,
        data_health=DataHealth(overall=OverallHealthStatus.DEGRADED),
        regime=MarketRegime(
            gamma_regime=GammaRegime.NEUTRAL,
            vix=extraction.vix_level,
            vix_change_pct=(
                extraction.vix_change.value
                if extraction.vix_change and extraction.vix_change.unit == "percent"
                else None
            ),
        ),
        bias=BiasSummary(score=0, label=BiasLabel.NEUTRAL, confidence=0),
        yesterday_close=extraction.yesterday_close,
        overnight_high=extraction.overnight_high,
        overnight_low=extraction.overnight_low,
        vix_level=extraction.vix_level,
        vix_change=extraction.vix_change,
        mnq_basis=mnq_basis if mnq_basis is not None else extraction.mnq_basis,
        expected_move_range=extraction.expected_move_range,
        pre_market_instruments=extraction.instruments,
        instruments=instruments,
        scenarios=analysis.scenarios,
        pre_market_master_level=analysis.master_level,
        warnings=warnings,
    )


def _load_latest_futures_ticks(
    symbols: List[str],
) -> tuple[Dict[str, tuple[float, datetime]], Optional[str]]:
    ticks: Dict[str, tuple[float, datetime]] = {}
    connection = None
    try:
        connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        for symbol in symbols:
            row = connection.execute(
                """
                SELECT price, timestamp_utc
                FROM order_flow_ticks
                WHERE UPPER(symbol) = ?
                  AND msg_type = 'tick'
                  AND price IS NOT NULL
                  AND price > 0
                ORDER BY timestamp_utc DESC, received_at DESC
                LIMIT 1
                """,
                [symbol],
            ).fetchone()
            if row is None:
                continue
            price, timestamp = row
            if (
                isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(float(price))
                or not isinstance(timestamp, datetime)
            ):
                continue
            ticks[symbol] = (float(price), timestamp)
    except duckdb.Error as exc:
        logger.warning("Could not read futures ticks from DuckDB: %s", exc)
        return {}, f"No se pudieron leer ticks de futuros desde DuckDB: {exc}"
    finally:
        if connection is not None:
            connection.close()
    return ticks, None


def _collect_institutional_enrichment(
    extraction: TextBriefingExtraction,
    explicit_mnq_basis: Optional[float],
) -> tuple[
    Dict[str, Any],
    Dict[str, BasisQuote],
    List[str],
    Optional[OptionsFlowSummary],
]:
    warnings: List[str] = []
    summary: Optional[OptionsFlowSummary] = None
    try:
        summary = cboe_options_provider.get_summary()
    except CboeProviderError as exc:
        logger.warning("Cboe enrichment unavailable for pre-market briefing: %s", exc)
        warnings.append(f"CBOE no disponible; se conserva el análisis del texto: {exc}")

    spx = extraction.instruments.get("SPX")
    ndx = extraction.instruments.get("NDX")
    cboe_data: Dict[str, Any] = {
        "available": summary is not None,
        "source": summary.source if summary else "Cboe delayed quotes",
        "expiry": summary.expiry.isoformat() if summary else None,
        "max_pain": summary.max_pain if summary else None,
        "call_open_interest": summary.call_open_interest if summary else None,
        "put_open_interest": summary.put_open_interest if summary else None,
        "fetched_at": summary.fetched_at.isoformat() if summary else None,
        "source_timestamp": summary.source_timestamp if summary else None,
        "text_max_pain": spx.max_pain if spx else None,
        "text_vs_cboe_max_pain": None,
        "call_wall_confluence": None,
    }

    if summary and spx and spx.max_pain is not None:
        difference_pct, status = source_contrast_engine.classify_divergence(
            spx.max_pain, summary.max_pain
        )
        cboe_data["text_vs_cboe_max_pain"] = {
            "difference_pct": difference_pct,
            "status": status,
        }
        if status == "red":
            warnings.append(
                "Divergencia: el Max Pain del texto y el de CBOE difieren "
                f"{difference_pct:.2f}%."
            )

    if summary and spx and spx.call_wall is not None:
        difference_pct, status = source_contrast_engine.classify_divergence(
            spx.call_wall, summary.max_pain
        )
        labels = {
            "green": "Confluencia (<0,3%)",
            "amber": "Proximidad (0,3–0,8%)",
            "red": "Sin confluencia (≥0,8%)",
            "neutral": "No calculable",
        }
        cboe_data["call_wall_confluence"] = {
            "difference_pct": difference_pct,
            "status": status,
            "label": labels[status],
        }

    requested_symbols: List[str] = []
    if spx and spx.spot is not None:
        requested_symbols.extend(["ES", "MES"])
    if ndx and ndx.spot is not None:
        requested_symbols.extend(["NQ", "MNQ"])

    ticks: Dict[str, tuple[float, datetime]] = {}
    if requested_symbols:
        ticks, tick_error = _load_latest_futures_ticks(requested_symbols)
        if tick_error:
            warnings.append(tick_error)

    basis_quotes: Dict[str, BasisQuote] = {}
    rendered_basis: List[Dict[str, Any]] = []
    unavailable_basis: List[Dict[str, str]] = []
    now = datetime.now(timezone.utc)
    basis_pairs = [
        ("ES_SPX", ("ES", "MES"), "SPX", spx),
        ("NQ_NDX", ("NQ", "MNQ"), "NDX", ndx),
    ]
    for key, future_symbols, index_symbol, index_levels in basis_pairs:
        if index_levels is None or index_levels.spot is None:
            continue
        available_ticks = [
            (symbol, ticks[symbol])
            for symbol in future_symbols
            if symbol in ticks
        ]
        if not available_ticks:
            unavailable_basis.append(
                {
                    "pair": f"{future_symbols[0]} − {index_symbol}",
                    "reason": "No hay un tick de futuro disponible en DuckDB.",
                }
            )
            continue

        future_symbol, (future_price, timestamp) = max(
            available_ticks,
            key=lambda item: item[1][1],
        )
        timestamp_utc = (
            timestamp.replace(tzinfo=timezone.utc)
            if timestamp.tzinfo is None
            else timestamp.astimezone(timezone.utc)
        )
        age_seconds = (now - timestamp_utc).total_seconds()
        if age_seconds < 0:
            unavailable_basis.append(
                {
                    "pair": f"{future_symbol} − {index_symbol}",
                    "reason": "El timestamp del tick está en el futuro.",
                }
            )
            continue
        if age_seconds > MAX_FUTURES_TICK_AGE_SECONDS:
            unavailable_basis.append(
                {
                    "pair": f"{future_symbol} − {index_symbol}",
                    "reason": (
                        f"El último tick tiene {age_seconds:.0f} segundos; "
                        f"el máximo permitido es {MAX_FUTURES_TICK_AGE_SECONDS}."
                    ),
                }
            )
            continue

        basis_value = round(future_price - index_levels.spot, 2)
        notes = f"ATAS UDP → DuckDB; tick {timestamp_utc.isoformat()}."
        basis_quotes[key] = BasisQuote(
            future_symbol=future_symbol,
            index_symbol=index_symbol,
            basis_value=basis_value,
            notes=notes,
        )
        rendered_basis.append(
            {
                "pair": f"{future_symbol} − {index_symbol}",
                "future_symbol": future_symbol,
                "index_symbol": index_symbol,
                "future_price": future_price,
                "index_price": index_levels.spot,
                "basis_value": basis_value,
                "source": "ATAS UDP → DuckDB",
                "as_of": timestamp_utc.isoformat(),
            }
        )

    for item in unavailable_basis:
        warnings.append(f"Basis {item['pair']} no disponible: {item['reason']}")

    institutional_data = {
        "cboe": cboe_data,
        "basis_quotes": rendered_basis,
        "unavailable_basis": unavailable_basis,
        "explicit_mnq_basis": explicit_mnq_basis,
        "warnings": warnings,
    }
    return institutional_data, basis_quotes, warnings, summary


@app.post("/api/briefing/generate")
def generate_pre_market_briefing(req: BriefingGenerateRequest):
    """Extract pre-market facts and render a deterministic Markdown briefing."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto del briefing está vacío.")
    try:
        extraction = parse_text_briefing(text, default_instrument=req.default_instrument)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    context = _build_pre_market_context(
        extraction=extraction,
        default_instrument=req.default_instrument,
        mnq_basis=req.mnq_basis,
    )
    institutional_data, basis_quotes, enrichment_warnings, cboe_summary = (
        _collect_institutional_enrichment(
            extraction=extraction,
            explicit_mnq_basis=(
                req.mnq_basis
                if req.mnq_basis is not None
                else extraction.mnq_basis
            ),
        )
    )
    context.basis_data.update(basis_quotes)
    if context.mnq_basis is None and "NQ_NDX" in basis_quotes:
        context.mnq_basis = basis_quotes["NQ_NDX"].basis_value
    context.warnings.extend(enrichment_warnings)

    if cboe_summary is not None:
        spx_pre_market = context.pre_market_instruments.get("SPX")
        if spx_pre_market is not None and spx_pre_market.max_pain is None:
            context.pre_market_instruments["SPX"] = spx_pre_market.model_copy(
                update={"max_pain": cboe_summary.max_pain}
            )
        spx_levels = context.instruments.get("SPX")
        if spx_levels is not None:
            context.instruments["SPX"] = spx_levels.model_copy(
                update={
                    "max_pain": (
                        spx_levels.max_pain
                        if spx_levels.max_pain is not None
                        else cboe_summary.max_pain
                    ),
                    "max_pain_expiry": cboe_summary.expiry,
                    "call_open_interest": cboe_summary.call_open_interest,
                    "put_open_interest": cboe_summary.put_open_interest,
                    "options_source_timestamp": cboe_summary.source_timestamp,
                    "options_fetched_at": cboe_summary.fetched_at,
                    "options_source": cboe_summary.source,
                }
            )

    # This text is today's report: make it the active context Home shows.
    global CURRENT_CONTEXT, CONTEXT_SOURCE
    CURRENT_CONTEXT = context
    generator.generate(CURRENT_CONTEXT, use_llm=False)
    save_active_context(CURRENT_CONTEXT.model_dump_json())
    CONTEXT_SOURCE = "persisted"

    master_level = context.pre_market_master_level
    assert master_level is not None
    return {
        "report_id": context.report_id,
        "markdown": generator.render_pre_market(
            context,
            institutional_data=institutional_data,
        ),
        "extracted": extraction.model_dump(mode="json"),
        "warnings": context.warnings,
        "institutional": institutional_data,
        "master_level": {
            "level": master_level.label,
            "price": master_level.price,
            "label": master_level.label,
            "side": master_level.side,
            "explicit": master_level.explicit,
        },
        "scenarios": [
            {
                "id": scenario.id,
                "name": scenario.name,
                "trigger": scenario.trigger,
                "invalidation": scenario.invalidation,
                "targets": scenario.targets,
            }
            for scenario in context.scenarios
        ],
    }


class SessionOutcomeRequest(BaseModel):
    report_id: Optional[str] = None
    session_date: str
    spx_open: float
    spx_close: float
    spx_low: float
    spx_high: float


@app.post("/api/session-outcome")
def record_session_outcome(req: SessionOutcomeRequest):
    """
    Evaluates session performance against briefing scenarios and saves to session_outcomes.
    """
    ctx = CURRENT_CONTEXT
    if req.report_id:
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("SELECT context_json FROM briefings WHERE report_id = ?", (req.report_id,))
            row = cur.fetchone()
            if row:
                ctx = BriefingContext.model_validate_json(row[0])

    outcome = evaluate_session(
        ctx=ctx,
        spx_open=req.spx_open,
        spx_close=req.spx_close,
        spx_low=req.spx_low,
        spx_high=req.spx_high,
        session_date=req.session_date,
    )
    db_dict = outcome.to_db_dict()

    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO session_outcomes (
                report_id, session_date, session_type, spx_open, spx_close,
                actual_change_pct, scenario_triggered, targets_hit,
                implied_move_actual, bias_direction_correct, r_multiple_achieved
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                db_dict["report_id"],
                db_dict["session_date"],
                db_dict["session_type"],
                db_dict["spx_open"],
                db_dict["spx_close"],
                db_dict["actual_change_pct"],
                db_dict["scenario_triggered"],
                db_dict["targets_hit"],
                db_dict["implied_move_actual"],
                db_dict["bias_direction_correct"],
                db_dict["r_multiple_achieved"],
            ),
        )
        conn.commit()

    return {"status": "recorded", "outcome": db_dict}


@app.get("/api/scorecard")
def get_scorecard(as_of_date: Optional[str] = None):
    """
    Returns rolling hit rate, Wilson 95% CI, Brier score and EV(R).
    """
    target_date = as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM session_outcomes ORDER BY session_date ASC")
        rows = cur.fetchall()
        outcomes = [dict(r) for r in rows]

    scorecard = compute_scorecard(outcomes, as_of_date=target_date)
    sc_dict = scorecard.to_db_dict()

    # Cache into scorecard_metrics
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO scorecard_metrics (
                as_of_date, hit_rate_7d, hit_rate_30d, hit_rate_all,
                brier_score_7d, brier_score_30d, expected_value_r,
                wilson_ci_low_30d, wilson_ci_high_30d, n_7d, n_30d, n_all
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sc_dict["as_of_date"],
                sc_dict["hit_rate_7d"],
                sc_dict["hit_rate_30d"],
                sc_dict["hit_rate_all"],
                sc_dict["brier_score_7d"],
                sc_dict["brier_score_30d"],
                sc_dict["expected_value_r"],
                sc_dict["wilson_ci_low_30d"],
                sc_dict["wilson_ci_high_30d"],
                sc_dict["n_7d"],
                sc_dict["n_30d"],
                sc_dict["n_all"],
            ),
        )
        conn.commit()

    trade_records = get_trade_records()
    sc_dict["brier_score"] = Scorecard(trade_records).brier_score()
    sc_dict["total_trades"] = len(trade_records)

    return sc_dict


def _analog_history(symbol: str = "ES"):
    """Real session history for analogs: ES sessions and the recorded daily gamma regime."""
    import math as _math

    import pandas as pd

    from app.quant.atas_live import live_db_path
    from app.quant.volatility_forecast import load_sessions

    sessions = load_sessions(symbol, DUCKDB_PATH)
    gamma_by_day: Dict[str, str] = {}
    try:
        if live_db_path().exists():
            with duckdb.connect(str(live_db_path()), read_only=True) as connection:
                for market_time, regime in connection.execute(
                    "SELECT market_time, regime FROM atas_gex_levels WHERE symbol = ? AND snapshot_kind = 'daily'",
                    [symbol],
                ).fetchall():
                    gamma_by_day[market_time.astimezone(NEW_YORK).date().isoformat()
                                 if market_time.tzinfo else market_time.date().isoformat()] = regime
    except duckdb.Error:
        pass
    rows = []
    for previous, today, nxt in zip(sessions, sessions[1:], sessions[2:]):
        vol = _math.sqrt(max(today.rv, 0.0) * 252) * 100
        prev_vol = _math.sqrt(max(previous.rv, 0.0) * 252) * 100
        rows.append({
            "date": today.day.isoformat(),
            "vix": vol,  # realized volatility of the session, annualized %
            "vix_change_pct": (vol / prev_vol - 1) * 100 if prev_vol else 0.0,
            "spx_return_1d": today.ret * 100,
            "spx_forward_return_1d": nxt.ret * 100,
            "gamma_regime": gamma_by_day.get(today.day.isoformat()),
            "dist_gflip_pct": None,
        })
    return pd.DataFrame(rows), sessions


@app.get("/api/analogs")
def get_analogs(
    vix: Optional[float] = Query(None, description="Volatilidad anualizada % (por defecto la previsión HAR de hoy)"),
    gamma_regime: Optional[str] = Query(None, description="positive|negative (por defecto el último registrado)"),
    spx_1d_return_pct: Optional[float] = Query(None, description="Retorno de la última sesión % (por defecto el real)"),
    as_of_date: Optional[str] = None,
):
    """Historical analogs over real ES sessions (formerly a synthetic series).

    "VIX" here is the realized volatility of each session (annualized), the
    only volatility history the platform has; the query defaults to today's
    HAR forecast, the last session's return and the last recorded gamma regime.
    Base rate = share of next sessions that closed up, with Wilson 95% CI.
    """
    import math as _math

    try:
        df_hist, sessions = _analog_history("ES")
    except duckdb.Error:
        return []
    if df_hist.empty:
        return []
    target_date = as_of_date or datetime.now(NEW_YORK).date().isoformat()
    if vix is None:
        hour = datetime.now(timezone.utc).strftime("%Y%m%d%H")
        plan = _cached_risk_plan("ES", _duckdb_version_key(), hour)
        if plan.forecast_sigma_points and plan.last_close:
            vix = plan.forecast_sigma_points / plan.last_close * _math.sqrt(252) * 100
    if spx_1d_return_pct is None and sessions:
        spx_1d_return_pct = sessions[-1].ret * 100
    if gamma_regime is None:
        known = df_hist["gamma_regime"].dropna()
        gamma_regime = str(known.iloc[-1]) if len(known) else None
    if vix is None:
        return []

    engine = AnalogLibraryEngine(df_hist)
    query = AnalogQuery(
        as_of_date=target_date,
        vix=vix,
        spx_1d_return_pct=spx_1d_return_pct,
        gamma_regime=gamma_regime,
    )
    # Fewer than 10 matching sessions says nothing (a 1-of-1 "100%" base rate misleads).
    analogs = [a.model_dump() for a in engine.find_all_analogs(query) if a.sample_size >= 10]
    for analog in analogs:
        analog["criteria"] = analog["criteria"].replace("VIX", "Vol. realizada ES (anual. %)").replace("Ret 1D", "Ret. sesión ES")
    return analogs


def _duckdb_version_key() -> tuple[str, float]:
    try:
        return str(DUCKDB_PATH), DUCKDB_PATH.stat().st_mtime
    except OSError:
        return str(DUCKDB_PATH), 0.0


@lru_cache(maxsize=16)
def _cached_strategy_backtest(
    db_key: tuple[str, float],
    holding_bars: int,
    slippage_ticks: float,
    commission_usd: float,
    strategies: tuple[str, ...],
) -> StrategyBacktestResult:
    del db_key  # part of the cache key only: invalidates when DuckDB changes
    return run_strategy_backtest(
        load_backtest_bars(DUCKDB_PATH),
        holding_bars=holding_bars,
        costs=CostModel(
            slippage_ticks_per_side=slippage_ticks,
            commission_usd_per_side=commission_usd,
        ),
        strategies=strategies,
        regime_lookup=build_regime_lookup(DUCKDB_PATH),
    )


@app.get("/api/backtest")
def run_backtest(
    regime_filter: Optional[str] = None,
    slippage_pts: float = Query(0.25, ge=0, le=10, description="Slippage per side, points"),
    commission_per_trade: float = Query(2.25, ge=0, le=50, description="USD per side"),
    holdout_ratio: float = Query(0.30, gt=0, lt=1),
    holding_bars: int = Query(4, ge=1, le=96),
    strategy: Optional[str] = None,
):
    """Point-in-time replay of the live strategies over ``market_bars``.

    Returns net-of-cost results in basis points with sample size, Wilson and
    bootstrap intervals, t-test and walk-forward folds per strategy. Metrics
    on fewer than 30 trades are flagged as statistically meaningless.
    """
    strategies = tuple(STRATEGY_GENERATORS) if not strategy else (strategy,)
    if any(name not in STRATEGY_GENERATORS for name in strategies):
        raise HTTPException(status_code=400, detail=f"Estrategia desconocida: {strategy}")
    result = _cached_strategy_backtest(
        _duckdb_version_key(),
        holding_bars,
        slippage_pts / 0.25,  # ES and NQ both tick at 0.25
        commission_per_trade,
        strategies,
    )

    trades = sorted(result.trades, key=lambda trade: trade.entry_time)
    if regime_filter:
        trades = [trade for trade in trades if trade.regime == regime_filter.lower()]
    overall = summarize("all", trades)
    split = int(len(trades) * (1 - holdout_ratio))
    in_sample, out_of_sample = trades[:split], trades[split:]
    warnings = list(result.warnings)
    if regime_filter and not trades:
        warnings.append(f"Ninguna operación con régimen GEX '{regime_filter}'.")

    return {
        "data_source": "market_bars (DuckDB), replay point-in-time",
        "units": "bps",
        "total_trades": overall.trades,
        "win_rate": overall.hit_rate or 0.0,
        "win_rate_ci_95": overall.hit_rate_ci_95,
        "profit_factor": overall.profit_factor,
        "sharpe_ratio": overall.sharpe_per_trade,
        "max_drawdown_pts": round(overall.max_drawdown_bps, 2),
        "total_net_pnl_pts": round(overall.total_net_bps, 2),
        "mean_net_bps": overall.mean_net_bps,
        "mean_net_bps_ci_95": overall.mean_net_bps_ci_95,
        "p_value": overall.p_value,
        "verdict": overall.verdict,
        "in_sample_trades": len(in_sample),
        "out_of_sample_trades": len(out_of_sample),
        "in_sample": summarize("in_sample", in_sample),
        "out_of_sample": summarize("out_of_sample", out_of_sample),
        "equity_curve": equity_curve(trades),
        "metrics_by_regime": regime_breakdown(trades),
        "per_strategy": result.stats,
        "bars_loaded": result.bars_loaded,
        "first_bar": result.first_bar,
        "last_bar": result.last_bar,
        "holding_bars": result.holding_bars,
        "cost_model": result.cost_model,
        "warnings": warnings,
    }


@lru_cache(maxsize=8)
def _cached_level_study(
    db_key: tuple[str, float], live_key: float, target_pct: float, horizon: int, bar_minutes: int
):
    del db_key, live_key  # cache keys: recompute when either database changes
    from app.quant.level_reactions import StudyParams, run_default_study

    horizon_bars = max(1, horizon // bar_minutes)
    return run_default_study(
        DUCKDB_PATH,
        StudyParams(
            target_pct=target_pct,
            horizon_bars=horizon_bars,
            cooldown_bars=horizon_bars,
            tol_pct=0.02 if bar_minutes == 1 else 0.03,
        ),
        bar_seconds=bar_minutes * 60,
    )


@app.get("/api/studies/level-reactions")
def get_level_reaction_study(
    target_pct: float = Query(0.10, gt=0.01, le=1.0),
    horizon: int = Query(30, ge=5, le=480, description="Minutes"),
    bar_minutes: int = Query(1, description="1 = last ~68 days in 1m; 15 = ~2 years in 15m"),
):
    """Do GEX and auction levels stop price better than placebo levels?"""
    from app.quant.atas_live import live_db_path

    if bar_minutes not in (1, 15):
        raise HTTPException(status_code=422, detail="bar_minutes debe ser 1 o 15")
    try:
        live_key = live_db_path().stat().st_mtime
    except OSError:
        live_key = 0.0
    return _cached_level_study(_duckdb_version_key(), live_key, target_pct, horizon, bar_minutes)


@lru_cache(maxsize=4)
def _cached_volatility(db_key: tuple[str, float], symbol: str):
    del db_key
    from app.quant.volatility_forecast import load_sessions, volatility_report

    return volatility_report(symbol, load_sessions(symbol, DUCKDB_PATH))


@app.get("/api/studies/volatility")
def get_volatility_forecast(symbol: str = Query("ES", pattern="^(ES|NQ)$")):
    """Next-session volatility forecast (HAR-RV vs GARCH vs EWMA, out of sample)."""
    return _cached_volatility(_duckdb_version_key(), symbol)


@lru_cache(maxsize=4)
def _cached_risk(db_key: tuple[str, float], symbol: str):
    del db_key
    from app.quant.risk_metrics import next_day_risk, tail_summary, var_backtest
    from app.quant.volatility_forecast import load_sessions

    sessions = load_sessions(symbol, DUCKDB_PATH)
    if len(sessions) < 300:
        return {"symbol": symbol, "sessions": len(sessions), "tails": None, "var_backtest": [],
                "next_day": [], "warnings": ["Hacen falta al menos 300 sesiones de 15 min importadas."]}
    return {
        "symbol": symbol,
        "sessions": len(sessions),
        "first_day": sessions[0].day.isoformat(),
        "last_day": sessions[-1].day.isoformat(),
        "last_close": sessions[-1].close,
        "tails": tail_summary([session.ret for session in sessions]),
        "var_backtest": var_backtest(sessions),
        "next_day": next_day_risk(sessions),
        "warnings": [],
    }


@app.get("/api/studies/risk")
def get_tail_risk(symbol: str = Query("ES", pattern="^(ES|NQ)$")):
    """Fat tails, VaR/ES models backtested out of sample (Kupiec) and tomorrow's VaR/ES."""
    return _cached_risk(_duckdb_version_key(), symbol)


@app.get("/api/journal/prop-risk")
def get_prop_risk(
    drawdown_limit: float = Query(2000, gt=0, le=1_000_000),
    profit_target: float = Query(3000, gt=0, le=1_000_000),
    max_trades: int = Query(300, ge=10, le=2000),
    trailing: bool = True,
    instrument: str = Query("all", pattern="^(all|ES|NQ)$"),
):
    """Performance of your own trades and a funded-account Monte Carlo built from them."""
    from app.quant.risk_metrics import performance, prop_monte_carlo

    trades = sorted(normalize(load_saved_items()), key=lambda trade: trade.open_time)
    if instrument != "all":
        trades = [trade for trade in trades if trade.root == instrument]
    pnl = [trade.pnl for trade in trades]
    if len(pnl) < 5:
        return {"trades": len(pnl), "performance": None, "simulation": None,
                "warnings": ["Importa tu diario de ATAS (scripts/import_atas_journal) para simular la cuenta."]}
    return {
        "trades": len(pnl),
        "performance": performance(pnl),
        "simulation": prop_monte_carlo(
            pnl, drawdown_limit=drawdown_limit, profit_target=profit_target,
            max_trades=max_trades, trailing=trailing,
        ),
        "warnings": [],
    }


RESEARCH_REGISTRY = Path(__file__).resolve().parents[2] / "docs" / "research" / "hypotheses.yaml"


@lru_cache(maxsize=2)
def _cached_research(db_key: tuple[str, float]):
    del db_key
    from app.quant.event_study import run_h1_h2
    from app.quant.order_flow_study import H3, H4, run_study

    reports = run_h1_h2(duckdb_path=DUCKDB_PATH)
    for spec in (H3, H4):
        reports[spec.hypothesis] = run_study(spec, duckdb_path=DUCKDB_PATH)
    return reports


@app.get("/api/research/hypotheses")
def get_research_hypotheses():
    """Preregistered hypotheses and their development results.

    Holdout cells are never returned unless their cell passed development:
    the locked period must stay unseen for hypotheses that failed.
    """
    import yaml

    registry = yaml.safe_load(RESEARCH_REGISTRY.read_text(encoding="utf-8")) if RESEARCH_REGISTRY.exists() else {}
    reports = _cached_research(_duckdb_version_key())
    results = {}
    for name, report in reports.items():
        development = [cell for cell in report.cells if cell.period == "desarrollo"]
        if hasattr(report, "bars_by_symbol"):  # order-flow study (H3, H4)
            results[name] = {
                "kind": "order_flow",
                "cells_tested": len(development),
                "bars_by_symbol": report.bars_by_symbol,
                "development": development,
                "development_passes": report.passes,
                "holdout_checks": report.holdout_checks,
                "notes": [],
            }
            continue
        results[name] = {
            "kind": "event",
            "cells_tested": report.cells_tested,
            "events_by_symbol": report.events_by_symbol,
            "development": development,
            "development_passes": report.development_passes,
            "holdout_checks": report.holdout_checks,
            "notes": report.notes,
        }
    return {"registry": registry, "results": results}


@lru_cache(maxsize=4)
def _cached_h7(db_key: tuple[str, float]):
    from app.quant.canonical_strategies import run_h7

    return run_h7(DUCKDB_PATH)


@lru_cache(maxsize=4)
def _cached_market_making(db_key: tuple[str, float]):
    from app.quant.market_making import run_market_making

    return run_market_making("ES", DUCKDB_PATH)


@app.get("/api/studies/canonical-strategies")
def get_canonical_strategies():
    """H7 (preregistered): momentum, mean reversion, trend, breakout and pairs with textbook parameters."""
    return _cached_h7(_duckdb_version_key())


@app.get("/api/studies/market-making")
def get_market_making():
    """S6: Avellaneda-Stoikov on ES 1-minute bars (theoretical: optimistic vs conservative fills)."""
    return _cached_market_making(_duckdb_version_key())


@app.get("/api/risk/plan")
def get_risk_plan(
    symbol: str = Query("ES", pattern="^(ES|NQ)$"),
    risk_budget: float = Query(200, gt=0, le=100_000),
    drawdown_left: float = Query(2000, gt=0, le=1_000_000),
    holding_minutes: Optional[int] = Query(None, ge=1, le=600),
):
    """Today's stops, size and session risk from the HAR-RV forecast (+ options context)."""
    from app.quant.risk_plan import build_risk_plan

    return build_risk_plan(
        symbol, risk_budget_usd=risk_budget, drawdown_left_usd=drawdown_left,
        holding_minutes=holding_minutes, db_path=DUCKDB_PATH,
    )


@app.get("/api/journal/r5-forward")
def get_r5_forward():
    """Preregistered forward test of rule R5 (no chasing) on trades since 2026-11-30."""
    from app.quant.execution_rules import forward_check

    return forward_check(normalize(load_saved_items()), duckdb_path=DUCKDB_PATH)


class GuardRulesRequest(BaseModel):
    daily_loss_limit: float = Field(500, gt=0, le=1_000_000)
    max_consecutive_losses: int = Field(2, ge=1, le=20)
    cooldown_minutes: int = Field(15, ge=0, le=240)
    max_decisions: int = Field(4, ge=1, le=100)


@app.get("/api/guard/rules")
def get_guard_rules():
    from app.quant.session_guard import load_rules

    return load_rules()


@app.post("/api/guard/rules")
def set_guard_rules(request: GuardRulesRequest):
    from app.quant.session_guard import GuardRules, save_rules

    rules = GuardRules(**request.model_dump())
    save_rules(rules)
    return rules


@app.get("/api/guard/today")
async def get_guard_today(refresh: bool = False):
    """Discipline status per account for today (optionally re-reading the ATAS journal first)."""
    from app.quant.session_guard import guard_status, load_rules

    refreshed = None
    if refresh:
        try:
            from app.quant.trade_journal import save_trades
            from scripts.import_atas_journal import fetch_journal

            items = await asyncio.wait_for(fetch_journal(), timeout=15)
            await asyncio.to_thread(save_trades, items)
            refreshed = True
        except Exception:  # ATAS closed or slow: use the journal already imported
            refreshed = False
    from app.quant.session_guard import telegram_alert_state

    status = guard_status(normalize(load_saved_items()), load_rules())
    status.refreshed_from_atas = refreshed
    status.telegram_alerts = telegram_alert_state()
    if refreshed is False:
        status.notes.append("No se pudo leer el diario de ATAS ahora: se usa el último importado.")
    return status


@app.get("/api/guard/history")
def get_guard_history(
    drawdown_limit: float = Query(2000, gt=0, le=1_000_000),
    profit_target: float = Query(3000, gt=0, le=1_000_000),
):
    """What guarded situations cost in your journal, and the journal replayed with the guard."""
    from app.quant.session_guard import guard_history, load_rules

    return guard_history(normalize(load_saved_items()), load_rules(),
                         drawdown_limit=drawdown_limit, profit_target=profit_target)


@lru_cache(maxsize=8)
def _cached_risk_plan(symbol: str, db_key: tuple[str, float], hour: str):
    """The plan only changes with new bars (and its staleness note with the hour)."""
    from app.quant.risk_plan import build_risk_plan

    return build_risk_plan(symbol, db_path=DUCKDB_PATH)


@app.get("/api/home/today")
async def get_home_today():
    """Today's live analysis for Home: ATAS GEX, HAR volatility plan, session guard."""
    from app.quant.market_brief import collect_today

    hour = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    return await collect_today(
        service=atas_live_service,
        plan_builder=lambda symbol: _cached_risk_plan(symbol, _duckdb_version_key(), hour),
    )


@app.get("/api/brief")
async def get_market_brief():
    """Preview of the market brief (live ATAS GEX + HAR risk plan + guard)."""
    from app.quant.market_brief import collect_brief

    return {"text": await collect_brief()}


@app.post("/api/telegram/brief")
async def send_market_brief():
    """Build the market brief now and send it to the configured Telegram chat."""
    from app.notifications.telegram_service import (
        TelegramConfigurationError,
        TelegramDeliveryError,
        send_telegram_message,
    )
    from app.quant.market_brief import collect_brief

    text = await collect_brief()
    try:
        parts = await asyncio.to_thread(send_telegram_message, text)
    except TelegramConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TelegramDeliveryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"sent": parts, "text": text}


# --------------------------------------------------------------------------- pre-market (web + Telegram)

_NY = ZoneInfo("America/New_York")
_LOGS = {
    "Premercado 09:15 NY": "brief.log",
    "Grabador de sesión": "recorder.log",
    "Narrativa 12:30": "narrative.log",
    "Revisión 18:00": "review.log",
    "Mantenimiento diario": "maintenance.log",
    "Vigilante (cada 15 min)": "watchdog.log",
}


class PremarketLevelsRequest(BaseModel):
    text: str = Field(min_length=3, max_length=20000)
    send: bool = True


def _premarket_latest() -> Optional[dict[str, Any]]:
    from app.quant.premarket import latest_path

    path = latest_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _auto_send_allowed(now: datetime) -> bool:
    """Automatic sends only on weekdays before the New York close (manual sends always work)."""
    ny = now.astimezone(_NY)
    return ny.weekday() < 5 and ny.hour < 16


async def _send_text(text: str) -> int:
    try:
        return await asyncio.to_thread(send_telegram_message, text)
    except TelegramConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TelegramDeliveryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/premarket")
async def get_premarket(refresh: bool = False):
    """Latest pre-market (09:15 task, web or pasted levels); built now if there is none for today."""
    from app.quant.premarket import collect_premarket_payload

    latest = _premarket_latest()
    try:
        fresh = datetime.fromisoformat(latest["generated_at"]).astimezone(_NY).date() == datetime.now(_NY).date()
    except (TypeError, KeyError, ValueError):
        fresh = False
    if refresh or not fresh:
        latest = await collect_premarket_payload()
    return latest


@app.post("/api/premarket/refresh")
async def refresh_premarket():
    from app.quant.premarket import collect_premarket_payload

    return await collect_premarket_payload()


@app.post("/api/premarket/send")
async def send_premarket(refresh: bool = True):
    """Send the pre-market to Telegram (rebuilt first unless refresh=false)."""
    from app.quant.premarket import collect_premarket_payload

    payload = await collect_premarket_payload() if refresh else (_premarket_latest() or await collect_premarket_payload())
    payload["sent"] = await _send_text(payload["text"])
    return payload


@app.post("/api/premarket/levels")
async def upload_premarket_levels(request: PremarketLevelsRequest):
    """Paste SPX/SPY/QQQ/NDX/ES/NQ levels: converted to ES/NQ with the live ATAS price, kept for
    today, the pre-market is rebuilt and (weekdays before 16:00 NY) sent to Telegram."""
    from app.quant.external_levels import TARGET, convert, parse_text, save
    from app.quant.premarket import collect_premarket_payload

    blocks, skipped = parse_text(request.text)
    if not blocks:
        raise HTTPException(status_code=422, detail="No se reconoció ningún bloque (SPX/SPY/QQQ/NDX/ES/NQ). "
                                                   "Formato: el símbolo en una línea y debajo 'spot 685.2', 'call wall 690'…")
    now = datetime.now(timezone.utc)
    prices: dict[str, Optional[float]] = {}
    levels, notes = [], []
    for block in blocks:
        target = TARGET.get(block.unit)
        if target and target not in prices:
            try:
                prices[target] = (await atas_live_service.get(target)).get("last_price")
            except Exception:
                prices[target] = None
        converted, note = convert(block, prices.get(target), now)
        notes.append(note)
        if converted:
            levels.append(converted)
    if not levels:
        raise HTTPException(status_code=422, detail="; ".join(notes))
    save(levels, now.astimezone(_NY).date())
    payload = await collect_premarket_payload(now)
    payload["levels"] = [lv.to_dict(now) for lv in levels]
    payload["notes"] = notes
    payload["skipped"] = skipped
    payload["sent"] = 0
    if request.send and _auto_send_allowed(now):
        try:
            payload["sent"] = await asyncio.to_thread(
                send_telegram_message, "🔄 Premercado actualizado (niveles nuevos)\n\n" + payload["text"])
        except (TelegramConfigurationError, TelegramDeliveryError) as exc:
            payload["send_error"] = str(exc)
    return payload


def _log_status(name: str) -> dict[str, Any]:
    from app.ops.data_quality import quality_report_dir

    path = quality_report_dir() / name
    if not path.exists():
        return {"file": name, "exists": False}
    lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    last = lines[-1] if lines else ""
    return {"file": name, "exists": True, "modified": modified.isoformat(),
            "modified_ny": modified.astimezone(_NY).strftime("%d-%m %H:%M"),
            "last_line": last[:200], "error": "error" in last.lower()}


def _recorder_status(now: datetime) -> dict[str, Any]:
    """Last GEX snapshot written by the session recorder (its log is only written when it stops)."""
    from app.quant.atas_live import live_db_path

    path = live_db_path()
    if not path.exists():
        return {"ok": None, "detail": "sin base de datos todavía"}
    try:
        with duckdb.connect(str(path), read_only=True) as connection:
            last = connection.execute("SELECT max(recorded_at) FROM atas_gex_levels").fetchone()[0]
    except Exception:  # the recorder holds the file: it is writing right now
        return {"ok": None, "detail": "base en uso por el grabador"}
    if last is None:
        return {"ok": None, "detail": "sin snapshots"}
    last = last.replace(tzinfo=timezone.utc)
    minutes = max(0.0, (now - last).total_seconds() / 60)
    ny = now.astimezone(_NY)
    in_session = ny.weekday() < 5 and time(9, 30) <= ny.time() <= time(16, 0)
    return {"ok": minutes <= 5 if in_session else None,
            "detail": f"último snapshot {last.astimezone(_NY):%d-%m %H:%M} NY (hace {minutes:.0f} min)"}


@app.get("/api/automation/status")
async def automation_status():
    """Health of every automatic piece, for the web (no Claude needed)."""
    from app.ingest.gexlevels_app import read_app_levels
    from app.notifications.telegram_service import _get_telegram_credentials
    from app.quant.external_levels import load_today
    from app.quant.premarket import today_events

    now = datetime.now(timezone.utc)
    today = now.astimezone(_NY).date()
    atas: dict[str, Any] = {}
    for symbol in ("ES", "NQ"):
        try:
            dashboard = await atas_live_service.get(symbol)
            exposure = dashboard.get("exposure") or {}
            atas[symbol] = {
                "ok": bool(dashboard.get("connected") and dashboard.get("last_price")),
                "price": dashboard.get("last_price"),
                "options": exposure.get("options_used"),
                "regime": exposure.get("regime"),
            }
        except Exception as exc:
            atas[symbol] = {"ok": False, "error": type(exc).__name__}
        _, app_status = read_app_levels(symbol, now)
        atas[symbol]["gexlevels_app"] = app_status
        atas[symbol]["pasted"] = len(load_today(symbol, today))
    try:
        _get_telegram_credentials()
        telegram = True
    except Exception:
        telegram = False
    try:
        events = await asyncio.to_thread(today_events, now)
        calendar = "en vivo" if events is not None else "no disponible"
    except Exception:
        calendar = "no disponible"
    latest = _premarket_latest()
    return {
        "now_ny": now.astimezone(_NY).strftime("%a %d-%m %H:%M"),
        "atas": atas,
        "telegram": telegram,
        "calendar": calendar,
        "premarket": {"generated_at_ny": latest.get("generated_at_ny")} if latest else None,
        "auto_send": _auto_send_allowed(now),
        "tasks": {label: _log_status(name) for label, name in _LOGS.items()},
        "recorder": _recorder_status(now),
    }


@lru_cache(maxsize=2)
def _cached_h8(db_key: tuple[str, float]):
    from app.quant.auction import run_h8

    return run_h8(DUCKDB_PATH)


@lru_cache(maxsize=4)
def _cached_rth_sessions(symbol: str, db_key: tuple[str, float]):
    from app.quant.auction import load_rth_sessions

    return load_rth_sessions(symbol, 900, DUCKDB_PATH)


@lru_cache(maxsize=2)
def _cached_h9(db_key: tuple[str, float]):
    from app.quant.vwap_hvn import run_h9

    return run_h9(DUCKDB_PATH)


@lru_cache(maxsize=4)
def _cached_recent_minutes(symbol: str, db_key: tuple[str, float]):
    """1-min bars of the last 2 days from DuckDB (HVN blocks of previous sessions)."""
    from app.quant.live_signals import minute_bars

    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as connection:
        rows = connection.execute(
            "SELECT epoch(bar_timestamp), open, high, low, close, volume FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = 60 AND bar_timestamp >= now() - INTERVAL 2 DAY "
            "ORDER BY bar_timestamp",
            [symbol],
        ).fetchall()
    return minute_bars([{"time": t, "open": o, "high": h, "low": low, "close": c, "volume": v}
                        for t, o, h, low, c, v in rows])


@lru_cache(maxsize=2)
def _cached_h11(db_key: tuple[str, float]):
    from app.quant.regime_studies import run_h11

    return run_h11(DUCKDB_PATH)


@lru_cache(maxsize=2)
def _cached_h10(db_key: tuple[str, float], ten_minutes: str):
    from app.quant.regime_studies import run_h10

    return run_h10(DUCKDB_PATH)


@lru_cache(maxsize=2)
def _cached_h12(db_key: tuple[str, float], context_key: float):
    from app.quant.regime_studies import run_h12

    return run_h12(DUCKDB_PATH)


@app.get("/api/studies/regime-confluence")
async def get_regime_confluence_studies():
    """H10 (ATAS gamma, forward), H11 (confluence zones) and H12 (public VIX curve and SPX GEX)."""
    from app.ingest.daily_context import context_path
    from app.quant.regime_studies import to_dict

    key = _duckdb_version_key()
    slot = datetime.now(timezone.utc).strftime("%Y%m%d%H") + str(datetime.now(timezone.utc).minute // 10)
    ctx_file = context_path()
    ctx_key = ctx_file.stat().st_mtime if ctx_file.exists() else 0.0
    h10, h11, h12 = await asyncio.gather(asyncio.to_thread(_cached_h10, key, slot), asyncio.to_thread(_cached_h11, key),
                                         asyncio.to_thread(_cached_h12, key, ctx_key))
    return {"h10": to_dict(h10), "h11": to_dict(h11), "h12": to_dict(h12)}


@app.get("/api/studies/vwap-hvn-setups")
def get_vwap_hvn_study():
    """H9 (preregistered): VWAP and HVN (Nobel_Fx replica) setups on ES/NQ."""
    return _cached_h9(_duckdb_version_key())


@app.get("/api/studies/auction-setups")
def get_auction_setups_study():
    """H8 (preregistered): AMT / volume-profile day-trading setups on ES/NQ."""
    return _cached_h8(_duckdb_version_key())


import threading as _threading

_STUDY_LOCK = _threading.Lock()  # one computation of H8/H9 at a time (they take ~40 s cold)


def _signal_studies(key: tuple[str, float]):
    with _STUDY_LOCK:
        return _cached_h8(key), _cached_h9(key)


def _warm_signal_studies() -> None:
    try:
        _signal_studies(_duckdb_version_key())
    except Exception:  # missing data: the endpoints report it themselves
        logger.warning("No se pudieron precalcular H8/H9.", exc_info=True)


async def _live_signals(symbol: str):
    from app.quant.live_signals import build_live_signals

    key = _duckdb_version_key()
    hour = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    try:
        dashboard = await atas_live_service.get(symbol)
    except Exception:  # ATAS closed: prior-session levels and context still work
        dashboard = None
    try:
        prior = await asyncio.to_thread(_cached_rth_sessions, symbol, key)
    except duckdb.Error:
        prior = {}
    h8, h9 = await asyncio.to_thread(_signal_studies, key)
    plan = await asyncio.to_thread(_cached_risk_plan, symbol, key, hour)
    try:
        recent = await asyncio.to_thread(_cached_recent_minutes, symbol, key)
    except duckdb.Error:
        recent = []
    signals = await asyncio.to_thread(
        build_live_signals, symbol, dashboard, prior, h8=[h8, h9], plan=plan, recent_minutes=recent
    )
    return signals, dashboard


@app.get("/api/signals/live")
async def get_live_signals(symbol: str = Query("ES", pattern="^(ES|NQ)$")):
    """AMT setups (with their H8 evidence), R5 no-chase, scalping and options context."""
    from app.quant.live_signals import ledger_summary, record_signals, to_dict

    signals, _ = await _live_signals(symbol)
    if signals.session == "regular" and signal_ledger_enabled():
        try:
            await asyncio.to_thread(record_signals, signals)
        except duckdb.Error:
            logger.warning("No se pudo registrar la señal en el diario de señales.", exc_info=True)
    payload = to_dict(signals)
    payload["ledger"] = await asyncio.to_thread(ledger_summary)
    return payload


def signal_ledger_enabled() -> bool:
    return os.getenv("SIGNAL_LEDGER", "1").strip().lower() not in ("0", "false", "no", "")


async def signal_ledger_loop(interval: float = 60.0) -> None:
    """During the regular session: record every setup signal and close finished ones."""
    from app.quant.live_signals import evaluate_ledger, minute_bars, record_signals

    while True:
        now = datetime.now(NEW_YORK)
        if now.weekday() < 5 and time(9, 30) <= now.time() <= time(16, 10):
            bars_by_symbol = {}
            for symbol in ("ES", "NQ"):
                try:
                    signals, dashboard = await _live_signals(symbol)
                    if signals.session == "regular":
                        await asyncio.to_thread(record_signals, signals)
                    bars_by_symbol[symbol] = minute_bars((dashboard or {}).get("bars") or [])
                except asyncio.CancelledError:
                    raise
                except Exception:  # keep the loop alive; next minute retries
                    logger.warning("Diario de señales: fallo al leer %s.", symbol, exc_info=True)
            try:
                await asyncio.to_thread(evaluate_ledger, bars_by_symbol)
            except duckdb.Error:
                logger.warning("Diario de señales: no se pudo evaluar.", exc_info=True)
        await asyncio.sleep(interval)


class TriggerTagRequest(BaseModel):
    trade_id: str = Field(min_length=5, max_length=200)
    trigger: str = Field(min_length=2, max_length=30)
    note: str = Field("", max_length=300)


@app.get("/api/entry/checklist")
async def get_entry_checklist(symbol: str = Query("ES", pattern="^(ES|NQ)$")):
    """Context -> confluence zones -> trigger proxies and filters (the trader is the trigger)."""
    from app.quant.entry_framework import build_checklist
    from app.quant.live_signals import to_dict
    from app.quant.session_guard import guard_status, load_rules

    signals, dashboard = await _live_signals(symbol)
    guard = guard_status(normalize(load_saved_items()), load_rules())
    macro = None
    try:  # the news/calendar feed can be slow: never hold the checklist for it
        pulse = await asyncio.wait_for(asyncio.to_thread(macro_news_engine.build_macro_pulse), timeout=3)
        macro = {"hard_rule_status": pulse.hard_rule_status, "hard_rule_message": pulse.hard_rule_message}
    except Exception:
        macro = None
    checklist = build_checklist(symbol, to_dict(signals), dashboard, {"overall": guard.overall}, macro)
    return checklist


@lru_cache(maxsize=4)
def _cached_tagged_journal(db_key: tuple[str, float], journal_size: int):
    from app.quant.atas_live import live_db_path
    from app.quant.entry_framework import tag_journal

    return tag_journal(normalize(load_saved_items()), DUCKDB_PATH, live_db_path())


@app.get("/api/entry/trades")
async def get_entry_trades():
    """Journal trades tagged with context and confluence at entry, plus your trigger marks."""
    from dataclasses import replace as _replace

    from app.quant.entry_framework import TRIGGERS, layer_stats, load_triggers

    items = load_saved_items()
    try:
        base = await asyncio.to_thread(_cached_tagged_journal, _duckdb_version_key(), len(items))
    except duckdb.Error as exc:
        raise HTTPException(status_code=503, detail=f"No se pudieron leer las velas: {exc}") from exc
    marks = load_triggers()
    tagged = [
        _replace(t, trigger=marks.get(t.trade_id, {}).get("trigger"), note=marks.get(t.trade_id, {}).get("note", ""))
        for t in base
    ]
    notes = []
    if len(tagged) < 30:
        notes.append(f"Solo {len(tagged)} operaciones: los desgloses describen tu historial, no prueban nada.")
    notes.append("Desglose descriptivo con pocas operaciones: no ajustes reglas a él hasta tener 50+ operaciones nuevas.")
    return {"trades": list(reversed(tagged)), "stats": layer_stats(tagged), "triggers": TRIGGERS, "notes": notes}


@app.post("/api/entry/trigger")
def set_entry_trigger(request: TriggerTagRequest):
    """Tag one journal trade with the trigger you saw."""
    from app.quant.entry_framework import save_trigger

    try:
        save_trigger(request.trade_id, request.trigger, request.note)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok"}


def _review_minutes(day, symbols):
    from datetime import date as _date  # noqa: F401 - type of ``day``

    from app.quant.vwap_hvn import all_minute_bars

    start = datetime.combine(day, time(0, 0), tzinfo=NEW_YORK) - timedelta(hours=8)
    end = datetime.combine(day, time(23, 59), tzinfo=NEW_YORK)
    out = {}
    try:
        with duckdb.connect(str(DUCKDB_PATH), read_only=True) as connection:
            for symbol in symbols:
                rows = connection.execute(
                    "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars WHERE symbol = ? "
                    "AND bar_interval_seconds = 60 AND bar_timestamp BETWEEN ? AND ? ORDER BY bar_timestamp",
                    [symbol, start.astimezone(timezone.utc).replace(tzinfo=None), end.astimezone(timezone.utc).replace(tzinfo=None)],
                ).fetchall()
                out[symbol] = all_minute_bars(rows)
    except duckdb.Error:  # no bars imported: the review still lists trades (R5 shows as not checkable)
        return {}
    return out


def build_session_review(day_text: Optional[str] = None):
    """Session review for ``day_text`` (YYYY-MM-DD) or the default day."""
    from dataclasses import replace as _replace
    from datetime import date as _date

    from app.quant.entry_framework import load_triggers
    from app.quant.live_signals import ledger_path
    from app.quant.session_guard import load_rules, trading_day
    from app.quant.session_review import build_review, default_day

    items = load_saved_items()
    trades = normalize(items)
    day = _date.fromisoformat(day_text) if day_text else default_day(trades)
    base = _cached_tagged_journal(_duckdb_version_key(), len(items))
    marks = load_triggers()
    tagged = [_replace(t, trigger=marks.get(t.trade_id, {}).get("trigger"), note=marks.get(t.trade_id, {}).get("note", ""))
              for t in base]
    review = build_review(day, trades, tagged, _review_minutes(day, ("ES", "NQ")), load_rules(), ledger_path())
    review.available_days = sorted({trading_day(t.open_time).isoformat() for t in trades if t.root in ("ES", "NQ")},
                                   reverse=True)
    return review


def build_market_recap(day_text: str):
    from datetime import date as _date

    from app.quant.atas_live import live_db_path
    from app.quant.live_signals import ledger_path
    from app.quant.market_recap import run_recap
    from app.quant.session_review import ledger_for_day

    day = _date.fromisoformat(day_text)
    return run_recap(day, DUCKDB_PATH, live_db_path(), ledger_for_day(day, ledger_path()))


@app.get("/api/market/recap")
async def get_market_recap(day: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$")):
    """What ES/NQ did that day against what was expected before the open."""
    from app.quant.market_recap import to_dict

    try:
        return to_dict(await asyncio.to_thread(build_market_recap, day))
    except duckdb.Error as exc:
        raise HTTPException(status_code=503, detail=f"No se pudieron leer las velas: {exc}") from exc


@app.get("/api/review/session")
async def get_session_review(day: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$")):
    """End-of-session review: rule adherence per trade, triggers to mark, signals of the day."""
    from app.quant.session_review import to_dict

    from app.quant.market_recap import recap_text

    try:
        review = await asyncio.to_thread(build_session_review, day)
        recaps = await asyncio.to_thread(build_market_recap, review.day)
    except duckdb.Error as exc:
        raise HTTPException(status_code=503, detail=f"No se pudieron leer las velas: {exc}") from exc
    payload = to_dict(review)
    payload["market"] = recap_text(recaps) if recaps else ""
    return payload


@app.get("/api/studies/gex-regime")
def get_gex_regime_study(symbol: str = Query("ES", pattern="^(ES|NQ)$")):
    """H6 (preregistered, forward): does the closing gamma regime beat the HAR-RV forecast?"""
    from app.quant.atas_live import live_db_path
    from app.quant.gex_regime_study import run_h6

    return run_h6(live_db_path(), DUCKDB_PATH, symbol)


@app.get("/api/health/data")
def get_data_health():
    """Fresh data-quality checks plus the last daily-maintenance run (if any)."""
    from app.ops.data_quality import quality_report_dir, run_quality_checks

    report = run_quality_checks()
    latest = quality_report_dir() / "latest.json"
    maintenance = None
    if latest.exists():
        try:
            saved = json.loads(latest.read_text(encoding="utf-8"))
            maintenance = {"started_at": saved.get("started_at"), "steps": saved.get("steps", [])}
        except (OSError, ValueError):
            maintenance = None
    return {"status": report.status, "generated_at": report.generated_at, "checks": report.checks,
            "maintenance": maintenance}


@lru_cache(maxsize=2)
def _cached_subtraction(db_key: tuple[str, float], journal_size: int, context_key: float):
    from app.quant.subtraction import collect, to_dict

    return to_dict(collect(DUCKDB_PATH))


@app.get("/api/journal/subtraction")
async def get_subtraction():
    """H13: the conditions in which you lose, and what not trading them would have saved."""
    from app.ingest.daily_context import context_path

    ctx = context_path()
    try:
        return await asyncio.to_thread(_cached_subtraction, _duckdb_version_key(), len(load_saved_items()),
                                       ctx.stat().st_mtime if ctx.exists() else 0.0)
    except duckdb.Error as exc:
        raise HTTPException(status_code=503, detail=f"No se pudieron leer las velas: {exc}") from exc


@app.get("/api/journal/execution-rules")
def get_execution_rules(
    drawdown_limit: float = Query(2000, gt=0, le=1_000_000),
    profit_target: float = Query(3000, gt=0, le=1_000_000),
):
    """Counterfactual management rules on your ES/MES trades (pessimistic/optimistic bounds)."""
    from app.quant.execution_rules import evaluate_rules

    report = evaluate_rules(
        normalize(load_saved_items()), drawdown_limit=drawdown_limit,
        profit_target=profit_target, duckdb_path=DUCKDB_PATH,
    )
    for outcome in report.outcomes:
        outcome.pessimistic_pnl = []  # not needed by the dashboard
    return report


@app.get("/api/journal/atas")
def get_atas_journal_analysis():
    """The trader's own closed trades (imported from the ATAS journal) vs 1m order flow.

    Import or refresh with ``python -m scripts.import_atas_journal``.
    """
    items = load_saved_items()
    report = analyze(enrich(normalize(items)))
    report["imported_trades"] = len(items)
    return report


@app.get("/api/strategies/journal")
def get_strategy_journal(holding_bars: int = Query(4, ge=1, le=96)):
    """Realized, cost-adjusted outcomes of the setups the dashboard has shown.

    Split by whether ATAS confirmed the setup, to measure the filter's value.
    """
    return evaluate_journal(load_backtest_bars(DUCKDB_PATH), holding_bars=holding_bars)


class CustomBacktestRequest(BaseModel):
    raw_json: Optional[str] = None
    data: Optional[Any] = None


@app.post("/api/backtest/custom-json")
def run_custom_json_backtest(req: CustomBacktestRequest):
    """
    Evaluates raw JSON backtest exports from the trader's external platform.
    """
    payload = req.data if req.data is not None else req.raw_json
    if not payload:
        raise HTTPException(status_code=400, detail="Debe proporcionar raw_json o data JSON de su plataforma.")
    try:
        metrics = CustomJsonBacktestEngine.parse_and_evaluate(payload)
        return asdict(metrics)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/backtest/upload-json")
async def upload_custom_json_backtest(file: UploadFile = File(...)):
    """
    Accepts .json file upload with backtest data from external platform.
    """
    content = await file.read()
    try:
        text = content.decode("utf-8")
        metrics = CustomJsonBacktestEngine.parse_and_evaluate(text)
        return asdict(metrics)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al procesar archivo JSON: {e}")


class PeerComparisonRequest(BaseModel):
    senior_analysis_text: str
    senior_trader_name: str = "Senior Trader / SpotGamma"
    report_id: Optional[str] = None


@app.post("/api/peer-comparison")
def create_peer_comparison(req: PeerComparisonRequest):
    """
    Compares the current terminal state with an external senior trader analysis.
    """
    from dataclasses import asdict
    ctx = CURRENT_CONTEXT
    if req.report_id:
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("SELECT context_json FROM briefings WHERE report_id = ?", (req.report_id,))
            row = cur.fetchone()
            if row:
                ctx = BriefingContext.model_validate_json(row[0])

    res = compare_terminal_vs_senior(
        ctx=ctx,
        senior_text=req.senior_analysis_text,
        senior_name=req.senior_trader_name,
    )
    db_d = res.to_db_dict()

    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO peer_comparisons (
                session_date, report_id, senior_trader_name,
                senior_analysis_text, senior_bias, confluence_score,
                shared_levels, divergences
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                db_d["session_date"],
                db_d["report_id"],
                db_d["senior_trader_name"],
                req.senior_analysis_text,
                db_d["senior_bias"],
                db_d["confluence_score"],
                db_d["shared_levels"],
                db_d["divergences"],
            ),
        )
        conn.commit()

    return asdict(res)


@app.get("/api/peer-comparison/latest")
def get_latest_peer_comparison():
    """
    Returns the most recent peer comparison log.
    """
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM peer_comparisons ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        if row:
            d = dict(row)
            d["shared_levels"] = json.loads(d["shared_levels"]) if d["shared_levels"] else []
            d["divergences"] = json.loads(d["divergences"]) if d["divergences"] else []
            return d
    return {"status": "none", "message": "No peer comparisons recorded yet."}


# ---------------------------------------------------------
# Options Chain & CME Endpoints
# ---------------------------------------------------------

cboe_options_provider = CboeOptionsProvider()
source_contrast_engine = SourceContrastEngine()
macro_news_engine = MacroNewsEngine()


@app.get("/api/macro/pulse")
def get_macro_pulse(refresh: bool = Query(False, description="Force refresh live feeds")):
    """
    Returns unified macro pulse: news, economic calendar, hard rules, and contextual narrative.
    """
    pulse = macro_news_engine.build_macro_pulse(force_refresh=refresh)
    return asdict(pulse)


@app.get("/api/macro/calendar")
def get_macro_calendar(
    impact: Optional[str] = Query(None, description="Filter by impact (High, Medium)"),
    country: Optional[str] = Query(None, description="Filter by country (USD, EUR)"),
):
    """
    Returns structured economic calendar events with countdown and hard rule status.
    """
    pulse = macro_news_engine.build_macro_pulse()
    events = pulse.events
    if impact:
        events = [e for e in events if e.impact.lower() == impact.lower()]
    if country:
        events = [e for e in events if e.country.lower() == country.lower()]
    return [asdict(e) for e in events]


@app.get("/api/macro/news")
def get_macro_news(
    category: Optional[str] = Query(None, description="Filter by category (FED_POLICY, INFLATION_LABOR, EARNINGS, VOLATILITY)"),
    sentiment: Optional[str] = Query(None, description="Filter by sentiment (BULLISH, BEARISH, NEUTRAL)"),
):
    """
    Returns live financial news with quantitative sentiment scoring.
    """
    pulse = macro_news_engine.build_macro_pulse()
    news = pulse.news
    if category:
        news = [n for n in news if n.category.lower() == category.lower()]
    if sentiment:
        news = [n for n in news if n.sentiment.lower() == sentiment.lower()]
    return [asdict(n) for n in news]


_CHAIN_CACHE: Dict[str, tuple[float, Any]] = {}
_CHAIN_TTL_SECONDS = 30.0
_CHAIN_SYMBOLS = {"ES": "ES", "NQ": "NQ", "SPX": "ES", "SPY": "ES", "NDX": "NQ", "QQQ": "NQ"}


async def _chain_snapshot(symbol: str, refresh: bool = False):
    """Real option chain of ES/NQ from the ATAS Options Board (cached 30 s)."""
    import time as _time

    from app.quant.chain_summary import ChainSnapshot
    from app.quant.volatility_forecast import load_sessions

    key = _CHAIN_SYMBOLS.get(symbol.upper())
    if key is None:
        raise HTTPException(status_code=422, detail="Símbolo no soportado: usa ES o NQ.")
    cached = _CHAIN_CACHE.get(key)
    if cached and not refresh and _time.monotonic() - cached[0] < _CHAIN_TTL_SECONDS:
        return cached[1]
    try:
        snapshot = await atas_live_service.provider.collect(key)
    except Exception as exc:  # ATAS closed or MCP down
        raise HTTPException(status_code=503, detail=f"ATAS no disponible: {exc}") from exc
    quotes = snapshot.get("option_quotes") or []
    bars = snapshot.get("bars") or []
    if not quotes or not bars:
        reason = (snapshot.get("errors") or {}).get("options") or "ATAS no envía la cadena ahora mismo."
        raise HTTPException(status_code=503, detail=f"Cadena de {key} no disponible: {reason}")
    try:
        sessions = await asyncio.to_thread(load_sessions, key, DUCKDB_PATH)
        previous_close = sessions[-1].close if sessions else None
    except duckdb.Error:
        previous_close = None
    # The chart may be the continuous instrument ("ES"); the option series names the contract ("ESZ6 ...").
    series_contract = (quotes[0].series or "").split(" ")[0] or None
    snap = ChainSnapshot(
        symbol=key,
        forward=float(bars[-1]["close"]),
        now=datetime.now(timezone.utc),
        quotes=quotes,
        contract=series_contract,
        previous_close=previous_close,
    )
    _CHAIN_CACHE[key] = (_time.monotonic(), snap)
    return snap


@app.get("/api/options-chain/summary")
async def get_options_chain_summary(
    symbol: str = Query("ES", description="ES o NQ (SPX/SPY se sirven con la cadena de ES)"),
    refresh: bool = Query(False, description="Re-read the chain from ATAS"),
):
    """Metric cards, walls, gamma curve and IV structure from the real ATAS chain."""
    from app.quant.chain_summary import build_chain_summary

    snap = await _chain_snapshot(symbol, refresh)
    try:
        summary = await asyncio.to_thread(build_chain_summary, snap)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return asdict(summary)


@app.get("/api/options-flow")
def get_options_flow(refresh: bool = Query(False, description="Force Cboe refresh")):
    """Return delayed SPX open interest and max pain from Cboe."""
    try:
        summary = cboe_options_provider.get_summary(force_refresh=refresh)
    except CboeProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    spx_levels = CURRENT_CONTEXT.instruments.get("SPX")
    if spx_levels is not None:
        CURRENT_CONTEXT.instruments["SPX"] = spx_levels.model_copy(
            update={
                "max_pain": summary.max_pain,
                "max_pain_expiry": summary.expiry,
                "call_open_interest": summary.call_open_interest,
                "put_open_interest": summary.put_open_interest,
                "options_source_timestamp": summary.source_timestamp,
                "options_fetched_at": summary.fetched_at,
                "options_source": summary.source,
            }
        )
    return asdict(summary)


def _synthetic_index_bars(reference_price: float, limit: int) -> list[dict[str, Any]]:
    now = datetime.now(NEW_YORK)
    timestamps: list[datetime] = []
    session_date = now.date()
    while len(timestamps) < limit:
        if session_date.weekday() < 5:
            session_open = datetime.combine(
                session_date, time(9, 30), tzinfo=NEW_YORK
            )
            session_bars = [
                session_open + timedelta(minutes=15 * index)
                for index in range(26)
            ]
            timestamps.extend(
                timestamp for timestamp in session_bars if timestamp <= now
            )
        session_date -= timedelta(days=1)

    timestamps = sorted(timestamps)[-limit:]
    bars: list[dict[str, Any]] = []
    previous_close = reference_price
    for index, timestamp in enumerate(timestamps):
        close = (
            reference_price
            + 20.0 * math.sin(index * 0.11)
            + 5.0 * math.sin(index * 0.47)
        )
        open_price = previous_close
        wick = 1.0 + abs(math.sin(index * 0.83)) * 2.5
        bars.append(
            {
                "time": int(timestamp.astimezone(timezone.utc).timestamp()),
                "open": round(open_price, 2),
                "high": round(max(open_price, close) + wick, 2),
                "low": round(min(open_price, close) - wick, 2),
                "close": round(close, 2),
            }
        )
        previous_close = close
    return bars


@app.get("/api/price-chart")
def get_price_chart(
    symbol: str = Query("SPX", min_length=1, max_length=10),
    interval_seconds: int = Query(900, ge=60, le=86400),
    limit: int = Query(102, ge=1, le=5000),
    reference_price: Optional[float] = Query(None, gt=0),
    demo: bool = Query(False, description="Generate explicitly labeled demo candles"),
):
    """Return OHLC bars and current briefing levels for the price chart."""
    symbol = symbol.strip().upper()
    instrument = CURRENT_CONTEXT.instruments.get(symbol)

    if demo:
        if symbol not in {"SPX", "SPY"} or interval_seconds != 900:
            raise HTTPException(
                status_code=422,
                detail="Synthetic demo bars are available only for SPX/SPY at 15 minutes.",
            )
        demo_reference_price = reference_price or (
            instrument.spot if instrument is not None else None
        )
        if demo_reference_price is None:
            raise HTTPException(
                status_code=422,
                detail="A positive reference_price is required for synthetic demo bars.",
            )
        bars = _synthetic_index_bars(demo_reference_price, limit)
        source = "synthetic_demo"
    else:
        futures = symbol in {"ES", "NQ"}  # real ATAS bars; the levels come from the chain, not the briefing
        if instrument is None and not futures:
            raise HTTPException(
                status_code=404,
                detail=f"No briefing levels are available for {symbol}.",
            )
        table = "atas_bars" if futures else "market_bars"
        connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        try:
            rows = connection.execute(
                f"""
                SELECT bar_timestamp, open, high, low, close
                FROM {table}
                WHERE UPPER(symbol) = ? AND bar_interval_seconds = ?
                ORDER BY bar_timestamp DESC
                LIMIT ?
                """,
                [symbol, interval_seconds, limit],
            ).fetchall()
        except duckdb.Error as exc:
            raise HTTPException(
                status_code=503, detail="Could not read historical market bars."
            ) from exc
        finally:
            connection.close()

        if not rows:
            raise HTTPException(
                status_code=404,
                detail=f"No {interval_seconds}-second bars are available for {symbol}.",
            )

        bars = []
        for timestamp, open_price, high, low, close in reversed(rows):
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            else:
                timestamp = timestamp.astimezone(timezone.utc)
            bars.append(
                {
                    "time": int(timestamp.timestamp()),
                    "open": float(open_price),
                    "high": float(high),
                    "low": float(low),
                    "close": float(close),
                }
            )
        source = "atas" if futures else "duckdb"

    return {
        "symbol": symbol,
        "interval_seconds": interval_seconds,
        "source": source,
        "bars": bars,
        "levels": {
            "call_wall": instrument.call_wall_major if instrument else None,
            "put_wall": instrument.put_wall_major if instrument else None,
            "gamma_flip": instrument.g_flip if instrument else None,
            "max_pain": instrument.max_pain if instrument else None,
            "max_pain_expiry": (
                instrument.max_pain_expiry.isoformat()
                if instrument and instrument.max_pain_expiry
                else None
            ),
        },
    }


@app.get("/api/options-chain/profile")
async def get_options_chain_profile(symbol: str = Query("ES", description="ES o NQ")):
    """Strike profile (calls, puts, net GEX, OI) and marker levels from the real ATAS chain."""
    from app.quant.chain_summary import build_chain_summary

    summary = await asyncio.to_thread(build_chain_summary, await _chain_snapshot(symbol))
    return {
        "symbol": summary.symbol,
        "spot": summary.spot,
        "zero_gamma_dia": summary.zero_gamma_dia,
        "zero_gamma_total": summary.zero_gamma_total,
        "call_wall": summary.wall_gamma_dia.get("call_wall"),
        "put_wall": summary.wall_gamma_dia.get("put_wall"),
        "major_wall": summary.wall_gamma_dia.get("major_wall"),
        "max_pain": summary.wall_gamma_dia.get("max_pain"),
        "profile": [asdict(n) for n in summary.strike_profile],
    }


@app.get("/api/options-chain/contrast")
async def get_source_contrast(symbol: str = Query("ES", description="ES o NQ")):
    """Walls by gamma (front day, all expiries) vs walls by open interest, same instrument."""
    from app.quant.chain_summary import build_chain_summary, build_oi_report

    snap = await _chain_snapshot(symbol)
    chain_summary = await asyncio.to_thread(build_chain_summary, snap)
    oi_report = await asyncio.to_thread(build_oi_report, snap)
    return asdict(source_contrast_engine.compare_sources(chain_summary, oi_report))


@app.get("/api/cme/es-report")
async def get_cme_es_report(
    symbol: str = Query("ES", description="ES o NQ"),
    refresh: bool = Query(False, description="Re-read the chain from ATAS"),
):
    """CME open interest by strike (read through ATAS/Rithmic), walls, max pain and cash equivalents."""
    from app.quant.chain_summary import build_oi_report

    snap = await _chain_snapshot(symbol, refresh)
    try:
        return asdict(await asyncio.to_thread(build_oi_report, snap))
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """
    Serves the Bloomberg/TradingView style dark terminal dashboard.
    """
    html_path = Path("web/index.html")
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>Terminal Dashboard UI en construcción...</h1>"
