"""Simple pre-market brief for Telegram: where price is, what the regime says, the levels, two scenarios.

One block per symbol, built from the same sources as the full brief plus the
trader's ATAS template:

* gap against the previous regular session (high, low, close from the stored
  1-minute bars) and the overnight high/low (live bars since 18:00 NY);
* gamma regime, flip and walls of the option chain, and the session expected move;
* the chart's VWAP and the untouched Unfinished Auction levels;
* the HAR risk plan (size and the stop that noise does not touch);
* today's US calendar events (live feed only, never the offline sample);
* optional extra levels: the GEX Levels desktop app while it runs and its data
  is fresh, and levels pasted in the web (converted to ES/NQ). They add a line
  and their walls; the brief never depends on them.

Scenarios are mechanical: below the flip the bullish trigger is the flip and
the bearish one the first level under price; above it, the other way round.
Targets are the next two levels in each direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
RTH_OPEN, RTH_CLOSE = time(9, 30), time(16, 0)
MERGE_POINTS = {"ES": 2.0, "NQ": 10.0}  # levels closer than this are one level
TICK = 0.25
WEEKDAYS = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
TITLES_ES = {
    "ISM Services PMI": "ISM servicios",
    "ISM Manufacturing PMI": "ISM manufactura",
    "Non-Farm Employment Change": "Nóminas no agrícolas (NFP)",
    "Unemployment Rate": "Tasa de paro",
    "CPI m/m": "IPC m/m",
    "Core CPI m/m": "IPC subyacente m/m",
    "Core PCE Price Index m/m": "PCE subyacente m/m",
    "Unemployment Claims": "Peticiones de desempleo",
    "Federal Funds Rate": "Tipos de la Fed",
    "FOMC Statement": "Comunicado FOMC",
    "FOMC Press Conference": "Rueda de prensa FOMC",
    "Retail Sales m/m": "Ventas minoristas m/m",
    "JOLTS Job Openings": "Ofertas de empleo JOLTS",
    "ADP Non-Farm Employment Change": "Empleo ADP",
}


@dataclass(frozen=True)
class Level:
    price: float
    label: str


@dataclass
class PriorSession:
    day: date
    high: float
    low: float
    close: float


@dataclass
class SymbolContext:
    symbol: str
    price: Optional[float] = None
    prior: Optional[PriorSession] = None
    overnight_high: Optional[float] = None
    overnight_low: Optional[float] = None
    exposure: Mapping[str, Any] = field(default_factory=dict)
    vwap: Optional[float] = None
    unfinished: list[float] = field(default_factory=list)
    plan: Any = None
    external: list[Any] = field(default_factory=list)  # ExternalLevels
    status: dict[str, str] = field(default_factory=dict)  # source -> status text
    public_line: Optional[str] = None  # VIX curve + SPX GEX of the last close (H12)


@dataclass
class Event:
    at: datetime  # New York
    title: str
    impact: str
    forecast: Optional[str] = None
    previous: Optional[str] = None


def _p(value: Optional[float], symbol: str = "ES") -> str:
    if value is None:
        return "—"
    value = round(float(value) / TICK) * TICK
    digits = 0 if symbol == "NQ" or value.is_integer() else 2
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def prior_session(symbol: str, today: date, db_path: Optional[Path] = None) -> Optional[PriorSession]:
    """High, low and last close of the latest regular session (09:30–16:00 NY) before ``today``."""
    import duckdb

    from app.storage import db

    path = db_path or db.DUCKDB_PATH
    since = datetime.combine(today - timedelta(days=7), time(0), NEW_YORK).astimezone(timezone.utc)
    until = datetime.combine(today, time(0), NEW_YORK).astimezone(timezone.utc)
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT bar_timestamp, high, low, close FROM atas_bars WHERE symbol = ? AND bar_interval_seconds = 60 "
            "AND bar_timestamp >= ? AND bar_timestamp < ? ORDER BY bar_timestamp",
            [symbol, since.replace(tzinfo=None), until.replace(tzinfo=None)],
        ).fetchall()
    sessions: dict[date, list[tuple]] = {}
    for stamp, high, low, close in rows:
        local = stamp.replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
        if local.weekday() < 5 and RTH_OPEN <= local.time() < RTH_CLOSE:
            sessions.setdefault(local.date(), []).append((high, low, close))
    for day in sorted(sessions, reverse=True):
        bars = sessions[day]
        if len(bars) >= 300:  # a complete session (390 minutes; half days have 210 and are skipped)
            return PriorSession(day, max(b[0] for b in bars), min(b[1] for b in bars), bars[-1][2])
    return None


def today_events(now: datetime, engine: Any = None) -> Optional[list[Event]]:
    """US High/Medium events of today (New York) from the live feed; None if the feed is unavailable."""
    from app.ingest.macro_news import MacroNewsEngine

    engine = engine or MacroNewsEngine()
    events = engine.fetch_live_calendar()
    if getattr(engine, "last_calendar_source", "live") != "live":
        return None
    today = now.astimezone(NEW_YORK).date()
    out = []
    for event in events:
        if event.country != "USD" or event.impact not in ("High", "Medium"):
            continue
        try:
            at = datetime.fromisoformat(event.timestamp).astimezone(NEW_YORK)
        except ValueError:
            continue
        if at.date() == today:
            out.append(Event(at, TITLES_ES.get(event.title, event.title), event.impact, event.forecast, event.previous))
    return sorted(out, key=lambda e: e.at)


# --------------------------------------------------------------------------
# Levels and scenarios
# --------------------------------------------------------------------------

def key_levels(ctx: SymbolContext) -> list[Level]:
    """Every reference level, the first label kept when two fall within the merge distance."""
    exposure = ctx.exposure or {}
    candidates = [
        Level(exposure.get("gamma_flip"), "flip"),
        Level(exposure.get("call_wall"), "call wall"),
        Level(exposure.get("put_wall"), "put wall"),
    ]
    if ctx.prior:
        candidates += [Level(ctx.prior.high, "máx. ayer"), Level(ctx.prior.low, "mín. ayer"),
                       Level(ctx.prior.close, "cierre ayer")]
    candidates += [Level(ctx.overnight_high, "máx. noche"), Level(ctx.overnight_low, "mín. noche"),
                   Level(ctx.vwap, "VWAP")]
    candidates += [Level(price, "UA") for price in ctx.unfinished]
    for ext in ctx.external:
        tag = _tag(ext.source)
        candidates += [Level(ext.call_wall, f"call wall {tag}"), Level(ext.put_wall, f"put wall {tag}"),
                       Level(ext.flip, f"flip {tag}")]
        candidates += [Level(price, f"{label} {tag}") for price, label in ext.extra]
    merge = MERGE_POINTS.get(ctx.symbol, 2.0)
    kept: list[Level] = []
    for level in candidates:
        if level.price is None:
            continue
        if any(abs(level.price - other.price) < merge for other in kept):
            continue
        kept.append(Level(round(float(level.price) / TICK) * TICK, level.label))
    return sorted(kept, key=lambda lv: lv.price)


def _tag(source: str) -> str:
    return "GEXL" if source.startswith("GEX Levels") else source.split()[-1]


def external_lines(ctx: SymbolContext) -> list[str]:
    lines = []
    atas_regime = (ctx.exposure or {}).get("regime")
    for ext in ctx.external:
        regime = {"positive": "gamma +", "negative": "gamma −"}.get(ext.regime or "", "")
        parts = [f"CW {_p(ext.call_wall, ctx.symbol)}", f"PW {_p(ext.put_wall, ctx.symbol)}"]
        if ext.flip:
            parts.append(f"flip {_p(ext.flip, ctx.symbol)}")
        if regime:
            parts.append(regime)
        lines.append(f"📡 {_tag(ext.source)}: " + " · ".join(parts))
        if ext.regime and atas_regime and ext.regime != atas_regime:
            lines.append("⚠ Régimen distinto al de ATAS: fuentes en desacuerdo, más cuidado y menos tamaño")
    return lines


def split_levels(levels: Sequence[Level], price: float, count: int = 3) -> tuple[list[Level], list[Level]]:
    above = [lv for lv in levels if lv.price > price][:count]
    below = [lv for lv in levels if lv.price < price][-count:][::-1]
    return above, below


def scenarios(levels: Sequence[Level], price: float, flip: Optional[float]) -> tuple[Optional[tuple], Optional[tuple]]:
    """(trigger, targets) for the bullish and the bearish case."""
    above = [lv for lv in levels if lv.price > price]
    below = [lv for lv in levels if lv.price < price][::-1]
    bull = bear = None
    if flip is not None and flip > price:
        trigger = next((lv for lv in above if lv.label == "flip"), None)
        if trigger:
            bull = (trigger, [lv for lv in above if lv.price > trigger.price][:2])
        if below:
            bear = (below[0], below[1:3])
    elif flip is not None and flip < price:
        trigger = next((lv for lv in below if lv.label == "flip"), None)
        if trigger:
            bear = (trigger, [lv for lv in below if lv.price < trigger.price][:2])
        if above:
            bull = (above[0], above[1:3])
    else:
        if above:
            bull = (above[0], above[1:3])
        if below:
            bear = (below[0], below[1:3])
    return bull, bear


def _levels_line(levels: Sequence[Level], symbol: str) -> str:
    return " · ".join(f"{_p(lv.price, symbol)} {lv.label}" for lv in levels) or "—"


def _targets(targets: Sequence[Level], symbol: str) -> str:
    return " / ".join(_p(lv.price, symbol) for lv in targets) or "sin nivel claro"


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def symbol_block(ctx: SymbolContext, rules: Any = None) -> list[str]:
    symbol, price = ctx.symbol, ctx.price
    if price is None:
        return [f"━━ {symbol} ━━", "Sin datos de ATAS (¿plataforma abierta?)."]
    lines = [f"━━ {symbol} {_p(price, symbol)} ━━"]
    if ctx.prior:
        gap = price - ctx.prior.close
        where = ("SOBRE" if price > ctx.prior.high else "BAJO" if price < ctx.prior.low else "DENTRO DEL")
        place = f"abre {where} rango de ayer" if where == "DENTRO DEL" else f"abre {where} el rango de ayer"
        lines.append(f"Gap {gap:+.0f} · {place} ({_p(ctx.prior.low, symbol)}–{_p(ctx.prior.high, symbol)})")
    exposure = ctx.exposure or {}
    if exposure.get("regime"):
        ambiguous = " (ambigua: el flip es zona)" if exposure.get("regime_confidence") == "ambiguous" else ""
        if exposure["regime"] == "positive":
            lines.append(f"🟢 Gamma POSITIVA{ambiguous}: frena → fade en extremos, objetivos cortos")
        else:
            lines.append(f"🔴 Gamma NEGATIVA{ambiguous}: acelera → sigue rupturas, no hagas fade")
    lines += external_lines(ctx)
    if ctx.public_line:
        lines.append(ctx.public_line)
    move = exposure.get("expected_move_session")
    if move:
        lines.append(f"Rango esperado: {_p(price - move, symbol)} – {_p(price + move, symbol)} (±{move:.0f})")
    levels = key_levels(ctx)
    above, below = split_levels(levels, price)
    lines += ["", f"⬆ {_levels_line(above, symbol)}", f"⬇ {_levels_line(below, symbol)}"]
    bull, bear = scenarios(levels, price, exposure.get("gamma_flip"))
    lines.append("")
    if bull:
        lines.append(f"▲ Sobre {_p(bull[0].price, symbol)} ({bull[0].label}) → {_targets(bull[1], symbol)}")
    if bear:
        lines.append(f"▼ Bajo {_p(bear[0].price, symbol)} ({bear[0].label}) → {_targets(bear[1], symbol)}")
    plan = ctx.plan
    if plan is not None and plan.forecast_sigma_points:
        micro = "MES" if symbol == "ES" else "MNQ"
        size = plan.max_micro_held_session
        losses = getattr(rules, "max_consecutive_losses", 2)
        if size == 0:
            lines.append(f"⚠ Riesgo: 0 {micro} sostenibles hoy (volatilidad percentil {plan.regime_percentile:.0f}) → no operar {symbol}")
        else:
            stop = f"{plan.stop_50:.1f}".replace(".", ",")
            lines.append(f"Riesgo: {size} {micro} máx · stop ≥ {stop} pts · {losses} pérdidas = parar")
    return lines


def build_premarket(contexts: Sequence[SymbolContext], events: Optional[Sequence[Event]],
                    rules: Any = None, now: Optional[datetime] = None) -> str:
    local = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    lines = [f"☀️ PREMERCADO · {WEEKDAYS[local.weekday()]} {local:%d-%m} · {local:%H:%M} NY", ""]
    if events is None:
        lines.append("📅 Calendario no disponible: revísalo antes de abrir.")
    elif not events:
        lines.append("📅 Sin datos importantes de EE. UU. hoy.")
    else:
        for event in events:
            detail = " · ".join(part for part in (
                f"est {event.forecast}" if event.forecast else "", f"ant {event.previous}" if event.previous else "") if part)
            star = "🔥" if event.impact == "High" else "📅"
            lines.append(f"{star} {event.at:%H:%M} {event.title}" + (f" ({detail})" if detail else ""))
        lines.append("   → sin posición 5 min antes y después")
    for ctx in contexts:
        lines.append("")
        lines += symbol_block(ctx, rules)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

def overnight_range(bars: Sequence[Mapping[str, Any]], now: datetime) -> tuple[Optional[float], Optional[float]]:
    """High and low of the Globex night: from 18:00 NY of the previous day to 09:30 NY (or now)."""
    local = now.astimezone(NEW_YORK)
    day = local.date() if local.hour < 18 else local.date() + timedelta(days=1)
    start = datetime.combine(day - timedelta(days=1), time(18), NEW_YORK).timestamp()
    end = datetime.combine(day, RTH_OPEN, NEW_YORK).timestamp()
    night = [b for b in bars if start <= b["time"] < end]
    if not night:
        return None, None
    return max(b["high"] for b in night), min(b["low"] for b in night)


def add_public_lines(contexts: Sequence[SymbolContext], today: date) -> None:
    from app.ingest.daily_context import load_context
    from app.quant.regime_studies import evaluate_h12, h12_days, public_outlook

    context = load_context()
    if not context:
        return
    days = h12_days()
    report = evaluate_h12(days)
    for ctx in contexts:
        ctx.public_line = public_outlook(ctx.symbol, ctx.price, context, today, report, days.get(ctx.symbol, []))


async def collect_contexts(now: Optional[datetime] = None, symbols: Sequence[str] = ("ES", "NQ")) -> list[SymbolContext]:
    import asyncio

    from app.ingest.atas_live_provider import AtasLiveProvider
    from app.ingest.gexlevels_app import read_app_levels
    from app.quant.external_levels import load_today
    from app.quant.atas_live import build_dashboard
    from app.quant.risk_plan import build_risk_plan

    now = now or datetime.now(timezone.utc)
    today = now.astimezone(NEW_YORK).date()
    provider = AtasLiveProvider()
    out = []
    for symbol in symbols:
        ctx = SymbolContext(symbol)
        try:
            snapshot = await provider.collect(symbol, bar_count=1100)  # the whole Globex night
            dashboard = await asyncio.to_thread(build_dashboard, snapshot)
            session = dashboard.get("session") or {}
            ctx.price = dashboard.get("last_price")
            ctx.overnight_high, ctx.overnight_low = overnight_range(dashboard.get("bars") or [], now)
            ctx.exposure = dashboard.get("exposure") or {}
            ctx.vwap = (dashboard.get("vwap_bands") or {}).get("vwap") or session.get("vwap")
            if ctx.price is not None:
                untouched = sorted((lv["price"] for lv in dashboard.get("unfinished_auctions") or []),
                                   key=lambda p: abs(p - ctx.price))
                ctx.unfinished = untouched[:2]
            ctx.status["atas"] = "conectado" if dashboard.get("connected") and ctx.price is not None else "sin velas"
            ctx.status["cadena"] = (f"{ctx.exposure.get('options_used')} opciones" if ctx.exposure
                                    else "sin Options Board")
        except Exception as exc:  # ATAS closed: the block says so
            ctx.status["atas"] = f"no disponible ({type(exc).__name__})"
        app_levels, ctx.status["gexlevels_app"] = read_app_levels(symbol, now)
        if app_levels:
            ctx.external.append(app_levels)
        pasted = load_today(symbol, today)
        ctx.external += pasted
        ctx.status["pegados"] = f"{len(pasted)} bloque(s) de hoy" if pasted else "ninguno hoy"
        try:
            ctx.prior = await asyncio.to_thread(prior_session, symbol, today)
        except Exception:
            ctx.prior = None
        ctx.plan = await asyncio.to_thread(build_risk_plan, symbol)
        out.append(ctx)
    try:  # public daily context (VIX curve, SPX GEX): optional, never blocks the brief
        await asyncio.to_thread(add_public_lines, out, today)
    except Exception:
        pass
    return out


def latest_path() -> Path:
    from app.ops.data_quality import quality_report_dir

    return quality_report_dir() / "premarket_latest.json"


async def collect_premarket_payload(now: Optional[datetime] = None, save: bool = True) -> dict[str, Any]:
    """Text plus the status of every source, saved as the latest pre-market (web and Telegram read it)."""
    import asyncio
    import json

    from app.quant.session_guard import load_rules

    now = now or datetime.now(timezone.utc)
    contexts = await collect_contexts(now)
    try:
        events = await asyncio.to_thread(today_events, now)
        calendar = "en vivo" if events is not None else "no disponible"
    except Exception:
        events, calendar = None, "no disponible"
    payload = {
        "generated_at": now.isoformat(),
        "generated_at_ny": now.astimezone(NEW_YORK).strftime("%d-%m-%Y %H:%M"),
        "text": build_premarket(contexts, events, load_rules(), now),
        "sources": {"calendario": calendar, **{ctx.symbol: ctx.status for ctx in contexts}},
    }
    if save:
        path = latest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


async def collect_premarket(now: Optional[datetime] = None) -> str:
    return (await collect_premarket_payload(now))["text"]
