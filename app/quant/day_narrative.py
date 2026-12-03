"""Narrative of the New York session so far, in 30-minute blocks, for Telegram.

Built from the live 1-minute bars of ATAS (price, volume, delta), the
previous regular session (stored bars), the Globex night and the GEX levels
the session recorder stores every minute. Every remark is a fixed rule, so
the same day always reads the same:

* **absorption**: a block that closes up at least a quarter of its range with
  negative delta (or down with positive delta): aggressive orders on one
  side, price going the other way;
* **high volume**: a block with more than 1.4 times the average volume so far;
* **level broken**: the first block whose high (low) goes through a reference
  level: previous close (gap filled), high, low, night high/low, flip and walls
  at the open;
* **regime change**: the first recorded GEX snapshot whose gamma regime
  differs from the one at the open and stays different for the next
  ``REGIME_CONFIRM`` snapshots (a one-minute flicker is not a change);
* **divergence**: over the last hour, price and CVD moving in opposite directions.
"""

from __future__ import annotations

import time as clock
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from app.quant.premarket import WEEKDAYS, PriorSession, overnight_range, prior_session

NEW_YORK = ZoneInfo("America/New_York")
RTH_OPEN = time(9, 30)
BLOCK_MINUTES = 30
HIGH_VOLUME = 1.4
ABSORPTION_BODY = 0.25
REGIME_CONFIRM = 5
DIVERGENCE_POINTS = {"ES": 5.0, "NQ": 25.0}


@dataclass
class Block:
    start: datetime  # New York
    open: float
    high: float
    low: float
    close: float
    volume: float
    delta: float
    cvd: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class RegimePoint:
    at: datetime  # New York
    regime: str
    flip: Optional[float]
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    expected_move: Optional[float] = None


def _p(value: Optional[float], symbol: str) -> str:
    if value is None:
        return "—"
    value = round(float(value) * 4) / 4  # one tick
    digits = 0 if symbol == "NQ" or value.is_integer() else 2
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def regime_change(regimes: Sequence[RegimePoint], confirm: int = REGIME_CONFIRM) -> Optional[RegimePoint]:
    """First snapshot whose regime differs from the opening one for ``confirm`` snapshots in a row."""
    if not regimes:
        return None
    opening = regimes[0].regime
    for index, point in enumerate(regimes):
        window = regimes[index:index + confirm]
        if point.regime != opening and len(window) == confirm and all(r.regime == point.regime for r in window):
            return point
    return None


def _regime(word: Optional[str]) -> str:
    return "POSITIVA" if word == "positive" else "NEGATIVA" if word == "negative" else "—"


# --------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------

def session_blocks(bars: Sequence[Mapping[str, Any]], day: datetime, minutes: int = BLOCK_MINUTES) -> list[Block]:
    """Clock-aligned blocks from 09:30 NY of ``day``'s date, with the running CVD."""
    open_ts = datetime.combine(day.date(), RTH_OPEN, NEW_YORK).timestamp()
    blocks: dict[int, Block] = {}
    for bar in sorted(bars, key=lambda b: b["time"]):
        if bar["time"] < open_ts:
            continue
        index = int((bar["time"] - open_ts) // (minutes * 60))
        block = blocks.get(index)
        if block is None:
            start = datetime.fromtimestamp(open_ts + index * minutes * 60, timezone.utc).astimezone(NEW_YORK)
            blocks[index] = Block(start, bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"], bar["delta"])
            continue
        block.high, block.low = max(block.high, bar["high"]), min(block.low, bar["low"])
        block.close = bar["close"]
        block.volume += bar["volume"]
        block.delta += bar["delta"]
    out = [blocks[k] for k in sorted(blocks)]
    cvd = 0.0
    for block in out:
        cvd += block.delta
        block.cvd = cvd
    return out


def reference_levels(prior: Optional[PriorSession], night: tuple[Optional[float], Optional[float]],
                     opening: Optional[RegimePoint]) -> list[tuple[float, str]]:
    levels = []
    if prior:
        levels += [(prior.close, "cierre de ayer: gap cerrado"), (prior.high, "máx. de ayer"), (prior.low, "mín. de ayer")]
    if night[0] is not None:
        levels += [(night[0], "máx. de la noche"), (night[1], "mín. de la noche")]
    if opening:
        levels += [(value, name) for value, name in ((opening.flip, "flip"), (opening.call_wall, "call wall"),
                                                     (opening.put_wall, "put wall")) if value]
    return levels


def annotate(blocks: Sequence[Block], levels: Sequence[tuple[float, str]],
             regimes: Sequence[RegimePoint], symbol: str) -> list[str]:
    """Add each block's remarks; return the day's key events (for the summary)."""
    events: list[str] = []
    if not blocks:
        return events
    first_open = blocks[0].open
    high, low = first_open, first_open
    broken: set[str] = set()
    change = regime_change(regimes)
    for index, block in enumerate(blocks):
        rng = block.high - block.low
        body = block.close - block.open
        if rng > 0 and body >= ABSORPTION_BODY * rng and block.delta < 0:
            block.notes.append("absorción: sube con delta negativo (compran con límites)")
        elif rng > 0 and body <= -ABSORPTION_BODY * rng and block.delta > 0:
            block.notes.append("absorción: baja con delta positivo (venden con límites)")
        previous = blocks[:index]
        if previous:
            average = sum(b.volume for b in previous) / len(previous)
            if block.volume > HIGH_VOLUME * average:
                block.notes.append("volumen alto")
        for price, name in sorted(levels, key=lambda lv: abs(lv[0] - first_open)):
            if name in broken:
                continue
            if (price > first_open and block.high >= price > high) or (price < first_open and block.low <= price < low):
                way = "sube a" if price > first_open else "baja a"
                block.notes.append(f"{way} {_p(price, symbol)} ({name})")
                broken.add(name)
                events.append(f"{block.start:%H:%M} {name} {_p(price, symbol)}")
        high, low = max(high, block.high), min(low, block.low)
        end = block.start + timedelta(minutes=BLOCK_MINUTES)
        if change and block.start <= change.at < end:
            block.notes.append(f"{change.at:%H:%M} gamma pasa a {_regime(change.regime)} (flip {_p(change.flip, symbol)})")
            events.append(f"{change.at:%H:%M} régimen gamma {_regime(change.regime)}")
    return events


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def key_points(blocks: Sequence[Block], prior: Optional[PriorSession], night_close: Optional[float],
               regimes: Sequence[RegimePoint], symbol: str) -> list[str]:
    points = []
    if blocks and prior and night_close is not None:
        night_move = night_close - prior.close
        first = blocks[0]
        if abs(night_move) >= 1 and first.delta * night_move < 0:
            points.append(
                f"La apertura NO confirmó la noche (noche {night_move:+.0f}, primer tramo delta {first.delta:+.0f}): "
                "manda la sesión regular.")
        elif abs(night_move) >= 1:
            points.append(f"La apertura confirmó la noche (noche {night_move:+.0f}, primer tramo delta {first.delta:+.0f}).")
    absorptions = [b for b in blocks if any(n.startswith("absorción") for n in b.notes)]
    if absorptions:
        points.append("Absorción a las " + ", ".join(f"{b.start:%H:%M}" for b in absorptions)
                      + ": mira si el nivel que defendían cae o aguanta después.")
    change = regime_change(regimes)
    if change:
        manual = "fade en extremos y objetivos cortos" if change.regime == "positive" else "seguir rupturas, sin fade"
        points.append(f"Cambio de régimen a las {change.at:%H:%M} → cambia el manual: {manual}.")
    if len(blocks) >= 2:
        last = blocks[-2:]
        price_move = last[-1].close - last[0].open
        cvd_move = sum(b.delta for b in last)
        threshold = DIVERGENCE_POINTS.get(symbol, 5.0)
        if abs(price_move) >= threshold and price_move * cvd_move < 0:
            word = "sube" if price_move > 0 else "baja"
            points.append(f"Divergencia en la última hora: el precio {word} {price_move:+.0f} con delta {cvd_move:+.0f} → impulso agotado.")
    if blocks and regimes and regimes[0].expected_move:
        day_range = max(b.high for b in blocks) - min(b.low for b in blocks)
        points.append(f"Rango del día {day_range:.0f} pts = {day_range / (2 * regimes[0].expected_move):.0%} "
                      f"del movimiento esperado a la apertura (±{regimes[0].expected_move:.0f}).")
    return points


def symbol_narrative(symbol: str, blocks: Sequence[Block], prior: Optional[PriorSession],
                     night: tuple[Optional[float], Optional[float]], night_close: Optional[float],
                     regimes: Sequence[RegimePoint], now: Optional[datetime] = None) -> list[str]:
    lines = [f"━━ {symbol} ━━"]
    if not blocks:
        return lines + ["Sin velas de la sesión regular (¿ATAS abierto?)."]
    opening = regimes[0] if regimes else None
    context = []
    if prior:
        gap = blocks[0].open - prior.close
        where = ("sobre" if blocks[0].open > prior.high else "bajo" if blocks[0].open < prior.low else "dentro del")
        context.append(f"Abre {_p(blocks[0].open, symbol)}, gap {gap:+.0f}, {where}{'' if where == 'dentro del' else ' el'} rango de ayer "
                       f"({_p(prior.low, symbol)}–{_p(prior.high, symbol)})")
    if night[0] is not None:
        context.append(f"noche {_p(night[1], symbol)}–{_p(night[0], symbol)}")
    if opening:
        context.append(f"gamma {_regime(opening.regime)}, flip {_p(opening.flip, symbol)}")
    lines.append(" · ".join(context))
    lines.append("")
    for block in blocks:
        end = block.start + timedelta(minutes=BLOCK_MINUTES)
        running = now is not None and now.astimezone(NEW_YORK) < end
        lines.append(
            f"{block.start:%H:%M}–{'ahora' if running else f'{end:%H:%M}'} · {_p(block.open, symbol)}→{_p(block.close, symbol)} "
            f"(máx {_p(block.high, symbol)} · mín {_p(block.low, symbol)}) · Δ {block.delta:+.0f} · CVD {block.cvd:+.0f}"
        )
        for note in block.notes:
            lines.append(f"   ↳ {note}")
    points = key_points(blocks, prior, night_close, regimes, symbol)
    if points:
        lines += ["", "Claves:"] + [f"• {point}" for point in points]
    last = regimes[-1] if regimes else None
    if last:
        lines.append(f"Ahora: {_p(blocks[-1].close, symbol)} · gamma {_regime(last.regime)} · flip {_p(last.flip, symbol)}")
    return lines


def build_narrative(sections: Mapping[str, list[str]], now: Optional[datetime] = None) -> str:
    local = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    lines = [f"📖 NARRATIVA DEL DÍA · {WEEKDAYS[local.weekday()]} {local:%d-%m} · hasta las {local:%H:%M} NY"]
    for symbol in ("ES", "NQ"):
        if symbol in sections:
            lines += [""] + sections[symbol]
    lines += ["", "Reglas fijas: absorción = cuerpo ≥25 % del rango contra el delta · volumen alto = >1,4× la media · "
              "niveles = la primera vez que se rompen."]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

def load_regimes(symbol: str, day: datetime, db_path: Optional[Path] = None, attempts: int = 5) -> list[RegimePoint]:
    """GEX snapshots of ``day`` since 09:30 NY (the session recorder writes them every minute)."""
    import duckdb

    from app.quant.atas_live import live_db_path

    path = db_path or live_db_path()
    if not Path(path).exists():
        return []
    start = datetime.combine(day.date(), RTH_OPEN, NEW_YORK).astimezone(timezone.utc).replace(tzinfo=None)
    for attempt in range(attempts):
        try:
            with duckdb.connect(str(path), read_only=True) as connection:
                rows = connection.execute(
                    "SELECT market_time, regime, gamma_flip, call_wall, put_wall, expected_move_session "
                    "FROM atas_gex_levels WHERE symbol = ? AND market_time >= ? AND market_time < ? "
                    "ORDER BY market_time",
                    [symbol, start, start + timedelta(hours=7)],
                ).fetchall()
            break
        except duckdb.IOException:  # the recorder is writing: retry in a moment
            if attempt == attempts - 1:
                return []
            clock.sleep(2)
    return [RegimePoint(t.replace(tzinfo=timezone.utc).astimezone(NEW_YORK), regime, flip, call, put, move)
            for t, regime, flip, call, put, move in rows if regime]


async def collect_narrative(now: Optional[datetime] = None) -> str:
    import asyncio

    from app.ingest.atas_live_provider import AtasLiveProvider

    now = now or datetime.now(timezone.utc)
    local = now.astimezone(NEW_YORK)
    provider = AtasLiveProvider()
    sections = {}
    for symbol in ("ES", "NQ"):
        try:
            snapshot = await provider.collect(symbol, bar_count=1500)
            bars = snapshot.get("bars") or []
        except Exception:
            bars = []
        try:
            prior = await asyncio.to_thread(prior_session, symbol, local.date())
        except Exception:
            prior = None
        night = overnight_range(bars, now)
        open_ts = datetime.combine(local.date(), RTH_OPEN, NEW_YORK).timestamp()
        before_open = [b for b in bars if b["time"] < open_ts]
        night_close = before_open[-1]["close"] if before_open else None
        regimes = await asyncio.to_thread(load_regimes, symbol, local)
        blocks = session_blocks(bars, local)
        prior_levels = reference_levels(prior, night, regimes[0] if regimes else None)
        annotate(blocks, prior_levels, regimes, symbol)
        sections[symbol] = symbol_narrative(symbol, blocks, prior, night, night_close, regimes, now)
    return build_narrative(sections, now)
