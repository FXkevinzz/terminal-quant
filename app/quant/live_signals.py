"""Live trading signals with their evidence, for day trading and scalping.

Every signal says what the research found about it, so an alert is never
mistaken for a proven edge:

* AMT setups (H8 rules, on 15-min bars built from today's ATAS 1-min bars and
  the prior session's volume profile), each tagged with its H8 result;
* R5 "no perseguir" (forward candidate from the trader's own journal);
* scalping context: developing profile of today (POC / value area), open type,
  distances to the prior value area and POC, IB, noise stops from HAR;
* options context: gamma regime, flip zone, nearest brake/accelerator nodes.

Every setup signal is written once to the signal ledger (forward test) with
its entry, stop and target; ``evaluate_ledger`` closes them later with real
1-min bars (stop / target / 16:00), so each setup accumulates out-of-sample
results that can be read next to its H8 history.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb

from app.quant.auction import (
    IB_END,
    NEW_YORK,
    RTH_CLOSE,
    RTH_OPEN,
    SETUP_LABELS,
    TICK,
    Auction,
    Bar,
    Signal,
    build_auction,
    cost_points,
    find_signals,
    open_type,
    value_area,
    volume_profile,
)
from app.quant.vwap_hvn import (
    SETUP_LABELS as VWAP_HVN_LABELS,
    active_levels,
    chart_settings,
    hvn_blocks,
    hvn_signals,
    levels_with_touches,
    session_vwap,
    vwap_signals,
)
from app.storage import db

ALL_LABELS = {**SETUP_LABELS, **VWAP_HVN_LABELS}

NO_CHASE_BARS = 30


def ledger_path() -> Path:
    return db._env_path("SIGNAL_LEDGER_PATH", Path("data/clean/signal_ledger.duckdb"))


LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_ledger (
    signal_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    day DATE NOT NULL,
    symbol VARCHAR NOT NULL,
    setup VARCHAR NOT NULL,
    direction INTEGER NOT NULL,
    signal_bar TIMESTAMP NOT NULL,
    entry_time TIMESTAMP,
    entry DOUBLE,
    stop DOUBLE,
    target DOUBLE,
    exit_time TIMESTAMP,
    exit DOUBLE,
    exit_reason VARCHAR,
    net_points DOUBLE
)
"""
LEDGER_MIGRATIONS = ("ALTER TABLE signal_ledger ADD COLUMN IF NOT EXISTS operable BOOLEAN",)


# --------------------------------------------------------------------------
# Bars from the live dashboard
# --------------------------------------------------------------------------

def minute_bars(raw: Sequence[Mapping[str, Any]]) -> list[Bar]:
    out = []
    for bar in raw:
        moment = datetime.fromtimestamp(bar["time"], timezone.utc).astimezone(NEW_YORK)
        out.append(Bar(moment, float(bar["open"]), float(bar["high"]), float(bar["low"]),
                       float(bar["close"]), float(bar.get("volume") or 0)))
    return sorted(out, key=lambda b: b.start)


def rth_today(bars: Sequence[Bar], day: date) -> list[Bar]:
    return [b for b in bars if b.start.date() == day and RTH_OPEN <= b.start.time() < RTH_CLOSE]


def to_15m(bars: Sequence[Bar]) -> list[Bar]:
    """Complete 15-min buckets only (the H8 rules run on closed 15-min bars)."""
    buckets: dict[datetime, list[Bar]] = {}
    for bar in bars:
        start = bar.start.replace(minute=bar.start.minute - bar.start.minute % 15, second=0, microsecond=0)
        buckets.setdefault(start, []).append(bar)
    out = []
    for start, group in sorted(buckets.items()):
        if len(group) < 15:
            continue
        out.append(Bar(start, group[0].open, max(b.high for b in group), min(b.low for b in group),
                       group[-1].close, sum(b.volume for b in group)))
    return out


# --------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------

@dataclass
class SetupSignal:
    setup: str
    label: str
    direction: str  # largo | corto
    status: str  # activa (entrada en la próxima vela) | disparada hoy
    signal_time: str
    entry_ref: float
    stop: float
    target: float
    risk_points: float
    reward_points: float
    evidence: str
    evidence_level: str  # rechazada | sin_ventaja | candidata | validada
    reward_risk: Optional[float] = None
    operable: bool = True
    hidden_reason: str = ""  # why it is not shown as operable (the ledger still records it)


@dataclass
class LiveSignals:
    symbol: str
    as_of: str
    price: Optional[float]
    session: str  # "regular" | "fuera de sesión"
    auction: dict[str, Any] = field(default_factory=dict)
    setups: list[SetupSignal] = field(default_factory=list)
    no_chase: Optional[dict[str, Any]] = None
    scalping: dict[str, Any] = field(default_factory=dict)
    vwap: Optional[dict[str, Any]] = None
    hvn: dict[str, Any] = field(default_factory=dict)
    options: Optional[dict[str, Any]] = None
    notes: list[str] = field(default_factory=list)


def evidence_for(setup: str, symbol: str, h8: Any) -> tuple[str, str]:
    """Human summary + level from the study results (H8 or H9 report, or a list of them)."""
    reports = h8 if isinstance(h8, (list, tuple)) else [h8]
    cells = [c for report in reports for c in getattr(report, "cells", [])]
    cell = next((c for c in cells if c.setup == setup and c.symbol == symbol), None)
    if cell is None or cell.development.mean_points is None:
        return "Sin historial evaluado todavía.", "sin_ventaja"
    d = cell.development
    study = "H9" if setup in VWAP_HVN_LABELS else "H8"
    base = (f"{study} {d.trades} ops: {d.mean_points:+.2f} pts/op netos, acierto {d.hit_rate * 100:.0f} %, "
            f"PF {d.profit_factor:.2f}" if d.profit_factor else f"{study} {d.trades} ops: {d.mean_points:+.2f} pts/op")
    if cell.passed and cell.holdout_passed:
        return base + " · VALIDADA (desarrollo y reserva).", "validada"
    if d.t is not None and d.t < -2 and d.mean_points < 0:
        return base + " · RECHAZADA: pierde de forma significativa. No la operes.", "rechazada"
    if d.mean_points > 0:
        return base + f" · sin ventaja demostrada (p = {d.p_value:.2f}): candidata a test forward.", "candidata"
    return base + f" · sin ventaja (p = {d.p_value:.2f}).", "sin_ventaja"


def no_chase(bars: Sequence[Bar]) -> Optional[dict[str, Any]]:
    """R5: last 30 one-minute bars down -> no shorts; up -> no longs."""
    if len(bars) <= NO_CHASE_BARS:
        return None
    # Same definition as the tested rule (execution_rules R5): last close - open 31 minutes ago, any size.
    move = bars[-1].close - bars[-1 - NO_CHASE_BARS].open
    small = " (movimiento pequeño)" if abs(move) < 4 * TICK.get("ES", 0.25) else ""
    if move < 0:
        blocked, text = "cortos", f"Últimos 30 min bajistas ({move:+.2f} pts{small}): no abras CORTOS persiguiendo."
    elif move > 0:
        blocked, text = "largos", f"Últimos 30 min alcistas ({move:+.2f} pts{small}): no abras LARGOS persiguiendo."
    else:
        blocked, text = None, "Últimos 30 min planos."
    return {"blocked": blocked, "move_points": round(move, 2), "message": text,
            "evidence": "R5 (no perseguir): mídelo con tu propio diario en la web; sin significación probada."}


def build_live_signals(
    symbol: str,
    dashboard: Optional[Mapping[str, Any]],
    prior_sessions: Mapping[date, Sequence[Bar]],
    h8: Any = None,
    plan: Any = None,
    now: Optional[datetime] = None,
    recent_minutes: Sequence[Bar] = (),
) -> LiveSignals:
    now = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    today = now.date()
    raw = (dashboard or {}).get("bars") or []
    bars = minute_bars(raw)
    price = bars[-1].close if bars else None
    in_session = now.weekday() < 5 and RTH_OPEN <= now.time() < RTH_CLOSE
    out = LiveSignals(symbol, now.isoformat(), price, "regular" if in_session else "fuera de sesión")

    prior_days = sorted(d for d in prior_sessions if d < today)
    prior: Optional[Auction] = build_auction(prior_days[-1], prior_sessions[prior_days[-1]]) if prior_days else None
    rth = rth_today(bars, today)
    if prior is None:
        out.notes.append("Sin sesión anterior en la base de datos: ejecuta el mantenimiento diario.")
    else:
        out.auction["prior"] = {k: getattr(prior, k) for k in ("day", "poc", "vah", "val", "high", "low", "close")}
        out.auction["prior"]["day"] = prior.day.isoformat()
    if rth:
        poc, val, vah = value_area(volume_profile(rth, 1.0))
        ib = [b for b in rth if b.start.time() < IB_END]
        out.auction["today"] = {
            "open": rth[0].open, "high": max(b.high for b in rth), "low": min(b.low for b in rth),
            "developing_poc": poc, "developing_val": val, "developing_vah": vah,
            "ib_high": max(b.high for b in ib) if ib else None, "ib_low": min(b.low for b in ib) if ib else None,
            "ib_complete": now.time() >= IB_END,
            "open_type": open_type(rth[0].open, prior) if prior else None,
        }
    bars15 = to_15m(rth) if rth else []
    if prior is not None and bars15:
        for signal in find_signals(bars15, prior, TICK[symbol]):
            out.setups.append(_setup_signal(symbol, signal, bars15, h8))
    if bars15:
        for signal in vwap_signals(bars15, TICK[symbol]):
            out.setups.append(_setup_signal(symbol, signal, bars15, h8))
    if rth and price is not None:
        point = session_vwap(rth)[-1]
        z = (price - point.vwap) / point.sd if point.sd > 0 else 0.0
        out.vwap = {
            "vwap": round(point.vwap, 2), "sd": round(point.sd, 2),
            "band_1": [round(point.vwap - point.sd, 2), round(point.vwap + point.sd, 2)],
            "band_2": [round(point.vwap - 2 * point.sd, 2), round(point.vwap + 2 * point.sd, 2)],
            "z": round(z, 2), "distance": round(price - point.vwap, 2),
            "side": "por encima" if price > point.vwap else "por debajo",
        }
    # HVN replica: DB minutes (previous days) + live minutes (today), deduplicated by time.
    merged = {b.start: b for b in recent_minutes}
    merged.update({b.start: b for b in bars})
    minutes = [merged[k] for k in sorted(merged)]
    if minutes and price is not None:
        levels = levels_with_touches(hvn_blocks(minutes, TICK[symbol], settings=chart_settings(symbol)), minutes)
        live = active_levels(levels, now)
        hvn = sorted((lv for lv in live if lv.kind == "hvn"), key=lambda lv: abs((lv.low + lv.high) / 2 - price))
        pocs = sorted((lv for lv in live if lv.kind == "naked_poc"), key=lambda lv: abs(lv.low - price))
        fmt = lambda lv: {"low": lv.low, "high": lv.high, "block": lv.block_start.strftime("%d-%m %H:%M"),
                          "distance": round(((lv.low + lv.high) / 2) - price, 2)}  # noqa: E731
        out.hvn = {
            "above": [fmt(lv) for lv in hvn if lv.low > price][:3],
            "below": [fmt(lv) for lv in hvn if lv.high < price][:3],
            "inside": [fmt(lv) for lv in hvn if lv.low <= price <= lv.high][:1],
            "naked_pocs": [fmt(lv) for lv in pocs][:4],
        }
        if rth:
            today_levels = [lv for lv in levels if lv.kind == "hvn"]
            for signal in hvn_signals(rth, today_levels, TICK[symbol]):
                out.setups.append(_setup_signal_1m(symbol, signal, rth, h8))
    if price is not None and prior is not None:
        where = "por encima del valor" if price > prior.vah else "por debajo del valor" if price < prior.val else "dentro del valor"
        out.scalping = {
            "where": where,
            "to_prior_vah": round(prior.vah - price, 2),
            "to_prior_val": round(prior.val - price, 2),
            "to_prior_poc": round(prior.poc - price, 2),
        }
        if rth:
            out.scalping["to_developing_poc"] = round(out.auction["today"]["developing_poc"] - price, 2)
    if plan is not None and getattr(plan, "stop_50", None):
        out.scalping.update({
            "noise_stop_50": round(plan.stop_50, 2), "noise_stop_25": round(plan.stop_25, 2),
            "holding_minutes": plan.holding_minutes, "vol_percentile": round(plan.regime_percentile, 0),
        })
    out.no_chase = no_chase(bars)
    exposure = (dashboard or {}).get("exposure")
    if exposure:
        out.options = {
            "regime": exposure.get("regime"), "confidence": exposure.get("regime_confidence"),
            "flip": exposure.get("gamma_flip"), "flip_zone": exposure.get("flip_zone"),
            "expected_move_session": exposure.get("expected_move_session"),
            "nodes": sorted(exposure.get("nodes") or [], key=lambda n: abs(n["distance"]))[:4],
        }
    if not in_session:
        out.notes.append("Fuera de la sesión regular (09:30-16:00 NY): los setups AMT sólo se evalúan en sesión.")
    noise = getattr(plan, "stop_50", None) if plan is not None else None
    for setup in out.setups:
        screen_setup(setup, noise)
    return out


MIN_REWARD_RISK = 1.0


def screen_setup(setup: SetupSignal, noise_stop: Optional[float] = None) -> SetupSignal:
    """Mark a setup operable or not, without touching its tested rule (stop/target stay as studied).

    Hidden: rejected or without edge in its history (only candidates and
    validated ones are shown), stop or target already behind the entry,
    reward/risk below 1, or a stop inside the noise of the next minutes.
    """
    risk, reward = setup.risk_points, setup.reward_points
    setup.reward_risk = round(reward / risk, 2) if risk > 0 else None
    reason = ""
    if setup.evidence_level == "rechazada":
        reason = "rechazada por su historial"
    elif setup.evidence_level == "sin_ventaja":
        reason = "sin ventaja en su historial (media ≤ 0 o sin historial)"
    elif risk <= 0 or reward <= 0:
        reason = "el precio de entrada ya está más allá del stop o del objetivo"
    elif setup.reward_risk < MIN_REWARD_RISK:
        reason = f"beneficio/riesgo {setup.reward_risk:.2f} (< {MIN_REWARD_RISK:.0f}): arriesgas más de lo que buscas"
    elif noise_stop and risk < noise_stop:
        reason = f"stop de {risk:.2f} pts dentro del ruido ({noise_stop:.2f} pts)"
    setup.operable, setup.hidden_reason = not reason, reason
    return setup


def _setup_signal_1m(symbol: str, signal: Signal, bars1: Sequence[Bar], h8: Any) -> SetupSignal:
    trigger = bars1[signal.signal_index]
    nxt = bars1[signal.signal_index + 1].open if signal.signal_index + 1 < len(bars1) else trigger.close
    evidence, level = evidence_for(signal.setup, symbol, h8)
    d = signal.direction
    return SetupSignal(
        setup=signal.setup, label=ALL_LABELS[signal.setup], direction="largo" if d > 0 else "corto",
        status="activa (entrada en el próximo minuto)" if signal.signal_index == len(bars1) - 1 else "disparada hoy",
        signal_time=(trigger.start + timedelta(minutes=1)).strftime("%H:%M"), entry_ref=round(nxt, 2),
        stop=round(signal.stop, 2), target=round(signal.target, 2),
        risk_points=round((nxt - signal.stop) * d, 2), reward_points=round((signal.target - nxt) * d, 2),
        evidence=evidence, evidence_level=level,
    )


def _setup_signal(symbol: str, signal: Signal, bars15: Sequence[Bar], h8: Any) -> SetupSignal:
    trigger = bars15[signal.signal_index]
    next_open = bars15[signal.signal_index + 1].open if signal.signal_index + 1 < len(bars15) else trigger.close
    active = signal.signal_index == len(bars15) - 1
    evidence, level = evidence_for(signal.setup, symbol, h8)
    d = signal.direction
    return SetupSignal(
        setup=signal.setup,
        label=ALL_LABELS[signal.setup],
        direction="largo" if d > 0 else "corto",
        status="activa (entrada en la próxima vela de 15 min)" if active else "disparada hoy",
        signal_time=(trigger.start + timedelta(minutes=15)).strftime("%H:%M"),
        entry_ref=round(next_open, 2),
        stop=round(signal.stop, 2),
        target=round(signal.target, 2),
        risk_points=round((next_open - signal.stop) * d, 2),
        reward_points=round((signal.target - next_open) * d, 2),
        evidence=evidence,
        evidence_level=level,
    )


# --------------------------------------------------------------------------
# Ledger (forward test of every setup signal)
# --------------------------------------------------------------------------

def record_signals(signals: LiveSignals, path: Optional[Path] = None) -> int:
    """Store each setup signal once (id = day + symbol + setup + direction)."""
    if not signals.setups:
        return 0
    target = path or ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    day = datetime.fromisoformat(signals.as_of).date()
    new = 0
    with duckdb.connect(str(target)) as connection:
        connection.execute(LEDGER_SCHEMA)
        for migration in LEDGER_MIGRATIONS:
            connection.execute(migration)
        for s in signals.setups:
            signal_id = f"{day.isoformat()}|{signals.symbol}|{s.setup}|{s.direction}"
            exists = connection.execute("SELECT 1 FROM signal_ledger WHERE signal_id = ?", [signal_id]).fetchall()
            if exists:
                continue
            hh, mm = map(int, s.signal_time.split(":"))
            signal_bar = datetime.combine(day, time(hh, mm), tzinfo=NEW_YORK).astimezone(timezone.utc).replace(tzinfo=None)
            connection.execute(
                "INSERT INTO signal_ledger (signal_id, created_at, day, symbol, setup, direction, signal_bar, stop, target, "
                "operable) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [signal_id, datetime.now(timezone.utc).replace(tzinfo=None), day, signals.symbol, s.setup,
                 1 if s.direction == "largo" else -1, signal_bar, s.stop, s.target, s.operable],
            )
            new += 1
    return new


def evaluate_ledger(minute_bars_by_symbol: Mapping[str, Sequence[Bar]], path: Optional[Path] = None,
                    now: Optional[datetime] = None) -> int:
    """Close pending signals with real 1-min bars: entry at the open after the signal, stop first."""
    target = path or ledger_path()
    if not target.exists():
        return 0
    now = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    closed = 0
    with duckdb.connect(str(target)) as connection:
        connection.execute(LEDGER_SCHEMA)
        pending = connection.execute(
            "SELECT signal_id, day, symbol, direction, signal_bar, stop, target FROM signal_ledger WHERE exit_reason IS NULL"
        ).fetchall()
        for signal_id, day, symbol, direction, signal_bar, stop, tgt in pending:
            session_end = datetime.combine(day, RTH_CLOSE, tzinfo=NEW_YORK)
            start = signal_bar.replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
            bars = [b for b in minute_bars_by_symbol.get(symbol, []) if start <= b.start < session_end]
            if not bars:
                continue
            entry = bars[0].open
            exit_price, reason, exit_time = None, None, None
            for bar in bars:
                hit_stop = bar.low <= stop if direction > 0 else bar.high >= stop
                hit_target = bar.high >= tgt if direction > 0 else bar.low <= tgt
                if hit_stop:
                    exit_price, reason, exit_time = stop, "stop", bar.start
                    break
                if hit_target:
                    exit_price, reason, exit_time = tgt, "objetivo", bar.start
                    break
            if reason is None:
                if now < session_end:
                    continue  # still open: wait
                exit_price, reason, exit_time = bars[-1].close, "cierre 16:00", bars[-1].start
            net = (exit_price - entry) * direction - cost_points(symbol)
            connection.execute(
                "UPDATE signal_ledger SET entry_time = ?, entry = ?, exit_time = ?, exit = ?, exit_reason = ?, net_points = ? "
                "WHERE signal_id = ?",
                [bars[0].start.astimezone(timezone.utc).replace(tzinfo=None), entry,
                 exit_time.astimezone(timezone.utc).replace(tzinfo=None), exit_price, reason, round(net, 4), signal_id],
            )
            closed += 1
    return closed


def ledger_summary(path: Optional[Path] = None) -> list[dict[str, Any]]:
    target = path or ledger_path()
    if not target.exists():
        return []
    try:
        connection = duckdb.connect(str(target), read_only=True)
    except duckdb.Error:  # the web may be writing it right now
        return []
    with connection:
        tables = {r[0] for r in connection.execute("SHOW TABLES").fetchall()}
        if "signal_ledger" not in tables:
            return []
        rows = connection.execute(
            "SELECT symbol, setup, COUNT(*), COUNT(net_points), AVG(net_points), "
            "AVG(CASE WHEN net_points > 0 THEN 1.0 ELSE 0.0 END), SUM(net_points) "
            "FROM signal_ledger GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
    return [
        {"symbol": s, "setup": setup, "label": ALL_LABELS.get(setup, setup), "signals": n, "closed": closed,
         "mean_points": mean, "hit_rate": hit if closed else None, "total_points": total}
        for s, setup, n, closed, mean, hit, total in rows
    ]


def to_dict(signals: LiveSignals) -> dict[str, Any]:
    return asdict(signals)
