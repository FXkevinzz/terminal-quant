"""Auction market theory: session volume profile, value area, initial balance,
and the H8 day-trading setups (preregistered 2026-12-01).

Profile: each bar's volume is spread evenly over its high-low range in cells of
``bin_size`` points; POC is the fullest cell; the value area grows from the POC
(adding the larger neighbouring cell each step) until it holds 70 % of the
session volume. Regular session = 09:30-16:00 New York. IB = first hour.

Setups (exact rules in docs/research/hypotheses.yaml, H8):
  A1 regla del 80 %, A2 rechazo en el borde del valor, A3 ruptura del IB,
  A4 ruptura fallida del IB. Entry at the next bar open; exit at stop, target
  or 16:00; a bar touching both counts as the stop; 1 tick + commission per side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
from scipy import stats as sstats

from app.quant.stats import benjamini_hochberg
from app.storage.db import DUCKDB_PATH

NEW_YORK = ZoneInfo("America/New_York")
RTH_OPEN, RTH_CLOSE, IB_END = time(9, 30), time(16, 0), time(10, 30)
A2_LAST = time(15, 0)
VALUE_SHARE = 0.70
TICK = {"ES": 0.25, "NQ": 0.25}
POINT_VALUE = {"ES": 50.0, "NQ": 20.0}
COMMISSION_USD = 2.25
DEVELOPMENT_END = date(2026, 6, 1)
HOLDOUT_END = date(2026, 11, 28)
MIN_TRADES = 30
SETUP_LABELS = {
    "A1_regla_80": "Regla del 80 % (vuelta al valor)",
    "A2_rechazo_borde_valor": "Rechazo en VAH/VAL → POC",
    "A3_ruptura_IB": "Ruptura del Initial Balance",
    "A4_ruptura_fallida_IB": "Ruptura fallida del IB",
}


# --------------------------------------------------------------------------
# Bars and sessions
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Bar:
    start: datetime  # bar open, New York time
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Auction:
    day: date
    open: float
    high: float
    low: float
    close: float
    poc: float
    vah: float
    val: float
    ib_high: Optional[float]
    ib_low: Optional[float]
    volume: float


def load_rth_sessions(symbol: str, interval: int = 900, db_path: Optional[Path] = None) -> dict[date, list[Bar]]:
    """Regular-session bars grouped by New York date (bars that open 09:30..15:59)."""
    with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
        rows = connection.execute(
            "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, interval],
        ).fetchall()
    return group_rth(rows)


def group_rth(rows: Sequence[tuple]) -> dict[date, list[Bar]]:
    sessions: dict[date, list[Bar]] = {}
    for ts, o, h, low, c, v in rows:
        moment = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(NEW_YORK)
        if RTH_OPEN <= moment.time() < RTH_CLOSE and moment.weekday() < 5:
            sessions.setdefault(moment.date(), []).append(Bar(moment, float(o), float(h), float(low), float(c), float(v or 0)))
    return sessions


def volume_profile(bars: Sequence[Bar], bin_size: float = 1.0) -> dict[float, float]:
    profile: dict[float, float] = {}
    for bar in bars:
        lo = math.floor(bar.low / bin_size) * bin_size
        hi = math.floor(bar.high / bin_size) * bin_size
        cells = int(round((hi - lo) / bin_size)) + 1
        share = (bar.volume or 0.0) / cells
        for k in range(cells):
            price = round(lo + k * bin_size, 4)
            profile[price] = profile.get(price, 0.0) + share
    return profile


def value_area(profile: dict[float, float], share: float = VALUE_SHARE) -> tuple[float, float, float]:
    """(POC, VAL, VAH) of a profile."""
    prices = sorted(profile)
    volumes = [profile[p] for p in prices]
    total = sum(volumes)
    poc_i = int(np.argmax(volumes))
    lo = hi = poc_i
    covered = volumes[poc_i]
    while total > 0 and covered < share * total and (lo > 0 or hi < len(prices) - 1):
        below = volumes[lo - 1] if lo > 0 else -1.0
        above = volumes[hi + 1] if hi < len(prices) - 1 else -1.0
        if above >= below:
            hi += 1
            covered += above
        else:
            lo -= 1
            covered += below
    return prices[poc_i], prices[lo], prices[hi]


def build_auction(day: date, bars: Sequence[Bar], bin_size: float = 1.0) -> Optional[Auction]:
    if not bars:
        return None
    poc, val, vah = value_area(volume_profile(bars, bin_size))
    ib = [b for b in bars if b.start.time() < IB_END]
    return Auction(
        day=day, open=bars[0].open, high=max(b.high for b in bars), low=min(b.low for b in bars),
        close=bars[-1].close, poc=poc, vah=vah, val=val,
        ib_high=max(b.high for b in ib) if ib else None, ib_low=min(b.low for b in ib) if ib else None,
        volume=sum(b.volume for b in bars),
    )


def open_type(open_price: float, prior: Auction) -> str:
    if open_price > prior.vah:
        return "arriba del valor"
    if open_price < prior.val:
        return "debajo del valor"
    return "dentro del valor"


# --------------------------------------------------------------------------
# Setups
# --------------------------------------------------------------------------

@dataclass
class Signal:
    setup: str
    direction: int  # +1 long, -1 short
    signal_index: int  # bar whose close triggers; entry at the next bar's open
    stop: float
    target: float


def find_signals(bars: Sequence[Bar], prior: Auction, tick: float) -> list[Signal]:
    out: list[Signal] = []
    if len(bars) < 6:
        return out
    # A1: open outside prior value, two consecutive closes inside -> to the other side.
    side = open_type(bars[0].open, prior)
    if side != "dentro del valor":
        inside = 0
        for i, bar in enumerate(bars):
            inside = inside + 1 if prior.val <= bar.close <= prior.vah else 0
            if inside == 2:
                extreme = [b for b in bars[: i + 1]]
                if side == "arriba del valor":
                    out.append(Signal("A1_regla_80", -1, i, max(b.high for b in extreme) + tick, prior.val))
                else:
                    out.append(Signal("A1_regla_80", 1, i, min(b.low for b in extreme) - tick, prior.vah))
                break
    # A2: poke beyond a prior value edge and close back inside, 10:30-15:00 -> to POC.
    done = set()
    for i, bar in enumerate(bars):
        t = bar.start.time()
        if not (IB_END <= t < A2_LAST):
            continue
        if -1 not in done and bar.high > prior.vah and prior.val <= bar.close < prior.vah:
            out.append(Signal("A2_rechazo_borde_valor", -1, i, bar.high + tick, prior.poc))
            done.add(-1)
        if 1 not in done and bar.low < prior.val and prior.val < bar.close <= prior.vah:
            out.append(Signal("A2_rechazo_borde_valor", 1, i, bar.low - tick, prior.poc))
            done.add(1)
    # A3 / A4 need today's IB.
    ib = [b for b in bars if b.start.time() < IB_END]
    after = [(i, b) for i, b in enumerate(bars) if b.start.time() >= IB_END]
    if ib and after:
        ibh, ibl = max(b.high for b in ib), min(b.low for b in ib)
        mid, rng = (ibh + ibl) / 2, ibh - ibl
        for i, bar in after:  # A3: first close outside the IB
            if bar.close > ibh:
                out.append(Signal("A3_ruptura_IB", 1, i, mid, ibh + rng))
                break
            if bar.close < ibl:
                out.append(Signal("A3_ruptura_IB", -1, i, mid, ibl - rng))
                break
        closed_outside = False
        for i, bar in after:  # A4: poke outside, close inside, no earlier close outside
            if bar.high > ibh and bar.close <= ibh and not closed_outside:
                out.append(Signal("A4_ruptura_fallida_IB", -1, i, bar.high + tick, mid))
                break
            if bar.low < ibl and bar.close >= ibl and not closed_outside:
                out.append(Signal("A4_ruptura_fallida_IB", 1, i, bar.low - tick, mid))
                break
            if bar.close > ibh or bar.close < ibl:
                closed_outside = True
    return out


@dataclass
class Trade:
    setup: str
    symbol: str
    day: date
    direction: int
    entry_time: str
    entry: float
    stop: float
    target: float
    exit: float
    exit_reason: str
    net_points: float
    risk_points: float

    @property
    def r_multiple(self) -> float:
        return self.net_points / self.risk_points if self.risk_points > 0 else 0.0


def cost_points(symbol: str) -> float:
    """Round trip: 1 tick of slippage and the commission on each side."""
    return 2 * TICK[symbol] + 2 * COMMISSION_USD / POINT_VALUE[symbol]


def simulate(bars: Sequence[Bar], signal: Signal, symbol: str, day: date) -> Optional[Trade]:
    k = signal.signal_index + 1
    if k >= len(bars):
        return None
    entry = bars[k].open
    d = signal.direction
    risk = (entry - signal.stop) * d
    reward = (signal.target - entry) * d
    if risk <= 0 or reward <= 0:
        return None  # price already beyond the stop or the target at entry
    exit_price, reason = bars[-1].close, "cierre 16:00"
    for bar in bars[k:]:
        hit_stop = bar.low <= signal.stop if d > 0 else bar.high >= signal.stop
        hit_target = bar.high >= signal.target if d > 0 else bar.low <= signal.target
        if hit_stop:  # conservative when both are touched in the same bar
            exit_price, reason = signal.stop, "stop"
            break
        if hit_target:
            exit_price, reason = signal.target, "objetivo"
            break
    net = (exit_price - entry) * d - cost_points(symbol)
    return Trade(signal.setup, symbol, day, d, bars[k].start.strftime("%H:%M"), entry, signal.stop,
                 signal.target, exit_price, reason, round(net, 4), round(risk, 4))


def run_setups(sessions: dict[date, list[Bar]], symbol: str, bin_size: float = 1.0) -> list[Trade]:
    trades: list[Trade] = []
    days = sorted(sessions)
    for prev_day, day in zip(days, days[1:]):
        prior = build_auction(prev_day, sessions[prev_day], bin_size)
        if prior is None:
            continue
        for signal in find_signals(sessions[day], prior, TICK[symbol]):
            trade = simulate(sessions[day], signal, symbol, day)
            if trade:
                trades.append(trade)
    return trades


# --------------------------------------------------------------------------
# H8 evaluation
# --------------------------------------------------------------------------

@dataclass
class CellStats:
    trades: int
    mean_points: Optional[float]
    hit_rate: Optional[float]
    profit_factor: Optional[float]
    mean_r: Optional[float]
    t: Optional[float]
    p_value: Optional[float]
    total_points: float
    control_mean_points: Optional[float] = None


def cell_stats(trades: Sequence[Trade], control: Optional[float] = None) -> CellStats:
    values = np.array([t.net_points for t in trades])
    if len(values) < 2:
        return CellStats(len(values), float(values.mean()) if len(values) else None, None, None, None, None, None,
                         float(values.sum()) if len(values) else 0.0, control)
    test = sstats.ttest_1samp(values, 0.0, alternative="greater")
    gains, losses = values[values > 0].sum(), -values[values < 0].sum()
    return CellStats(
        trades=len(values), mean_points=float(values.mean()), hit_rate=float((values > 0).mean()),
        profit_factor=float(gains / losses) if losses > 0 else None,
        mean_r=float(np.mean([t.r_multiple for t in trades])), t=float(test.statistic), p_value=float(test.pvalue),
        total_points=float(values.sum()), control_mean_points=control,
    )


def random_direction_control(sessions: dict[date, list[Bar]], trades: Sequence[Trade], symbol: str,
                             seed: int = 7, repeats: int = 20) -> Optional[float]:
    """Same entry bars and stop/target distances, random direction: what the timing alone earns."""
    rng = np.random.default_rng(seed)
    results = []
    for trade in trades:
        bars = sessions[trade.day]
        k = next((i for i, b in enumerate(bars) if b.start.strftime("%H:%M") == trade.entry_time), None)
        if k is None or k == 0:
            continue
        risk, reward = abs(trade.entry - trade.stop), abs(trade.target - trade.entry)
        for _ in range(repeats):
            d = 1 if rng.random() < 0.5 else -1
            entry = bars[k].open
            sim = simulate(bars, Signal(trade.setup, d, k - 1, entry - d * risk, entry + d * reward), symbol, trade.day)
            if sim:
                results.append(sim.net_points)
    return float(np.mean(results)) if results else None


@dataclass
class H8Cell:
    setup: str
    label: str
    symbol: str
    development: CellStats
    q_value: Optional[float] = None
    passed: bool = False
    holdout: Optional[CellStats] = None  # None = locked
    holdout_passed: Optional[bool] = None
    recent: list[dict] = field(default_factory=list)  # last development trades, for the UI


@dataclass
class H8Report:
    cells: list[H8Cell]
    sessions: dict[str, int]
    first_day: Optional[str]
    development_end: str = DEVELOPMENT_END.isoformat()
    cost_points: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def evaluate_h8(sessions_by_symbol: dict[str, dict[date, list[Bar]]]) -> H8Report:
    cells: list[H8Cell] = []
    first = None
    holdouts: list[list[Trade]] = []
    for symbol, sessions in sessions_by_symbol.items():
        if len(sessions) < 30:
            continue
        first = min(first or min(sessions), min(sessions))
        trades = run_setups(sessions, symbol)
        for setup in SETUP_LABELS:
            mine = [t for t in trades if t.setup == setup]
            dev = [t for t in mine if t.day < DEVELOPMENT_END]
            hold = [t for t in mine if DEVELOPMENT_END <= t.day < HOLDOUT_END]
            control = random_direction_control(sessions, dev, symbol)
            cell = H8Cell(setup, SETUP_LABELS[setup], symbol, cell_stats(dev, control))
            cell.recent = [
                {"day": t.day.isoformat(), "entry_time": t.entry_time, "direction": "largo" if t.direction > 0 else "corto",
                 "entry": t.entry, "stop": t.stop, "target": t.target, "exit": t.exit, "reason": t.exit_reason,
                 "net_points": t.net_points}
                for t in dev[-8:]
            ]
            cells.append(cell)
            holdouts.append(hold)
    p_values = [c.development.p_value if c.development.p_value is not None else 1.0 for c in cells]
    for cell, q, hold in zip(cells, benjamini_hochberg(p_values) if cells else [], holdouts):
        cell.q_value = q
        d = cell.development
        cell.passed = bool(d.trades >= MIN_TRADES and d.mean_points is not None and d.mean_points > 0 and q < 0.05)
        if cell.passed:
            cell.holdout = cell_stats(hold)
            cell.holdout_passed = bool(cell.holdout.p_value is not None and cell.holdout.p_value < 0.10)
    report = H8Report(
        cells=cells,
        sessions={s: len(v) for s, v in sessions_by_symbol.items()},
        first_day=first.isoformat() if first else None,
        cost_points={s: round(cost_points(s), 3) for s in sessions_by_symbol},
    )
    if not cells:
        report.notes.append("Sin sesiones suficientes de 15 min: importa la serie continua de ATAS.")
    return report


def run_h8(db_path: Optional[Path] = None) -> H8Report:
    try:
        data = {s: load_rth_sessions(s, 900, db_path) for s in ("ES", "NQ")}
    except duckdb.Error:
        data = {}
    return evaluate_h8(data)
