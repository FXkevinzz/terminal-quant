"""Session VWAP with bands, a replica of the HVN Profile @Nobel_Fx levels,
and the H9 setups (preregistered 2026-12-01).

HVN replica: one volume profile per 30-minute block; the profile is smoothed
with two passes of a 3-cell moving average; cells at or above a threshold of
the block's smoothed maximum are HVN; contiguous HVN cells (gaps of up to 3
ticks bridged) form a cluster when it is wide enough and, optionally, holds
enough volume. Two sets of settings: ``H9_SETTINGS`` (75 %, 5 ticks, the ones
on the chart when H9 was preregistered: the study keeps them) and
``CHART_SETTINGS`` (the trader's current chart, 03-12-2026: 85 %, ES 8 ticks
and 1500 contracts, NQ 16 ticks and 600), used for the live levels; each block's POC is extended until price touches it
(touches in the 5 bars right after the block are ignored). Without per-price
volume, each 1-min bar's volume is spread evenly over its range: the levels
are an approximation of the indicator, not a copy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import numpy as np

from app.quant.auction import (
    NEW_YORK,
    TICK,
    Bar,
    CellStats,
    Signal,
    Trade,
    cell_stats,
    group_rth,
    simulate,
)
from app.quant.stats import benjamini_hochberg
from app.storage.db import DUCKDB_PATH

BLOCK_MINUTES = 30
SMOOTHING_PASSES = 2
HVN_THRESHOLD = 0.75
MIN_CLUSTER_TICKS = 5
GAP_TOLERANCE_TICKS = 3
TOUCH_GRACE_BARS = 5
BAND_SD = 2.0
DEVELOPMENT_END = date(2026, 6, 1)
HOLDOUT_END = date(2026, 11, 28)
MIN_TRADES = 30
SETUP_LABELS = {
    "V1_banda_2sd_a_vwap": "VWAP: vuelta desde la banda 2σ",
    "V2_pullback_vwap": "VWAP: pullback en tendencia",
    "N1_rechazo_hvn": "HVN: rechazo en cluster no tocado",
}


# --------------------------------------------------------------------------
# VWAP
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class VwapPoint:
    vwap: float
    sd: float

    def band(self, k: float = BAND_SD) -> tuple[float, float]:
        return self.vwap - k * self.sd, self.vwap + k * self.sd


def session_vwap(bars: Sequence[Bar]) -> list[VwapPoint]:
    """Running VWAP and volume-weighted standard deviation, value after each bar closes."""
    out, pv, v, p2v = [], 0.0, 0.0, 0.0
    for bar in bars:
        typical = (bar.high + bar.low + bar.close) / 3
        weight = bar.volume or 0.0
        pv += typical * weight
        p2v += typical * typical * weight
        v += weight
        if v <= 0:
            out.append(VwapPoint(typical, 0.0))
            continue
        mean = pv / v
        out.append(VwapPoint(mean, math.sqrt(max(p2v / v - mean * mean, 0.0))))
    return out


# --------------------------------------------------------------------------
# HVN replica
# --------------------------------------------------------------------------

@dataclass
class HvnBlock:
    start: datetime
    end: datetime
    poc: float
    clusters: list[tuple[float, float]]  # (low, high) price ranges


def _smooth(values: np.ndarray, passes: int) -> np.ndarray:
    out = values.astype(float)
    for _ in range(passes):
        padded = np.pad(out, 1, mode="edge")
        out = (padded[:-2] + padded[1:-1] + padded[2:]) / 3
    return out


def block_profile(bars: Sequence[Bar], tick: float) -> tuple[np.ndarray, np.ndarray]:
    lo = min(b.low for b in bars)
    hi = max(b.high for b in bars)
    n = int(round((hi - lo) / tick)) + 1
    volume = np.zeros(n)
    for bar in bars:
        a = int(round((bar.low - lo) / tick))
        b = int(round((bar.high - lo) / tick))
        volume[a:b + 1] += (bar.volume or 0.0) / (b - a + 1)
    return lo + tick * np.arange(n), volume


@dataclass(frozen=True)
class HvnSettings:
    threshold: float = HVN_THRESHOLD
    min_ticks: int = MIN_CLUSTER_TICKS
    min_volume: float = 0.0  # contracts inside the cluster; 0 = no filter


H9_SETTINGS = HvnSettings()
CHART_SETTINGS = {
    "ES": HvnSettings(threshold=0.85, min_ticks=8, min_volume=1500),
    "NQ": HvnSettings(threshold=0.85, min_ticks=16, min_volume=600),
}


def chart_settings(symbol: str) -> HvnSettings:
    return CHART_SETTINGS.get(symbol.upper(), H9_SETTINGS)


def hvn_clusters(prices: np.ndarray, volume: np.ndarray, tick: float,
                 settings: HvnSettings = H9_SETTINGS) -> list[tuple[float, float]]:
    smooth = _smooth(volume, SMOOTHING_PASSES)
    if not len(smooth) or smooth.max() <= 0:
        return []
    hot = smooth >= settings.threshold * smooth.max()
    clusters: list[list[int]] = []
    for i in np.flatnonzero(hot):
        if clusters and i - clusters[-1][1] <= GAP_TOLERANCE_TICKS + 1:
            clusters[-1][1] = i
        else:
            clusters.append([i, i])
    return [(float(prices[a]), float(prices[b])) for a, b in clusters
            if b - a + 1 >= settings.min_ticks and volume[a:b + 1].sum() >= settings.min_volume]


def hvn_blocks(bars: Sequence[Bar], tick: float, minutes: int = BLOCK_MINUTES,
               settings: HvnSettings = H9_SETTINGS) -> list[HvnBlock]:
    """One profile per clock-aligned block of ``minutes`` (complete blocks only)."""
    groups: dict[datetime, list[Bar]] = {}
    for bar in bars:
        start = bar.start.replace(minute=bar.start.minute - bar.start.minute % minutes, second=0, microsecond=0)
        groups.setdefault(start, []).append(bar)
    blocks = []
    for start, group in sorted(groups.items()):
        if len(group) < minutes * 0.8:
            continue
        prices, volume = block_profile(group, tick)
        blocks.append(HvnBlock(start, start + timedelta(minutes=minutes), float(prices[int(np.argmax(volume))]),
                               hvn_clusters(prices, volume, tick, settings)))
    return blocks


@dataclass
class ActiveLevel:
    kind: str  # "hvn" | "naked_poc"
    low: float
    high: float
    block_start: datetime
    block_end: datetime
    touched_at: Optional[datetime] = None  # first touch after the grace bars (within the horizon)


def levels_with_touches(blocks: Sequence[HvnBlock], bars: Sequence[Bar],
                        horizon: timedelta = timedelta(hours=24)) -> list[ActiveLevel]:
    """Every block's HVN clusters and POC with the time price first touched them afterwards."""
    times = np.array([b.start.timestamp() for b in bars])
    highs = np.array([b.high for b in bars])
    lows = np.array([b.low for b in bars])
    out = []
    for block in blocks:
        a = int(np.searchsorted(times, block.end.timestamp())) + TOUCH_GRACE_BARS
        z = int(np.searchsorted(times, (block.end + horizon).timestamp()))
        candidates = [("hvn", lo, hi) for lo, hi in block.clusters] + [("naked_poc", block.poc, block.poc)]
        for kind, lo, hi in candidates:
            touched = None
            if a < z:
                hits = np.flatnonzero((lows[a:z] <= hi) & (highs[a:z] >= lo))
                if len(hits):
                    touched = bars[a + int(hits[0])].start
            out.append(ActiveLevel(kind, lo, hi, block.start, block.end, touched))
    return out


def active_levels(levels: Sequence[ActiveLevel], at: datetime,
                  lookback: timedelta = timedelta(hours=24)) -> list[ActiveLevel]:
    """Levels of finished blocks (last ``lookback``) not touched before ``at``."""
    return [lv for lv in levels
            if at - lookback <= lv.block_end <= at and (lv.touched_at is None or lv.touched_at >= at)]


# --------------------------------------------------------------------------
# H9 setups
# --------------------------------------------------------------------------

def vwap_signals(bars15: Sequence[Bar], tick: float) -> list[Signal]:
    out: list[Signal] = []
    if len(bars15) < 6:
        return out
    vw = session_vwap(bars15)
    # V1: close beyond the 2-sd band, next close back inside -> to VWAP.
    sides = set()
    for i in range(1, len(bars15)):
        t = bars15[i].start.time()
        if not (time(10, 0) <= t < time(15, 0)):
            continue
        lo_prev, hi_prev = vw[i - 1].band()
        lo_now, hi_now = vw[i].band()
        if -1 not in sides and bars15[i - 1].close > hi_prev and bars15[i].close <= hi_now:
            out.append(Signal("V1_banda_2sd_a_vwap", -1, i, max(bars15[i - 1].high, bars15[i].high) + tick, vw[i].vwap))
            sides.add(-1)
        if 1 not in sides and bars15[i - 1].close < lo_prev and bars15[i].close >= lo_now:
            out.append(Signal("V1_banda_2sd_a_vwap", 1, i, min(bars15[i - 1].low, bars15[i].low) - tick, vw[i].vwap))
            sides.add(1)
    # V2: IB entirely on one side of VWAP -> first pullback to VWAP after 10:30.
    ib = [i for i, b in enumerate(bars15) if b.start.time() < time(10, 30)]
    if len(ib) == 4:
        above = all(bars15[i].close > vw[i].vwap for i in ib)
        below = all(bars15[i].close < vw[i].vwap for i in ib)
        if above or below:
            for i in range(ib[-1] + 1, len(bars15)):
                bar, level = bars15[i], vw[i].vwap
                if above and bar.low <= level < bar.close:
                    target = max(b.high for b in bars15[: i + 1])
                    out.append(Signal("V2_pullback_vwap", 1, i, bar.low - tick, target))
                    break
                if below and bar.high >= level > bar.close:
                    target = min(b.low for b in bars15[: i + 1])
                    out.append(Signal("V2_pullback_vwap", -1, i, bar.high + tick, target))
                    break
    return out


def hvn_signals(day_bars: Sequence[Bar], levels: Sequence[ActiveLevel], tick: float) -> list[Signal]:
    """N1 on 1-min bars of one regular session."""
    out: list[Signal] = []
    used: set[tuple[float, float]] = set()
    for i in range(1, len(day_bars) - 1):
        bar, prev = day_bars[i], day_bars[i - 1]
        if not (time(9, 45) <= bar.start.time() < time(15, 30)):
            continue
        for lv in (lv for lv in active_levels(levels, bar.start) if lv.kind == "hvn"):
            key = (lv.low, lv.high)
            if key in used:
                continue
            if prev.low > lv.high and bar.low <= lv.high and bar.close > lv.high:  # from above, held above
                risk_stop = lv.low - tick
                out.append(Signal("N1_rechazo_hvn", 1, i, risk_stop, bar.close + 1.5 * (bar.close - risk_stop)))
                used.add(key)
            elif prev.high < lv.low and bar.high >= lv.low and bar.close < lv.low:  # from below, held below
                risk_stop = lv.high + tick
                out.append(Signal("N1_rechazo_hvn", -1, i, risk_stop, bar.close - 1.5 * (risk_stop - bar.close)))
                used.add(key)
    return out


def _load(symbol: str, interval: int, db_path: Optional[Path]) -> list[tuple]:
    with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
        return connection.execute(
            "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, interval],
        ).fetchall()


def all_minute_bars(rows: Sequence[tuple]) -> list[Bar]:
    from datetime import timezone

    out = []
    for ts, o, h, low, c, v in rows:
        moment = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(NEW_YORK)
        out.append(Bar(moment, float(o), float(h), float(low), float(c), float(v or 0)))
    return out


@dataclass
class H9Cell:
    setup: str
    label: str
    symbol: str
    development: CellStats
    q_value: Optional[float] = None
    passed: bool = False
    holdout: Optional[CellStats] = None
    holdout_passed: Optional[bool] = None
    period: str = ""


@dataclass
class H9Report:
    cells: list[H9Cell]
    notes: list[str] = field(default_factory=list)


def evaluate_h9(data15: dict[str, list[tuple]], data1: dict[str, list[tuple]]) -> H9Report:
    cells: list[H9Cell] = []
    holdouts: list[list[Trade]] = []
    for symbol in ("ES", "NQ"):
        tick = TICK[symbol]
        sessions15 = group_rth(data15.get(symbol, []))
        trades15: list[Trade] = []
        for day, bars in sessions15.items():
            for signal in vwap_signals(bars, tick):
                trade = simulate(bars, signal, symbol, day)
                if trade:
                    trades15.append(trade)
        for setup in ("V1_banda_2sd_a_vwap", "V2_pullback_vwap"):
            mine = [t for t in trades15 if t.setup == setup]
            dev = [t for t in mine if t.day < DEVELOPMENT_END]
            cells.append(H9Cell(setup, SETUP_LABELS[setup], symbol, cell_stats(dev), period="15 min, desarrollo"))
            holdouts.append([t for t in mine if DEVELOPMENT_END <= t.day < HOLDOUT_END])
        minutes = all_minute_bars(data1.get(symbol, []))
        levels = levels_with_touches(hvn_blocks(minutes, tick), minutes)
        sessions1 = group_rth(data1.get(symbol, []))
        trades1: list[Trade] = []
        for day, bars in sessions1.items():
            for signal in hvn_signals(bars, levels, tick):
                trade = simulate(bars, signal, symbol, day)
                if trade:
                    trades1.append(trade)
        cells.append(H9Cell("N1_rechazo_hvn", SETUP_LABELS["N1_rechazo_hvn"], symbol, cell_stats(trades1),
                            period=f"1 min, {len(sessions1)} sesiones (sin reserva)"))
        holdouts.append([])
    p_values = [c.development.p_value if c.development.p_value is not None else 1.0 for c in cells]
    for cell, q, hold in zip(cells, benjamini_hochberg(p_values) if cells else [], holdouts):
        cell.q_value = q
        d = cell.development
        cell.passed = bool(d.trades >= MIN_TRADES and d.mean_points is not None and d.mean_points > 0 and q < 0.05)
        if cell.passed and hold:
            cell.holdout = cell_stats(hold)
            cell.holdout_passed = bool(cell.holdout.p_value is not None and cell.holdout.p_value < 0.10)
    return H9Report(cells)


def run_h9(db_path: Optional[Path] = None) -> H9Report:
    try:
        data15 = {s: _load(s, 900, db_path) for s in ("ES", "NQ")}
        data1 = {s: _load(s, 60, db_path) for s in ("ES", "NQ")}
    except duckdb.Error:
        return H9Report([], ["Sin velas: importa la serie de ATAS."])
    return evaluate_h9(data15, data1)
