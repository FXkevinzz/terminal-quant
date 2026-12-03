"""Event studies with context conditioning, for preregistered hypotheses.

An *event* is a timestamped, directional setup detected with data available
at that moment (bar close). Each event becomes one trade: entry at the next
bar's open, exit at the close ``horizon`` bars later, net of round-trip costs,
reported in basis points. Events carry context known *before* the entry:

* volatility regime: tercile of the HAR-RV forecast for that session (an
  out-of-sample forecast) against the previous 250 forecasts;
* session segment: regular trading hours (09:30-16:00 New York) or not;
* prior trend: whether the last two bars moved with or against the setup.

``evaluate_family`` computes, for every cell (symbol x side x horizon x
condition), the sample size, mean, bootstrap interval, t-test and the
Benjamini-Hochberg q-value over the WHOLE family, separately for the
development period and the locked holdout (preregistered in
docs/research/hypotheses.yaml).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
from scipy import stats

from app.quant.risk_metrics import probabilistic_sharpe
from app.quant.stats import benjamini_hochberg, bootstrap_ci, one_sample_t_test
from app.quant.strategy_backtest import CostModel
from app.quant.volatility_forecast import MIN_TRAIN_SESSIONS, build_sessions, evaluate, session_day
from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")
BAR_SECONDS = 900
DEVELOPMENT_END = date(2026, 6, 1)
BREAK_MARGIN = 0.0002  # 0.02 % beyond the level


@dataclass
class Bars:
    symbol: str
    times: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    days: list[date] = field(default_factory=list)


@dataclass(frozen=True)
class Event:
    symbol: str
    index: int  # bar that triggered (its close is known)
    direction: int  # +1 long, -1 short
    side: str  # "high" / "low"
    day: date
    context: dict


@dataclass
class TradeOutcome:
    event: Event
    horizon: int
    net_bps: float


def load_bars(symbol: str, duckdb_path: Optional[Path] = None) -> Bars:
    path = duckdb_path or db.DUCKDB_PATH
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT epoch(bar_timestamp), open, high, low, close FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, BAR_SECONDS],
        ).fetchall()
    array = np.array(rows, dtype=float) if rows else np.zeros((0, 5))
    bars = Bars(symbol, array[:, 0], array[:, 1], array[:, 2], array[:, 3], array[:, 4])
    bars.days = [session_day(datetime.fromtimestamp(t, timezone.utc)) for t in bars.times]
    return bars


def volatility_regimes(bars: Bars) -> dict[date, str]:
    """Tercile of each session's out-of-sample HAR forecast vs the previous 250."""
    sessions = build_sessions(bars.times, bars.close, bars.high, bars.low)
    if len(sessions) <= MIN_TRAIN_SESSIONS + 30:
        return {}
    forecasts, _, days = evaluate(sessions)
    har = forecasts["HAR-RV"]
    out: dict[date, str] = {}
    for i, day in enumerate(days):
        history = har[max(0, i - 250):i]
        if len(history) < 60:
            continue
        percentile = stats.percentileofscore(history, har[i])
        out[day] = "baja" if percentile < 100 / 3 else "alta" if percentile > 200 / 3 else "media"
    return out


def _segment(timestamp: float) -> str:
    local = datetime.fromtimestamp(timestamp, timezone.utc).astimezone(NEW_YORK)
    minutes = local.hour * 60 + local.minute
    return "RTH" if 9 * 60 + 30 <= minutes < 16 * 60 else "fuera de RTH"


def prior_extreme_breaks(bars: Bars, regimes: Optional[dict[date, str]] = None) -> list[Event]:
    """H1: first 15m close beyond the previous session's low/high (continuation)."""
    regimes = regimes or {}
    sessions: dict[date, list[int]] = {}
    for index, day in enumerate(bars.days):
        sessions.setdefault(day, []).append(index)
    ordered = sorted(sessions)
    events: list[Event] = []
    for previous, current in zip(ordered, ordered[1:]):
        prev_idx, idx = sessions[previous], sessions[current]
        if len(prev_idx) < 40 or len(idx) < 4:
            continue
        prior_low = float(bars.low[prev_idx].min())
        prior_high = float(bars.high[prev_idx].max())
        session_open = float(bars.open[idx[0]])
        for side, level, direction in (("low", prior_low, -1), ("high", prior_high, 1)):
            if (direction == -1 and session_open <= level) or (direction == 1 and session_open >= level):
                continue  # the session did not open on the other side of the level
            for i in idx:
                close = bars.close[i]
                broke = close < level * (1 - BREAK_MARGIN) if direction == -1 else close > level * (1 + BREAK_MARGIN)
                if broke:
                    trend = bars.close[i - 1] - bars.close[i - 3] if i >= 3 else 0.0
                    context = {
                        "volatility_regime": regimes.get(current, "sin previsión"),
                        "session_segment": _segment(bars.times[i]),
                        "prior_trend": "a favor" if trend * direction > 0 else "en contra",
                    }
                    events.append(Event(bars.symbol, i, direction, side, current, context))
                    break
    return events


def trade_outcome(bars: Bars, event: Event, horizon: int, costs: CostModel = CostModel()) -> Optional[float]:
    """Net bps of entering at the next open and exiting at the close ``horizon`` bars later."""
    entry_index = event.index + 1
    exit_index = event.index + horizon
    if exit_index >= len(bars.close):
        return None
    if bars.times[exit_index] - bars.times[entry_index] > horizon * BAR_SECONDS * 2:
        return None  # a data gap or session break inside the holding period
    entry = bars.open[entry_index]
    exit_price = bars.close[exit_index]
    gross = event.direction * (exit_price - entry) / entry * 1e4
    cost = costs.round_trip_points(event.symbol) / entry * 1e4
    return float(gross - cost)


@dataclass
class CellResult:
    hypothesis: str
    symbol: str
    side: str
    horizon_bars: int
    condition: str
    period: str
    events: int
    mean_bps: Optional[float]
    ci_95: Optional[tuple[float, float]]
    hit_rate: Optional[float]
    p_value: Optional[float]
    q_value: Optional[float] = None
    probabilistic_sharpe: Optional[float] = None
    passes: bool = False


def _stats(values: Sequence[float]) -> tuple[Optional[float], Optional[tuple[float, float]], Optional[float], Optional[float], Optional[float]]:
    if len(values) < 2:
        return None, None, None, None, None
    arr = np.asarray(values)
    _, p = one_sample_t_test(arr)
    return float(arr.mean()), bootstrap_ci(arr), float(np.mean(arr > 0)), p, probabilistic_sharpe(arr)


def evaluate_family(
    hypothesis: str,
    outcomes: Iterable[TradeOutcome],
    condition_keys: Sequence[Optional[str]],
    *,
    min_events: int = 60,
) -> list[CellResult]:
    """All cells of a family, with BH q-values computed over the development cells."""
    groups: dict[tuple, list[float]] = {}
    for outcome in outcomes:
        event = outcome.event
        period = "desarrollo" if event.day < DEVELOPMENT_END else "reserva"
        for key in condition_keys:
            condition = "todas" if key is None else f"{key}={event.context.get(key)}"
            groups.setdefault((event.symbol, event.side, outcome.horizon, condition, period), []).append(outcome.net_bps)

    cells = []
    for (symbol, side, horizon, condition, period), values in sorted(groups.items()):
        mean, ci, hit, p, psr = _stats(values)
        cells.append(CellResult(hypothesis, symbol, side, horizon, condition, period, len(values), mean, ci, hit, p,
                                probabilistic_sharpe=psr))
    development = [cell for cell in cells if cell.period == "desarrollo" and cell.p_value is not None]
    for cell, q in zip(development, benjamini_hochberg([cell.p_value for cell in development])):
        cell.q_value = q
        cell.passes = q <= 0.05 and (cell.mean_bps or 0) > 0 and cell.events >= min_events
    return cells


@dataclass
class HypothesisReport:
    hypothesis: str
    cells_tested: int
    development_passes: list[CellResult]
    holdout_checks: list[CellResult]
    cells: list[CellResult]
    events_by_symbol: dict[str, int]
    notes: list[str] = field(default_factory=list)


def holdout_check(cells: Sequence[CellResult]) -> list[CellResult]:
    """Holdout cells of the development winners (evaluated once, one-sided)."""
    winners = {(c.symbol, c.side, c.horizon_bars, c.condition) for c in cells if c.period == "desarrollo" and c.passes}
    checks = []
    for cell in cells:
        if cell.period == "reserva" and (cell.symbol, cell.side, cell.horizon_bars, cell.condition) in winners:
            one_sided = cell.p_value / 2 if cell.p_value is not None and (cell.mean_bps or 0) > 0 else 1.0
            cell.passes = bool(one_sided < 0.05 and (cell.probabilistic_sharpe or 0) > 0.95)
            checks.append(cell)
    return checks


def run_h1_h2(symbols: Sequence[str] = ("NQ", "ES"), duckdb_path: Optional[Path] = None) -> dict[str, HypothesisReport]:
    outcomes_h1: list[TradeOutcome] = []
    outcomes_h2: list[TradeOutcome] = []
    events_count = {}
    for symbol in symbols:
        bars = load_bars(symbol, duckdb_path)
        if len(bars.close) == 0:
            continue
        events = prior_extreme_breaks(bars, volatility_regimes(bars))
        events_count[symbol] = len(events)
        for event in events:
            for horizon in (4, 8):
                value = trade_outcome(bars, event, horizon)
                if value is None:
                    continue
                outcome = TradeOutcome(event, horizon, value)
                outcomes_h1.append(outcome)
                if horizon == 4:
                    outcomes_h2.append(outcome)

    reports = {}
    h1_cells = evaluate_family("H1", outcomes_h1, [None])
    reports["H1"] = HypothesisReport(
        "H1", sum(1 for c in h1_cells if c.period == "desarrollo"),
        [c for c in h1_cells if c.passes], holdout_check(h1_cells), h1_cells, events_count,
        ["H1 está contaminada: su reserva ya se vio en el estudio de niveles; la validación limpia es el forward test."],
    )
    h2_cells = evaluate_family("H2", outcomes_h2, ["volatility_regime", "session_segment", "prior_trend"])
    h2_cells = [c for c in h2_cells if "sin previsión" not in c.condition]
    # Recompute BH on the H2 family without the unforecast cells.
    development = [c for c in h2_cells if c.period == "desarrollo" and c.p_value is not None]
    for cell, q in zip(development, benjamini_hochberg([c.p_value for c in development])):
        cell.q_value = q
        cell.passes = q <= 0.05 and (cell.mean_bps or 0) > 0 and cell.events >= 60
    reports["H2"] = HypothesisReport(
        "H2", len(development), [c for c in h2_cells if c.passes and c.period == "desarrollo"],
        holdout_check(h2_cells), h2_cells, events_count,
        ["Reserva limpia (jun-nov 2026): se evalúa una sola vez y solo para las celdas que superan desarrollo."],
    )
    return reports
