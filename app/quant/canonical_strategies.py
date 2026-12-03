"""H7: the textbook quant strategies on ES/NQ with textbook parameters.

Preregistered in docs/research/hypotheses.yaml (2026-11-30). Each strategy is
a *position series* (+1 long, -1 short, 0 flat) decided with information up
to the close of bar t and applied to the return from t to t+1:

    gross[t+1] = pos[t] * (C[t+1] / C[t] - 1)
    cost[t]    = |pos[t] - pos[t-1]| * (1 tick + commission) / C[t]

so a reversal (+1 -> -1) pays two contracts. P&L is summed per session (New
York date of the close) and inference is done on the daily series with a
Newey-West t-statistic, Benjamini-Hochberg over the 9 cells and the Deflated
Sharpe Ratio (Bailey & Lopez de Prado), which discounts the best Sharpe for
the number of strategies tried. The holdout period stays locked unless a cell
passes development.

S6 (Avellaneda-Stoikov market making) is a theoretical simulator: OHLC bars
cannot tell queue position, so it is reported apart and never enters the
inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import numpy as np
from scipy import stats

from app.quant.risk_metrics import probabilistic_sharpe
from app.quant.stats import benjamini_hochberg
from app.quant.volatility_forecast import session_day
from app.storage.db import DUCKDB_PATH

DEVELOPMENT_END = date(2026, 6, 1)
HOLDOUT_END = date(2026, 11, 28)
TICK = {"ES": 0.25, "NQ": 0.25}
POINT_VALUE = {"ES": 50.0, "NQ": 20.0}
SLIPPAGE_TICKS = 1.0
COMMISSION_USD = 2.25
NW_LAG = 5
TRADING_DAYS = 252
Q_MAX = 0.05
DSR_MIN = 0.95
HOLDOUT_P_MAX = 0.10

STRATEGY_LABELS = {
    "S1_momentum": "Momentum (20-1 sesiones)",
    "S2_mean_reversion": "Reversión a la media (z 20, ±2)",
    "S3_trend": "Tendencia (MA15 vs MA50)",
    "S4_breakout": "Breakout (Donchian 20)",
    "S5_pairs": "Pairs ES/NQ (z 400, ±2)",
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

@dataclass
class Series:
    symbol: str
    times: np.ndarray  # epoch seconds (bar open, UTC)
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray

    def days(self) -> np.ndarray:
        """Session day of each bar close (15 min after the open)."""
        # The session day only changes on the hour (18:00 New York): compute once per hour.
        closes = self.times + 900
        hours, inverse = np.unique(np.floor(closes / 3600), return_inverse=True)
        per_hour = np.array(
            [session_day(datetime.fromtimestamp(h * 3600, timezone.utc)) for h in hours], dtype=object
        )
        return per_hour[inverse] if len(closes) else np.array([], dtype=object)


def load_series(symbol: str, db_path: Optional[Path] = None, interval: int = 900) -> Series:
    with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
        rows = connection.execute(
            "SELECT epoch(bar_timestamp), close, high, low FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, interval],
        ).fetchall()
    array = np.array(rows, dtype=float) if rows else np.zeros((0, 4))
    return Series(symbol, array[:, 0], array[:, 1], array[:, 2], array[:, 3])


def cost_points(symbol: str) -> float:
    """Per-contract, per-side cost in index points."""
    return SLIPPAGE_TICKS * TICK[symbol] + COMMISSION_USD / POINT_VALUE[symbol]


# --------------------------------------------------------------------------
# Rolling helpers (all causal: value at t uses data up to and including t)
# --------------------------------------------------------------------------

def rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    mean = rolling_mean(x, n)
    mean_sq = rolling_mean(x * x, n)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0) * n / (n - 1))


def rolling_max_prior(x: np.ndarray, n: int) -> np.ndarray:
    """Max of the n values *before* t (excludes t)."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        windows = np.lib.stride_tricks.sliding_window_view(x[:-1], n)
        out[n:] = windows.max(axis=1)
    return out


def rolling_min_prior(x: np.ndarray, n: int) -> np.ndarray:
    return -rolling_max_prior(-x, n)


# --------------------------------------------------------------------------
# Position rules (S2-S4 on 15 min bars, S1 on sessions)
# --------------------------------------------------------------------------

def trend_positions(close: np.ndarray, fast: int = 15, slow: int = 50) -> np.ndarray:
    diff = rolling_mean(close, fast) - rolling_mean(close, slow)
    return np.nan_to_num(np.sign(diff))


def mean_reversion_positions(close: np.ndarray, n: int = 20, entry: float = 2.0) -> np.ndarray:
    z = (close - rolling_mean(close, n)) / rolling_std(close, n)
    return _band_positions(z, entry)


def _band_positions(z: np.ndarray, entry: float) -> np.ndarray:
    """Fade |z| >= entry, exit when z crosses zero."""
    pos = np.zeros(len(z))
    current = 0.0
    for t, value in enumerate(z):
        if not np.isfinite(value):
            current = 0.0
        elif current == 0.0:
            if value >= entry:
                current = -1.0
            elif value <= -entry:
                current = 1.0
        elif (current < 0 and value <= 0) or (current > 0 and value >= 0):
            current = 0.0
        pos[t] = current
    return pos


def breakout_positions(close: np.ndarray, high: np.ndarray, low: np.ndarray, n: int = 20) -> np.ndarray:
    upper = rolling_max_prior(high, n)
    lower = rolling_min_prior(low, n)
    pos = np.zeros(len(close))
    current = 0.0
    for t in range(len(close)):
        if np.isfinite(upper[t]):
            if close[t] > upper[t]:
                current = 1.0
            elif close[t] < lower[t]:
                current = -1.0
        pos[t] = current
    return pos


def momentum_positions(session_close: np.ndarray, lookback: int = 20, skip: int = 1) -> np.ndarray:
    """Position held over session D+1 decided at the close of D: sign(C[D-skip]/C[D-lookback-skip] - 1)."""
    pos = np.zeros(len(session_close))
    for d in range(lookback + skip, len(session_close)):
        pos[d] = np.sign(session_close[d - skip] / session_close[d - skip - lookback] - 1)
    return pos


# --------------------------------------------------------------------------
# P&L accounting
# --------------------------------------------------------------------------

@dataclass
class PnL:
    days: np.ndarray  # session day per element
    gross_bps: np.ndarray
    cost_bps: np.ndarray
    changes: int  # contracts traded

    @property
    def net_bps(self) -> np.ndarray:
        return self.gross_bps - self.cost_bps


def position_pnl(pos: np.ndarray, close: np.ndarray, days: np.ndarray, side_cost_points: float) -> PnL:
    """Bar P&L of a position series, attributed to the session of the bar it is earned in."""
    returns = np.zeros(len(close))
    returns[1:] = close[1:] / close[:-1] - 1
    gross = np.zeros(len(close))
    gross[1:] = pos[:-1] * returns[1:] * 1e4
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cost = turnover * side_cost_points / close * 1e4
    return PnL(days, gross, cost, int(turnover.sum()))


def daily(pnl: PnL) -> tuple[list[date], np.ndarray, np.ndarray]:
    """Sum the bar P&L per session: (days, gross, net)."""
    totals: dict[date, list[float]] = {}
    for day, g, c in zip(pnl.days, pnl.gross_bps, pnl.cost_bps):
        entry = totals.setdefault(day, [0.0, 0.0])
        entry[0] += g
        entry[1] += c
    ordered = sorted(totals)
    gross = np.array([totals[d][0] for d in ordered])
    net = np.array([totals[d][0] - totals[d][1] for d in ordered])
    return ordered, gross, net


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def newey_west_mean(values: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    """t-statistic of the mean with a Bartlett HAC variance; one-sided p for mean > 0."""
    n = len(values)
    if n < 3:
        return 0.0, 1.0
    u = values - values.mean()
    s = float(u @ u)
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(u[k:] @ u[:-k])
    se = math.sqrt(max(s, 0.0) / n) / math.sqrt(n)
    if se == 0:
        return 0.0, 1.0
    t = float(values.mean() / se)
    return t, float(stats.norm.sf(t))


def deflated_sharpe(values: np.ndarray, trial_sharpes: Sequence[float]) -> Optional[float]:
    """DSR: PSR against the Sharpe the best of N unskilled trials would show by luck."""
    trials = [s for s in trial_sharpes if s is not None and np.isfinite(s)]
    n = len(trials)
    if n < 2:
        return probabilistic_sharpe(values)
    variance = float(np.var(trials, ddof=1))
    gamma = 0.5772156649
    expected_max = math.sqrt(variance) * (
        (1 - gamma) * stats.norm.ppf(1 - 1 / n) + gamma * stats.norm.ppf(1 - 1 / (n * math.e))
    )
    return probabilistic_sharpe(values, benchmark=expected_max)


def _max_drawdown(values: np.ndarray) -> float:
    if not len(values):
        return 0.0
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    return float((peaks - equity).max())


@dataclass
class PeriodStats:
    sessions: int
    mean_net_bps: Optional[float]
    mean_gross_bps: Optional[float]
    sharpe_annual: Optional[float]
    t_nw: Optional[float]
    p_value: Optional[float]
    psr: Optional[float]
    max_drawdown_bps: float
    hit_rate: Optional[float]


def period_stats(gross: np.ndarray, net: np.ndarray) -> PeriodStats:
    if len(net) < 2:
        return PeriodStats(len(net), None, None, None, None, None, None, 0.0, None)
    sd = net.std(ddof=1)
    t, p = newey_west_mean(net)
    return PeriodStats(
        sessions=len(net),
        mean_net_bps=float(net.mean()),
        mean_gross_bps=float(gross.mean()),
        sharpe_annual=float(net.mean() / sd * math.sqrt(TRADING_DAYS)) if sd else None,
        t_nw=t,
        p_value=p,
        psr=probabilistic_sharpe(net),
        max_drawdown_bps=_max_drawdown(net),
        hit_rate=float((net > 0).mean()),
    )


@dataclass
class Cell:
    strategy: str
    label: str
    symbol: str
    contracts_traded: int
    development: PeriodStats
    q_value: Optional[float] = None
    dsr: Optional[float] = None
    passed_development: bool = False
    holdout: Optional[PeriodStats] = None  # None = locked
    holdout_passed: Optional[bool] = None
    equity_development: list[float] = field(default_factory=list)
    equity_days: list[str] = field(default_factory=list)


@dataclass
class H7Report:
    cells: list[Cell]
    first_day: Optional[str]
    last_day: Optional[str]
    development_end: str = DEVELOPMENT_END.isoformat()
    cost_per_side: dict[str, float] = field(default_factory=dict)
    # Descriptive only (not a tested cell): always long one contract, development period.
    buy_and_hold: dict[str, PeriodStats] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _split(days: list[date], gross: np.ndarray, net: np.ndarray):
    d = np.array(days, dtype=object)
    dev = np.array([day < DEVELOPMENT_END for day in d])
    hold = np.array([DEVELOPMENT_END <= day < HOLDOUT_END for day in d])
    return (d[dev], gross[dev], net[dev]), (gross[hold], net[hold])


# --------------------------------------------------------------------------
# Strategy runners
# --------------------------------------------------------------------------

def single_asset_pnls(series: Series) -> dict[str, PnL]:
    days = series.days()
    cost = cost_points(series.symbol)
    out = {
        "S2_mean_reversion": position_pnl(mean_reversion_positions(series.close), series.close, days, cost),
        "S3_trend": position_pnl(trend_positions(series.close), series.close, days, cost),
        "S4_breakout": position_pnl(
            breakout_positions(series.close, series.high, series.low), series.close, days, cost
        ),
    }
    # S1 on sessions: last 15-min close of each session.
    session_days, last_index = [], []
    for i, day in enumerate(days):
        if session_days and session_days[-1] == day:
            last_index[-1] = i
        else:
            session_days.append(day)
            last_index.append(i)
    session_close = series.close[last_index]
    pos = momentum_positions(session_close)
    pnl = position_pnl(pos, session_close, np.array(session_days, dtype=object), cost)
    out["S1_momentum"] = pnl
    return out


def pairs_pnl(es: Series, nq: Series, window: int = 400, entry: float = 2.0) -> PnL:
    common, ie, iq = np.intersect1d(es.times, nq.times, return_indices=True)
    a, b = np.log(es.close[ie]), np.log(nq.close[iq])
    ma, mb = rolling_mean(a, window), rolling_mean(b, window)
    cov = rolling_mean(a * b, window) - ma * mb
    var_b = rolling_mean(b * b, window) - mb * mb
    var_a = rolling_mean(a * a, window) - ma * ma
    beta = cov / np.where(var_b > 0, var_b, np.nan)
    mean_s = ma - beta * mb
    sd_s = np.sqrt(np.maximum(var_a + beta * beta * var_b - 2 * beta * cov, 0.0))
    z = (a - beta * b - mean_s) / np.where(sd_s > 0, sd_s, np.nan)
    pos = _band_positions(z, entry)  # +1 = long ES / short beta NQ
    beta_held = np.nan_to_num(beta)
    ra, rb = np.zeros(len(a)), np.zeros(len(b))
    ra[1:] = es.close[ie][1:] / es.close[ie][:-1] - 1
    rb[1:] = nq.close[iq][1:] / nq.close[iq][:-1] - 1
    gross = np.zeros(len(a))
    gross[1:] = pos[:-1] * (ra[1:] - beta_held[:-1] * rb[1:]) * 1e4
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cost = turnover * (
        cost_points("ES") / es.close[ie] + np.abs(beta_held) * cost_points("NQ") / nq.close[iq]
    ) * 1e4
    days = Series("ES", common, es.close[ie], es.high[ie], es.low[ie]).days()
    return PnL(days, gross, cost, int(turnover.sum() * 2))


# --------------------------------------------------------------------------
# H7
# --------------------------------------------------------------------------

def evaluate_h7(es: Series, nq: Series) -> H7Report:
    pnls: list[tuple[str, str, PnL]] = []
    for series in (es, nq):
        if len(series.close) < 500:
            continue
        for name, pnl in single_asset_pnls(series).items():
            pnls.append((name, series.symbol, pnl))
    if len(es.close) >= 500 and len(nq.close) >= 500:
        pnls.append(("S5_pairs", "ES/NQ", pairs_pnl(es, nq)))
    pnls.sort(key=lambda item: (item[0], item[1]))

    cells: list[Cell] = []
    dev_series: list[np.ndarray] = []
    hold_series: list[tuple[np.ndarray, np.ndarray]] = []
    first = last = None
    for name, symbol, pnl in pnls:
        days, gross, net = daily(pnl)
        if days:
            first = min(first or days[0], days[0])
            last = max(last or days[-1], days[-1])
        (dev_days, dev_gross, dev_net), holdout = _split(days, gross, net)
        cell = Cell(name, STRATEGY_LABELS[name], symbol, pnl.changes, period_stats(dev_gross, dev_net))
        cell.equity_development = [round(v, 2) for v in np.cumsum(dev_net)]
        cell.equity_days = [d.isoformat() for d in dev_days]
        cells.append(cell)
        dev_series.append(dev_net)
        hold_series.append(holdout)

    p_values = [cell.development.p_value if cell.development.p_value is not None else 1.0 for cell in cells]
    q_values = benjamini_hochberg(p_values) if cells else []
    sharpes = [
        float(net.mean() / net.std(ddof=1)) if len(net) > 2 and net.std(ddof=1) > 0 else None
        for net in dev_series
    ]
    for cell, q, net, (hold_gross, hold_net) in zip(cells, q_values, dev_series, hold_series):
        cell.q_value = q
        cell.dsr = deflated_sharpe(net, sharpes) if len(net) > 10 else None
        mean = cell.development.mean_net_bps
        cell.passed_development = bool(
            mean is not None and mean > 0 and q < Q_MAX and cell.dsr is not None and cell.dsr > DSR_MIN
        )
        if cell.passed_development:  # only now is the holdout unlocked
            cell.holdout = period_stats(hold_gross, hold_net)
            cell.holdout_passed = bool(
                cell.holdout.p_value is not None and cell.holdout.p_value < HOLDOUT_P_MAX
            )
    report = H7Report(
        cells=cells,
        first_day=first.isoformat() if first else None,
        last_day=last.isoformat() if last else None,
        cost_per_side={symbol: cost_points(symbol) for symbol in ("ES", "NQ")},
    )
    for series in (es, nq):
        if len(series.close) >= 500:
            pnl = position_pnl(np.ones(len(series.close)), series.close, series.days(), cost_points(series.symbol))
            days, gross, net = daily(pnl)
            (_, dev_gross, dev_net), _ = _split(days, gross, net)
            report.buy_and_hold[series.symbol] = period_stats(dev_gross, dev_net)
    if not cells:
        report.notes.append("Sin velas de 15 min de ES/NQ: importa la serie continua (scripts.import_atas_history).")
    return report


def run_h7(db_path: Optional[Path] = None) -> H7Report:
    try:
        es, nq = load_series("ES", db_path), load_series("NQ", db_path)
    except duckdb.Error:
        es = nq = Series("ES", np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    return evaluate_h7(es, nq)
