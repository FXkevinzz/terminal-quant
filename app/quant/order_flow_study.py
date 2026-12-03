"""Does order flow predict the next returns? (preregistered H3 and H4)

Features are computed at each bar close from the ATAS bars (delta, volume,
intrabar max/min delta) and z-scored against the previous 500 bars only:

* imbalance_1: delta / volume of the bar;
* imbalance_w: summed delta / summed volume over the last ``window`` bars;
* divergence: imbalance_w when its sign contradicts the price move of the
  same window (aggression without progress, i.e. absorption), else 0;
* exhaustion: (2*delta - max_delta - min_delta) / volume, > 0 when the bar
  closed near its maximum cumulative delta;
* signed_volume_surge: sign of the bar's return * log(volume / median volume).

Target: log return from the next bar's open to the close ``h`` bars later
(entry after the signal is known). Two tests per cell:

* statistical: slope of target ~ feature with Newey-West standard errors
  (lag = h, because consecutive targets overlap), Benjamini-Hochberg over
  the family;
* economic: trade in the feature's direction when |z| > 1.5, without
  overlapping positions, net of costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from app.quant.stats import benjamini_hochberg, one_sample_t_test
from app.quant.strategy_backtest import CostModel
from app.quant.volatility_forecast import session_day
from app.storage import db

FEATURES = ("imbalance_1", "imbalance_w", "divergence", "exhaustion", "signed_volume_surge")
Z_WINDOW = 500
ENTRY_Z = 1.5


@dataclass(frozen=True)
class StudySpec:
    hypothesis: str
    bar_seconds: int
    window: int
    volume_median_bars: int
    horizons: tuple[int, ...]
    development_end: date


H3 = StudySpec("H3", 900, 4, 96, (1, 2, 4), date(2026, 6, 1))
H4 = StudySpec("H4", 60, 5, 60, (5, 15, 30), date(2026, 11, 1))


def load_frame(symbol: str, bar_seconds: int, duckdb_path: Optional[Path] = None) -> pd.DataFrame:
    path = duckdb_path or db.DUCKDB_PATH
    with duckdb.connect(str(path), read_only=True) as connection:
        frame = connection.execute(
            "SELECT epoch(bar_timestamp) AS t, open, high, low, close, volume, delta, max_delta, min_delta "
            "FROM atas_bars WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, bar_seconds],
        ).df()
    return frame


def build_features(frame: pd.DataFrame, spec: StudySpec) -> pd.DataFrame:
    df = frame.copy()
    volume = df["volume"].where(df["volume"] > 0)
    df["imbalance_1"] = df["delta"] / volume
    sum_delta = df["delta"].rolling(spec.window).sum()
    sum_volume = df["volume"].rolling(spec.window).sum().where(lambda s: s > 0)
    df["imbalance_w"] = sum_delta / sum_volume
    ret_w = np.log(df["close"] / df["close"].shift(spec.window))
    disagree = np.sign(df["imbalance_w"]) != np.sign(ret_w)
    df["divergence"] = np.where(disagree & (ret_w != 0), df["imbalance_w"], 0.0)
    df["exhaustion"] = (2 * df["delta"] - df["max_delta"] - df["min_delta"]) / volume
    median_volume = df["volume"].shift(1).rolling(spec.volume_median_bars).median().where(lambda s: s > 0)
    df["signed_volume_surge"] = np.sign(df["close"] - df["open"]) * np.log(volume / median_volume)
    for feature in FEATURES:
        history = df[feature].shift(1).rolling(Z_WINDOW, min_periods=Z_WINDOW // 2)
        df[f"z_{feature}"] = (df[feature] - history.mean()) / history.std()
    return df


def newey_west_slope(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[float, float, float]:
    """OLS slope of y on x with Newey-West (Bartlett) standard error. Returns (slope, t, p)."""
    x = x - x.mean()
    y_c = y - y.mean()
    sxx = float(x @ x)
    if sxx == 0:
        return 0.0, 0.0, 1.0
    slope = float(x @ y_c) / sxx
    residuals = y_c - slope * x
    u = x * residuals
    n = len(u)
    s = float(u @ u)
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1 - k / (lag + 1)
        s += 2 * weight * float(u[k:] @ u[:-k])
    se = math.sqrt(max(s, 0.0)) / sxx
    if se == 0:
        return slope, 0.0, 1.0
    t = slope / se
    return slope, t, float(2 * stats.norm.sf(abs(t)))


@dataclass
class OrderFlowCell:
    hypothesis: str
    symbol: str
    feature: str
    horizon_bars: int
    horizon_minutes: int
    period: str
    observations: int
    ic: Optional[float]  # Spearman rank correlation feature vs target
    slope_t: Optional[float]
    slope_p: Optional[float]
    q_value: Optional[float] = None
    trades: int = 0
    trade_mean_bps: Optional[float] = None
    trade_p: Optional[float] = None
    contrarian_mean_bps: Optional[float] = None  # exploratory: opposite direction
    passes: bool = False


def _economic(df: pd.DataFrame, feature: str, horizon: int, mask: np.ndarray, symbol: str,
              costs: CostModel) -> tuple[int, Optional[float], Optional[float], Optional[float]]:
    z = df[f"z_{feature}"].to_numpy()
    opens, closes = df["open"].to_numpy(), df["close"].to_numpy()
    candidates = np.where(mask & (np.abs(z) > ENTRY_Z))[0]
    gross, cost, next_free = [], [], -1
    for i in candidates:
        if i <= next_free:
            continue
        entry, exit_price = opens[i + 1], closes[i + horizon]
        gross.append(math.copysign(1, z[i]) * (exit_price - entry) / entry * 1e4)
        cost.append(costs.round_trip_points(symbol) / entry * 1e4)
        next_free = i + horizon
    if len(gross) < 2:
        return len(gross), None, None, None
    gross_arr, cost_arr = np.array(gross), np.array(cost)
    net = gross_arr - cost_arr
    _, p = one_sample_t_test(net)
    contrarian = -gross_arr - cost_arr  # exploratory only: the opposite trade also pays costs
    return len(net), float(net.mean()), p, float(contrarian.mean())


@dataclass
class OrderFlowReport:
    hypothesis: str
    cells: list[OrderFlowCell]
    passes: list[OrderFlowCell]
    holdout_checks: list[OrderFlowCell]
    bars_by_symbol: dict[str, int] = field(default_factory=dict)


def run_study(spec: StudySpec, symbols: Sequence[str] = ("ES", "NQ"), duckdb_path: Optional[Path] = None,
              costs: CostModel = CostModel()) -> OrderFlowReport:
    cells: list[OrderFlowCell] = []
    bars_count = {}
    for symbol in symbols:
        frame = load_frame(symbol, spec.bar_seconds, duckdb_path)
        bars_count[symbol] = len(frame)
        if len(frame) < Z_WINDOW * 2:
            continue
        df = build_features(frame, spec)
        times = df["t"].to_numpy()
        days = np.array([session_day(datetime.fromtimestamp(t, timezone.utc)) for t in times])
        n = len(df)
        for horizon in spec.horizons:
            entry_open = df["open"].shift(-1).to_numpy()
            exit_close = df["close"].shift(-horizon).to_numpy()
            target = np.log(exit_close / entry_open)
            exit_time = df["t"].shift(-horizon).to_numpy()
            entry_time = df["t"].shift(-1).to_numpy()
            contiguous = (exit_time - entry_time) <= horizon * spec.bar_seconds * 2
            base = np.isfinite(target) & contiguous
            base[n - horizon - 1:] = False
            for period in ("desarrollo", "reserva"):
                in_period = (days < spec.development_end) if period == "desarrollo" else (days >= spec.development_end)
                for feature in FEATURES:
                    z = df[f"z_{feature}"].to_numpy()
                    mask = base & in_period & np.isfinite(z)
                    if mask.sum() < 100:
                        continue
                    slope, t_stat, p = newey_west_slope(z[mask], target[mask], horizon)
                    ic = float(stats.spearmanr(z[mask], target[mask]).statistic)
                    trades, mean, trade_p, contrarian = _economic(df, feature, horizon, mask, symbol, costs)
                    cells.append(OrderFlowCell(
                        spec.hypothesis, symbol, feature, horizon, horizon * spec.bar_seconds // 60, period,
                        int(mask.sum()), ic, t_stat, p, trades=trades, trade_mean_bps=mean, trade_p=trade_p,
                        contrarian_mean_bps=contrarian,
                    ))

    development = [c for c in cells if c.period == "desarrollo" and c.slope_p is not None]
    for cell, q in zip(development, benjamini_hochberg([c.slope_p for c in development])):
        cell.q_value = q
        cell.passes = bool(q <= 0.05 and cell.trade_mean_bps is not None and cell.trade_mean_bps > 0
                           and cell.trade_p is not None and cell.trade_p < 0.05)
    winners = {(c.symbol, c.feature, c.horizon_bars): c for c in development if c.passes}
    checks = []
    for cell in cells:
        key = (cell.symbol, cell.feature, cell.horizon_bars)
        if cell.period == "reserva" and key in winners:
            dev = winners[key]
            one_sided = cell.trade_p / 2 if cell.trade_p is not None and (cell.trade_mean_bps or 0) > 0 else 1.0
            cell.passes = bool(np.sign(cell.slope_t or 0) == np.sign(dev.slope_t or 0) and one_sided < 0.05)
            checks.append(cell)
    return OrderFlowReport(spec.hypothesis, cells, [c for c in development if c.passes], checks, bars_count)
