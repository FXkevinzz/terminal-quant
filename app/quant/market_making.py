"""S6: Avellaneda-Stoikov market making on ES 1-minute bars (theoretical).

    reservation  r = s - q * gamma * sigma^2 * tau
    spread       delta_a + delta_b = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)

Units: points and minutes. ``sigma`` is the rolling std of 1-minute changes,
``tau`` the minutes left in the quoting horizon (capped: the textbook finite
horizon of a whole session gives absurd spreads at the open), ``k`` the decay
of fill intensity with distance, fitted from the data as
lambda(delta) = A * exp(-k * delta) with lambda = P(next bar trades delta
points beyond the mid).

Why this is *not* a tradable backtest: OHLC bars cannot tell whether a resting
order at the touch would have been filled (queue position), and ES trades with
a one-tick spread where HFT firms own the front of the queue. Two fill rules
bound the truth:

* optimistic: filled when the next bar touches the quote;
* conservative: filled only when the next bar trades *through* it by a tick.

The gap between them is adverse selection: touches that never trade through
are the fills you get when price is about to run over you.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from app.quant.canonical_strategies import COMMISSION_USD, POINT_VALUE, TICK, rolling_std
from app.quant.volatility_forecast import session_day
from app.storage.db import DUCKDB_PATH

NEW_YORK = ZoneInfo("America/New_York")
SIGMA_WINDOW = 60
HORIZON_MINUTES = 30
MAX_INVENTORY = 5
GAMMAS = (0.01, 0.05, 0.1)


@dataclass
class FillModel:
    a: float  # fills per minute at the mid
    k: float  # per point
    distances: list[float]
    intensities: list[float]


def fit_fill_intensity(close: np.ndarray, high: np.ndarray, low: np.ndarray, tick: float = 0.25) -> FillModel:
    """lambda(delta): share of next bars whose high (low) reaches mid + (-) delta."""
    mid, nxt_high, nxt_low = close[:-1], high[1:], low[1:]
    distances = [tick * i for i in range(1, 13)]
    intensities = []
    for delta in distances:
        up = np.mean(nxt_high >= mid + delta)
        down = np.mean(nxt_low <= mid - delta)
        intensities.append(float((up + down) / 2))
    x = np.array(distances)
    y = np.log(np.maximum(np.array(intensities), 1e-6))
    slope, intercept = np.polyfit(x, y, 1)
    return FillModel(a=float(math.exp(intercept)), k=float(-slope), distances=distances, intensities=intensities)


def quotes(mid: float, inventory: int, gamma: float, sigma: float, tau: float, k: float) -> tuple[float, float, float]:
    """(reservation, bid, ask) before tick rounding."""
    reservation = mid - inventory * gamma * sigma**2 * tau
    half = (gamma * sigma**2 * tau + (2 / gamma) * math.log(1 + gamma / k)) / 2
    return reservation, reservation - half, reservation + half


@dataclass
class MMResult:
    gamma: float
    fill_rule: str
    days: int
    fills: int
    pnl_usd: float
    mean_daily_usd: float
    sharpe_annual: Optional[float]
    worst_day_usd: float
    max_abs_inventory: int
    mean_quoted_spread_ticks: float


def simulate(
    times: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    gamma: float,
    k: float,
    *,
    through_ticks: int = 0,
    symbol: str = "ES",
    horizon: int = HORIZON_MINUTES,
    max_inventory: int = MAX_INVENTORY,
) -> MMResult:
    tick, point_value = TICK[symbol], POINT_VALUE[symbol]
    commission_points = COMMISSION_USD / point_value
    sigma = rolling_std(np.diff(close, prepend=close[0]), SIGMA_WINDOW)
    days = [session_day(datetime.fromtimestamp(t + 60, timezone.utc)) for t in times]
    cash, inventory, fills = 0.0, 0, 0
    daily: dict = {}
    spreads: list[float] = []
    max_inv = 0
    for t in range(len(close) - 1):
        last_of_session = days[t + 1] != days[t]
        if last_of_session or not np.isfinite(sigma[t]) or sigma[t] <= 0:
            if inventory:  # flatten at the session end, crossing one tick
                cash += inventory * (close[t] - np.sign(inventory) * tick) - abs(inventory) * commission_points
                inventory = 0
            daily[days[t]] = daily.get(days[t], 0.0) + cash
            cash = 0.0
            continue
        mid = close[t]
        _, bid, ask = quotes(mid, inventory, gamma, float(sigma[t]), float(horizon), k)
        bid = min(math.floor(bid / tick) * tick, mid - tick / 2)
        ask = max(math.ceil(ask / tick) * tick, mid + tick / 2)
        bid, ask = math.floor(bid / tick) * tick, math.ceil(ask / tick) * tick
        spreads.append((ask - bid) / tick)
        through = through_ticks * tick
        if inventory < max_inventory and low[t + 1] <= bid - through:
            inventory += 1
            cash -= bid + commission_points
            fills += 1
        if inventory > -max_inventory and high[t + 1] >= ask + through:
            inventory -= 1
            cash += ask - commission_points
            fills += 1
        max_inv = max(max_inv, abs(inventory))
        # Mark to market at the bar close so each session closes its own P&L.
        daily[days[t]] = daily.get(days[t], 0.0) + cash + inventory * close[t + 1]
        cash = -inventory * close[t + 1]
    values = np.array(list(daily.values())) * point_value
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return MMResult(
        gamma=gamma,
        fill_rule="atraviesa 1 tick (conservador)" if through_ticks else "toca el precio (optimista)",
        days=len(values),
        fills=fills,
        pnl_usd=float(values.sum()),
        mean_daily_usd=float(values.mean()) if len(values) else 0.0,
        sharpe_annual=float(values.mean() / sd * math.sqrt(252)) if sd else None,
        worst_day_usd=float(values.min()) if len(values) else 0.0,
        max_abs_inventory=max_inv,
        mean_quoted_spread_ticks=float(np.mean(spreads)) if spreads else 0.0,
    )


@dataclass
class MMReport:
    symbol: str
    bars: int
    first: Optional[str]
    last: Optional[str]
    fill_model: Optional[FillModel]
    sigma_points_per_min: Optional[float]
    results: list[MMResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def run_market_making(symbol: str = "ES", db_path: Optional[Path] = None, gammas: Sequence[float] = GAMMAS) -> MMReport:
    try:
        with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
            rows = connection.execute(
                "SELECT epoch(bar_timestamp), close, high, low FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = 60 ORDER BY bar_timestamp",
                [symbol],
            ).fetchall()
    except duckdb.Error:
        rows = []
    if len(rows) < SIGMA_WINDOW * 10:
        return MMReport(symbol, len(rows), None, None, None, None,
                        notes=["Sin suficientes velas de 1 min: importa el histórico de ATAS."])
    data = np.array(rows, dtype=float)
    times, close, high, low = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    model = fit_fill_intensity(close, high, low, TICK[symbol])
    report = MMReport(
        symbol=symbol,
        bars=len(rows),
        first=datetime.fromtimestamp(times[0], timezone.utc).isoformat(),
        last=datetime.fromtimestamp(times[-1], timezone.utc).isoformat(),
        fill_model=model,
        sigma_points_per_min=float(np.std(np.diff(close))),
    )
    for gamma in gammas:
        for through in (0, 1):
            report.results.append(simulate(times, close, high, low, gamma, model.k, through_ticks=through, symbol=symbol))
    report.notes.append(
        "Simulación teórica: con velas no se sabe la posición en la cola. La diferencia entre "
        "'toca' y 'atraviesa' es la selección adversa; en ES el spread es de 1 tick y la cola "
        "la dominan firmas de alta frecuencia."
    )
    return report
