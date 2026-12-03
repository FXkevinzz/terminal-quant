"""Today's risk plan: stops, size and context from the volatility forecast.

The one model that survived out-of-sample testing is the HAR-RV volatility
forecast (it beats EWMA and GARCH). This module turns it into decisions:

* **Noise stops.** How likely is a stop of ``d`` points to be touched by
  noise alone within your typical holding time? Estimated empirically from
  1-minute bars: the adverse excursion from random RTH starts over ``h``
  minutes, divided by that session's realized volatility, gives a fat-tailed
  shape; scaling it by *today's* forecast gives today's probabilities.
* **Size.** Contracts of ES and MES for each stop under a dollar risk budget.
* **Overnight / whole-session risk.** VaR and ES (Student-t on HAR) per
  contract against the drawdown left in the account.
* **Options context.** Expected move and gamma regime from the last ATAS chain
  snapshot, and implied vs forecast volatility (variance risk premium).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from app.quant.volatility_forecast import HarModel, Session, load_sessions, session_day
from app.storage.db import DUCKDB_PATH

NEW_YORK = ZoneInfo("America/New_York")
POINT_VALUE = {"ES": 50.0, "MES": 5.0, "NQ": 20.0, "MNQ": 2.0}
MICRO = {"ES": "MES", "NQ": "MNQ"}
RTH_START, RTH_LAST_START = time(9, 30), time(15, 30)
START_EVERY_MINUTES = 5
DEFAULT_HOLDING_MINUTES = 30
STOP_GRID = {"ES": (4, 6, 8, 10, 12.75, 15, 20, 25, 30), "NQ": (15, 20, 30, 40, 50, 60, 80, 100, 120)}


@dataclass
class StopRow:
    stop_points: float
    noise_touch_probability: float  # P(adverse excursion >= stop within the holding time)
    contracts: int
    micro_contracts: int
    risk_usd_one_contract: float


@dataclass
class OptionsContext:
    recorded_at: str
    regime: Optional[str]
    regime_confidence: Optional[str]
    gamma_flip: Optional[float]
    flip_zone: Optional[tuple[float, float]]
    expected_move_session: Optional[float]
    implied_daily_sigma_points: Optional[float]
    implied_vs_forecast: Optional[float]


@dataclass
class RiskPlan:
    symbol: str
    as_of_session: Optional[str]
    last_close: Optional[float]
    forecast_sigma_points: Optional[float]
    forecast_range_points: Optional[float]
    regime_percentile: Optional[float]
    holding_minutes: int
    holding_source: str
    excursion_samples: int
    risk_budget_usd: float
    stops: list[StopRow] = field(default_factory=list)
    stop_50: Optional[float] = None  # stop touched by noise half the time
    stop_25: Optional[float] = None
    var99_points: Optional[float] = None
    es99_points: Optional[float] = None
    max_contracts_held_session: Optional[int] = None
    max_micro_held_session: Optional[int] = None
    options: Optional[OptionsContext] = None
    sessions_missing: int = 0  # complete sessions after as_of_session not yet imported
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Empirical excursions
# --------------------------------------------------------------------------

def normalized_excursions(
    times: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    sigma_by_day: dict,
    horizon: int,
) -> np.ndarray:
    """Adverse excursions (both directions) over ``horizon`` minutes / session sigma."""
    n = len(close)
    if n <= horizon + 1:
        return np.zeros(0)
    future_high = np.lib.stride_tricks.sliding_window_view(high[1:], horizon).max(axis=1)
    future_low = np.lib.stride_tricks.sliding_window_view(low[1:], horizon).min(axis=1)
    starts = np.arange(len(future_high))
    contiguous = times[starts + horizon] - times[starts] == horizon * 60
    out = []
    for s in starts[contiguous]:
        moment = datetime.fromtimestamp(times[s] + 60, timezone.utc).astimezone(NEW_YORK)
        if moment.minute % START_EVERY_MINUTES or not (RTH_START <= moment.time() <= RTH_LAST_START):
            continue
        sigma = sigma_by_day.get(session_day(moment))
        if not sigma:
            continue
        # A window that only moves in your favour has an adverse excursion of 0.
        out.append(max(future_high[s] - close[s], 0.0) / sigma)  # adverse for a short
        out.append(max(close[s] - future_low[s], 0.0) / sigma)  # adverse for a long
    return np.array(out)


def touch_probability(excursions: np.ndarray, stop_points: float, sigma_points: float) -> float:
    if not len(excursions) or sigma_points <= 0:
        return float("nan")
    return float(np.mean(excursions >= stop_points / sigma_points))


def stop_for_probability(excursions: np.ndarray, probability: float, sigma_points: float) -> Optional[float]:
    """Stop distance touched by noise with the given probability."""
    if not len(excursions):
        return None
    return float(np.quantile(excursions, 1 - probability) * sigma_points)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def sessions_missing(last_session: date, now: datetime) -> int:
    """Complete weekday sessions after ``last_session`` that have already closed (17:00 New York)."""
    local = now.astimezone(NEW_YORK)
    latest_closed = local.date() if local.time() >= time(17, 0) else local.date() - timedelta(days=1)
    missing, day = 0, last_session + timedelta(days=1)
    while day <= latest_closed:
        if day.weekday() < 5:
            missing += 1
        day += timedelta(days=1)
    return missing


def session_sigmas(sessions: Sequence[Session]) -> dict:
    return {s.day: s.close * math.sqrt(s.rv) for s in sessions if s.rv > 0}


def load_minutes(symbol: str, db_path: Path) -> tuple[np.ndarray, ...]:
    with duckdb.connect(str(db_path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT epoch(bar_timestamp), high, low, close FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = 60 ORDER BY bar_timestamp",
            [symbol],
        ).fetchall()
    data = np.array(rows, dtype=float) if rows else np.zeros((0, 4))
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3]


def typical_holding_minutes(symbol: str) -> tuple[int, str]:
    try:
        from app.quant.trade_journal import load_saved_items, normalize

        trades = [t for t in normalize(load_saved_items()) if t.root == symbol and t.duration_seconds > 0]
    except Exception:  # journal missing or unreadable: use the default
        trades = []
    if len(trades) >= 5:
        median = float(np.median([t.duration_seconds for t in trades])) / 60
        return max(1, round(median)), f"mediana de tus {len(trades)} operaciones de {symbol}"
    return DEFAULT_HOLDING_MINUTES, "por defecto (menos de 5 operaciones propias)"


def options_context(symbol: str, forecast_sigma: Optional[float], price: Optional[float]) -> Optional[OptionsContext]:
    from app.quant.atas_live import live_db_path

    path = live_db_path()
    if not path.exists():
        return None
    try:
        with duckdb.connect(str(path), read_only=True) as connection:
            row = connection.execute(
                "SELECT recorded_at, regime, regime_confidence, gamma_flip, flip_zone_low, flip_zone_high, "
                "expected_move_session, atm_iv, forward, expected_move_days FROM atas_gex_levels WHERE symbol = ? "
                "ORDER BY market_time DESC, recorded_at DESC LIMIT 1",
                [symbol],
            ).fetchall()
    except duckdb.Error:
        return None
    if not row:
        return None
    recorded, regime, confidence, flip, low, high, em, iv, forward, iv_days = row[0]
    # The ATM IV is that of the nearest expiry: a 0DTE IV is not comparable with a
    # whole-session forecast, so the ratio is only given for expiries >= 1 day away.
    comparable = iv and (forward or price) and iv_days is not None and iv_days >= 1
    implied = (iv * (forward or price) / math.sqrt(252)) if comparable else None
    return OptionsContext(
        recorded_at=recorded.isoformat() if recorded else "",
        regime=regime,
        regime_confidence=confidence,
        gamma_flip=flip,
        flip_zone=(low, high) if low is not None and high is not None else None,
        expected_move_session=em,
        implied_daily_sigma_points=implied,
        implied_vs_forecast=(implied / forecast_sigma) if implied and forecast_sigma else None,
    )


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------

def build_risk_plan(
    symbol: str = "ES",
    *,
    risk_budget_usd: float = 200.0,
    drawdown_left_usd: float = 2000.0,
    holding_minutes: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> RiskPlan:
    from app.quant.risk_metrics import next_day_risk

    path = Path(db_path or DUCKDB_PATH)
    try:
        sessions = load_sessions(symbol, path)
    except duckdb.Error:
        sessions = []
    if holding_minutes is None:
        holding_minutes, source = typical_holding_minutes(symbol)
    else:
        source = "elegido por ti"
    plan = RiskPlan(symbol, None, None, None, None, None, holding_minutes, source, 0, risk_budget_usd)
    if len(sessions) < 60:
        plan.notes.append("Faltan sesiones de 15 min para la previsión: importa la serie continua de ATAS.")
        return plan

    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    har = HarModel.fit(rv)
    sigma_pct = math.sqrt(har.predict(rv))
    last = sessions[-1]
    plan.as_of_session = last.day.isoformat()
    stale_days = sessions_missing(last.day, datetime.now(timezone.utc))
    plan.sessions_missing = stale_days
    if stale_days:
        plan.notes.append(
            f"Datos de volatilidad hasta {last.day.isoformat()}: faltan {stale_days} sesión(es) completas. "
            "Ejecuta el mantenimiento diario (o la tarea de las 17:30) para actualizar la previsión."
        )
    plan.last_close = last.close
    plan.forecast_sigma_points = last.close * sigma_pct
    plan.forecast_range_points = plan.forecast_sigma_points * math.sqrt(8 / math.pi)
    history = np.sqrt(rv[-250:])
    plan.regime_percentile = float(np.mean(history <= sigma_pct) * 100)

    try:
        times, high, low, close = load_minutes(symbol, path)
    except duckdb.Error:
        times = high = low = close = np.zeros(0)
    excursions = normalized_excursions(times, high, low, close, session_sigmas(sessions), holding_minutes)
    plan.excursion_samples = len(excursions)
    micro = MICRO[symbol]
    for stop in STOP_GRID[symbol]:
        risk_one = stop * POINT_VALUE[symbol]
        plan.stops.append(StopRow(
            stop_points=stop,
            noise_touch_probability=touch_probability(excursions, stop, plan.forecast_sigma_points),
            contracts=int(risk_budget_usd // risk_one),
            micro_contracts=int(risk_budget_usd // (stop * POINT_VALUE[micro])),
            risk_usd_one_contract=risk_one,
        ))
    plan.stop_50 = stop_for_probability(excursions, 0.50, plan.forecast_sigma_points)
    plan.stop_25 = stop_for_probability(excursions, 0.25, plan.forecast_sigma_points)
    if len(excursions) < 500:
        plan.notes.append(
            f"Solo {len(excursions)} excursiones de 1 min: las probabilidades de stop son orientativas."
        )

    risk = {item.alpha: item for item in next_day_risk(sessions)}
    if 0.01 in risk:
        plan.var99_points = risk[0.01].var_points
        plan.es99_points = risk[0.01].es_points
        es_usd = risk[0.01].es_points * POINT_VALUE[symbol]
        plan.max_contracts_held_session = int(drawdown_left_usd // es_usd) if es_usd > 0 else None
        plan.max_micro_held_session = int(drawdown_left_usd // (risk[0.01].es_points * POINT_VALUE[micro]))
    plan.options = options_context(symbol, plan.forecast_sigma_points, last.close)
    if plan.options and plan.options.recorded_at:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(plan.options.recorded_at).replace(tzinfo=timezone.utc)
        if age.days >= 2:
            plan.notes.append(f"La última cadena de opciones tiene {age.days} días: el contexto GEX puede estar desfasado.")
    return plan
