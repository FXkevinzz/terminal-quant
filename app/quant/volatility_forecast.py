"""Next-session volatility forecasts for ES/NQ, validated out of sample.

Daily realized variance (RV) is the sum of squared 15-minute log returns of
each CME Globex session (18:00-17:00 New York), including the return across
the session break. Three forecasters of the next session's variance:

* **HAR-RV** (Corsi, 2009): RV_{t+1} = b0 + b_d RV_t + b_w RV_week + b_m RV_month,
  fitted by OLS on log-variances (robust to spikes) with a bias correction.
* **GARCH(1,1)** on session returns, Gaussian quasi-maximum likelihood.
* **EWMA** (RiskMetrics, lambda = 0.94) on realized variance.

Every model is refitted on an expanding window and scored only on sessions
it has not seen (QLIKE, the loss that ranks variance forecasts consistently
when the target is noisy). Diebold-Mariano tests whether the best model beats
the simple EWMA. The forecast is reported as a 1-sigma range in points and a
regime label (percentile against the last year of forecasts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
from scipy import optimize, stats

from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")
EWMA_LAMBDA = 0.94
MIN_TRAIN_SESSIONS = 120
MIN_BARS_PER_SESSION = 40  # 10 hours of 15-minute bars


@dataclass(frozen=True)
class Session:
    day: date  # session date = the New York date it closes on
    close: float
    ret: float  # close-to-close log return
    rv: float  # realized variance (sum of squared intraday log returns)
    high: float
    low: float


def session_day(moment: datetime) -> date:
    local = moment.astimezone(NEW_YORK)
    return (local + timedelta(days=1)).date() if local.hour >= 18 else local.date()


def build_sessions(times: Sequence[float], closes: Sequence[float], highs: Sequence[float], lows: Sequence[float]) -> list[Session]:
    """Daily sessions from 15m bars (``times`` are bar opens in epoch seconds, UTC)."""
    grouped: dict[date, list[int]] = {}
    for index, stamp in enumerate(times):
        grouped.setdefault(session_day(datetime.fromtimestamp(stamp, timezone.utc)), []).append(index)
    sessions: list[Session] = []
    previous_close: Optional[float] = None
    for day in sorted(grouped):
        idx = grouped[day]
        if len(idx) < MIN_BARS_PER_SESSION:
            previous_close = closes[idx[-1]]
            continue
        prices = [closes[i] for i in idx]
        start = previous_close if previous_close is not None else prices[0]
        log_prices = np.log(np.array([start] + prices))
        returns = np.diff(log_prices)
        sessions.append(
            Session(
                day=day,
                close=prices[-1],
                ret=float(log_prices[-1] - log_prices[0]),
                rv=float(np.sum(returns**2)),
                high=max(highs[i] for i in idx),
                low=min(lows[i] for i in idx),
            )
        )
        previous_close = prices[-1]
    return sessions


# --------------------------------------------------------------------------
# Models: each returns the variance forecast for the session after ``train``.
# --------------------------------------------------------------------------

def _har_features(rv: np.ndarray, t: int) -> np.ndarray:
    return np.array([1.0, rv[t], rv[max(0, t - 4): t + 1].mean(), rv[max(0, t - 21): t + 1].mean()])


@dataclass
class HarModel:
    coef: np.ndarray
    bias: float  # exp(residual variance / 2) style smearing correction

    @classmethod
    def fit(cls, rv: np.ndarray) -> "HarModel":
        log_rv = np.log(rv)
        rows = [_har_features(log_rv, t) for t in range(21, len(rv) - 1)]
        x = np.array(rows)
        y = log_rv[22:]
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        residuals = y - x @ coef
        # Duan smearing: unbiased back-transform from log to levels.
        bias = float(np.mean(np.exp(residuals)))
        return cls(coef=coef, bias=bias)

    def predict(self, rv: np.ndarray) -> float:
        log_rv = np.log(rv)
        return float(np.exp(_har_features(log_rv, len(rv) - 1) @ self.coef) * self.bias)


@dataclass
class GarchModel:
    omega: float
    alpha: float
    beta: float
    last_variance: float
    last_return: float

    @staticmethod
    def _filter(params: np.ndarray, returns: np.ndarray) -> np.ndarray:
        omega, alpha, beta = params
        variance = np.empty(len(returns))
        variance[0] = returns.var()
        for t in range(1, len(returns)):
            variance[t] = omega + alpha * returns[t - 1] ** 2 + beta * variance[t - 1]
        return variance

    @classmethod
    def fit(cls, returns: np.ndarray) -> "GarchModel":
        returns = returns - returns.mean()
        sample_var = returns.var()

        def neg_loglik(params: np.ndarray) -> float:
            omega, alpha, beta = params
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
                return 1e12
            variance = cls._filter(params, returns)
            return float(0.5 * np.sum(np.log(variance) + returns**2 / variance))

        start = np.array([sample_var * 0.05, 0.08, 0.9])
        result = optimize.minimize(neg_loglik, start, method="Nelder-Mead",
                                   options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 4000})
        omega, alpha, beta = result.x
        variance = cls._filter(result.x, returns)
        return cls(omega=float(omega), alpha=float(alpha), beta=float(beta),
                   last_variance=float(variance[-1]), last_return=float(returns[-1]))

    def predict(self) -> float:
        return self.omega + self.alpha * self.last_return**2 + self.beta * self.last_variance


def ewma_forecast(rv: np.ndarray, lam: float = EWMA_LAMBDA) -> float:
    weights = lam ** np.arange(len(rv))[::-1]
    return float(np.sum(weights * rv) / np.sum(weights))


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def qlike(forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """QLIKE loss per observation (lower is better; robust to noisy RV proxies)."""
    ratio = realized / forecast
    return ratio - np.log(ratio) - 1.0


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """DM statistic for E[loss_a - loss_b] = 0 with Newey-West variance.

    Negative statistic: model A has lower loss. Returns (statistic, two-sided p).
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    mean = d.mean()
    centered = d - mean
    variance = np.sum(centered**2) / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1 - k / (lag + 1)
        variance += 2 * weight * np.sum(centered[k:] * centered[:-k]) / n
    if variance <= 0:
        return 0.0, 1.0
    statistic = mean / math.sqrt(variance / n)
    return float(statistic), float(2 * stats.norm.sf(abs(statistic)))


@dataclass
class ModelScore:
    model: str
    qlike: float
    mse_ratio_vs_ewma: Optional[float]
    dm_vs_ewma: Optional[float] = None
    dm_p_value: Optional[float] = None
    coverage_1sd: Optional[float] = None  # share of sessions with |return| <= 1 sigma (~68% if calibrated)


@dataclass
class VolatilityReport:
    symbol: str
    sessions: int
    oos_sessions: int
    first_day: Optional[str]
    last_day: Optional[str]
    scores: list[ModelScore]
    best_model: Optional[str]
    forecast_model: Optional[str]
    next_sigma_pct: Optional[float]
    next_sigma_points: Optional[float]
    next_range_points: Optional[float]  # expected high-low (Parkinson relation)
    regime: Optional[str]
    regime_percentile: Optional[float]
    last_close: Optional[float]
    har_coefficients: Optional[dict[str, float]] = None
    garch_params: Optional[dict[str, float]] = None
    history: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def evaluate(sessions: Sequence[Session], refit_every: int = 20) -> tuple[dict[str, np.ndarray], np.ndarray, list[date]]:
    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    returns = np.array([s.ret for s in sessions])
    forecasts: dict[str, list[float]] = {"HAR-RV": [], "GARCH(1,1)": [], "EWMA": []}
    realized, days = [], []
    har = garch = None
    for t in range(MIN_TRAIN_SESSIONS, len(sessions)):
        if har is None or (t - MIN_TRAIN_SESSIONS) % refit_every == 0:
            har = HarModel.fit(rv[:t])
            garch = GarchModel.fit(returns[:t])
        forecasts["HAR-RV"].append(har.predict(rv[:t]))
        # GARCH one-step forecast using the coefficients with the filter run to t.
        filtered = GarchModel._filter(np.array([garch.omega, garch.alpha, garch.beta]), returns[:t] - returns[:t].mean())
        forecasts["GARCH(1,1)"].append(garch.omega + garch.alpha * (returns[t - 1] - returns[:t].mean()) ** 2 + garch.beta * filtered[-1])
        forecasts["EWMA"].append(ewma_forecast(rv[:t]))
        realized.append(rv[t])
        days.append(sessions[t].day)
    return {name: np.array(values) for name, values in forecasts.items()}, np.array(realized), days


def volatility_report(symbol: str, sessions: Sequence[Session]) -> VolatilityReport:
    report = VolatilityReport(
        symbol=symbol, sessions=len(sessions), oos_sessions=0,
        first_day=sessions[0].day.isoformat() if sessions else None,
        last_day=sessions[-1].day.isoformat() if sessions else None,
        scores=[], best_model=None, forecast_model=None, next_sigma_pct=None,
        next_sigma_points=None, next_range_points=None, regime=None,
        regime_percentile=None, last_close=sessions[-1].close if sessions else None,
    )
    if len(sessions) < MIN_TRAIN_SESSIONS + 30:
        report.warnings.append(
            f"Solo {len(sessions)} sesiones: hacen falta al menos {MIN_TRAIN_SESSIONS + 30} para evaluar fuera de muestra."
        )
        return report

    forecasts, realized, days = evaluate(sessions)
    report.oos_sessions = len(realized)
    returns_oos = np.array([s.ret for s in sessions[MIN_TRAIN_SESSIONS:]])
    losses = {name: qlike(values, realized) for name, values in forecasts.items()}
    ewma_mse = float(np.mean((forecasts["EWMA"] - realized) ** 2))
    for name, values in forecasts.items():
        score = ModelScore(
            model=name,
            qlike=float(losses[name].mean()),
            mse_ratio_vs_ewma=float(np.mean((values - realized) ** 2)) / ewma_mse if ewma_mse else None,
            coverage_1sd=float(np.mean(np.abs(returns_oos) <= np.sqrt(values))),
        )
        if name != "EWMA":
            score.dm_vs_ewma, score.dm_p_value = diebold_mariano(losses[name], losses["EWMA"])
        report.scores.append(score)
    best = min(report.scores, key=lambda score: score.qlike)
    report.best_model = best.model
    # Use the best model only if it beats EWMA significantly; otherwise EWMA (simplest).
    use = best.model if best.model == "EWMA" or (best.dm_p_value is not None and best.dm_p_value < 0.05) else "EWMA"
    report.forecast_model = use
    if use != best.model:
        report.warnings.append(
            f"{best.model} tiene menor pérdida pero no supera a EWMA de forma significativa: se usa EWMA."
        )

    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    returns = np.array([s.ret for s in sessions])
    har = HarModel.fit(rv)
    garch = GarchModel.fit(returns)
    next_variance = {"HAR-RV": har.predict(rv), "GARCH(1,1)": garch.predict(), "EWMA": ewma_forecast(rv)}[use]
    sigma = math.sqrt(next_variance)
    last_close = sessions[-1].close
    report.next_sigma_pct = sigma * 100
    report.next_sigma_points = last_close * sigma
    # Parkinson: E[high-low] ~= sqrt(8/pi) * sigma for a driftless diffusion.
    report.next_range_points = last_close * sigma * math.sqrt(8 / math.pi)
    reference = forecasts[use][-250:]
    percentile = float(stats.percentileofscore(reference, next_variance))
    report.regime_percentile = percentile
    report.regime = "baja" if percentile < 25 else "alta" if percentile > 75 else "normal"
    report.har_coefficients = dict(zip(("constante", "diaria", "semanal", "mensual"), map(float, har.coef)))
    report.garch_params = {
        "omega": garch.omega, "alpha": garch.alpha, "beta": garch.beta,
        "persistencia": garch.alpha + garch.beta,
    }
    report.history = [
        {
            "day": day.isoformat(),
            "realized_sigma_pct": math.sqrt(value) * 100,
            "forecast_sigma_pct": math.sqrt(forecasts[use][i]) * 100,
        }
        for i, (day, value) in enumerate(zip(days, realized))
    ][-250:]
    return report


def complete_sessions(sessions: Sequence[Session], now: Optional[datetime] = None) -> list[Session]:
    """Drop the session still trading (it closes at 17:00 New York): a partial
    session would enter the models as a full one with too little variance."""
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(NEW_YORK)
    open_session = (local + timedelta(days=1)).date() if local.hour >= 18 else local.date()
    closed = local.hour >= 17 and local.hour < 18
    return [s for s in sessions if s.day < open_session or (s.day == open_session and closed)]


def load_sessions(symbol: str, duckdb_path: Optional[Path] = None, *, now: Optional[datetime] = None) -> list[Session]:
    """Complete sessions only (see ``complete_sessions``)."""
    path = duckdb_path or db.DUCKDB_PATH
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT epoch(bar_timestamp), close, high, low FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = 900 ORDER BY bar_timestamp",
            [symbol],
        ).fetchall()
    if not rows:
        return []
    array = np.array(rows, dtype=float)
    return complete_sessions(build_sessions(array[:, 0], array[:, 1], array[:, 2], array[:, 3]), now)
