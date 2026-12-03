"""Tail risk, risk-measure backtesting and performance metrics.

Three questions, answered with out-of-sample evidence:

1. **How fat are the tails?** Skewness, excess kurtosis, Jarque-Bera, a
   Student-t fit (degrees of freedom) and the Hill tail index of losses, plus
   how many >3-sigma days happened versus what a normal law expects.
2. **Which risk measure can be trusted?** One-day 99%/95% Value-at-Risk and
   Expected Shortfall from (a) a normal law, (b) historical simulation and
   (c) the HAR-RV volatility forecast scaled by Student-t quantiles, each
   forecast with data available the day before and checked with Kupiec's
   proportion-of-failures test.
3. **How good is a P&L stream, really?** Sharpe, Sortino, Calmar, maximum
   drawdown, ulcer index and the Probabilistic Sharpe Ratio (the probability
   that the true Sharpe is above zero given skew, kurtosis and sample size).

Plus a Monte Carlo of a funded (prop) account: resampling the trader's own
trades to estimate the probability of reaching the profit target before the
trailing drawdown limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from app.quant.volatility_forecast import HarModel, Session


# --------------------------------------------------------------------------
# 1. Distribution of returns
# --------------------------------------------------------------------------

@dataclass
class TailSummary:
    observations: int
    mean_pct: float
    std_pct: float
    skewness: float
    excess_kurtosis: float
    jarque_bera_p: float
    student_t_df: Optional[float]
    hill_tail_index: Optional[float]
    worst_pct: float
    best_pct: float
    beyond_3sd_observed: int
    beyond_3sd_normal_expected: float


def hill_estimator(losses: np.ndarray, tail_fraction: float = 0.05) -> Optional[float]:
    """Tail index alpha of the largest losses (lower = fatter; normal ~ infinite, stocks ~3-4)."""
    positive = np.sort(losses[losses > 0])[::-1]
    k = max(int(len(losses) * tail_fraction), 10)
    if len(positive) <= k:
        return None
    top = positive[: k + 1]
    logs = np.log(top[:-1]) - np.log(top[-1])
    mean = logs.mean()
    return float(1.0 / mean) if mean > 0 else None


def tail_summary(returns: Sequence[float]) -> TailSummary:
    r = np.asarray(returns, dtype=float)
    std = float(r.std(ddof=1))
    df = None
    if len(r) >= 100:
        try:
            df_fit, _, _ = stats.t.fit(r)
            df = float(df_fit)
        except (RuntimeError, ValueError):
            df = None
    beyond = int(np.sum(np.abs(r - r.mean()) > 3 * std))
    return TailSummary(
        observations=len(r),
        mean_pct=float(r.mean() * 100),
        std_pct=std * 100,
        skewness=float(stats.skew(r)),
        excess_kurtosis=float(stats.kurtosis(r)),
        jarque_bera_p=float(stats.jarque_bera(r).pvalue),
        student_t_df=df,
        hill_tail_index=hill_estimator(-r),
        worst_pct=float(r.min() * 100),
        best_pct=float(r.max() * 100),
        beyond_3sd_observed=beyond,
        beyond_3sd_normal_expected=float(len(r) * 2 * stats.norm.sf(3)),
    )


# --------------------------------------------------------------------------
# 2. Value-at-Risk / Expected Shortfall, forecast and backtested
# --------------------------------------------------------------------------

def kupiec_pof(exceptions: int, observations: int, alpha: float) -> float:
    """p-value of Kupiec's proportion-of-failures test (H0: exception rate = alpha)."""
    if observations == 0:
        return 1.0
    x, n = exceptions, observations
    rate = x / n
    if rate in (0.0, 1.0):
        log_lik_alt = 0.0
    else:
        log_lik_alt = (n - x) * math.log(1 - rate) + x * math.log(rate)
    log_lik_null = (n - x) * math.log(1 - alpha) + x * math.log(alpha)
    statistic = -2 * (log_lik_null - log_lik_alt)
    return float(stats.chi2.sf(max(statistic, 0.0), df=1))


def _t_standardized_quantile(df: float, alpha: float) -> float:
    """alpha-quantile of a unit-variance Student-t."""
    return float(stats.t.ppf(alpha, df) * math.sqrt((df - 2) / df))


def _t_standardized_es(df: float, alpha: float) -> float:
    """Expected shortfall (as a negative number) of a unit-variance Student-t."""
    q = stats.t.ppf(alpha, df)
    es = -(stats.t.pdf(q, df) / alpha) * (df + q**2) / (df - 1)
    return float(es * math.sqrt((df - 2) / df))


@dataclass
class VarBacktest:
    model: str
    alpha: float
    observations: int
    exceptions: int
    exception_rate: float
    kupiec_p: float
    avg_var_pct: float
    es_forecast_pct: Optional[float]
    realized_es_pct: Optional[float]  # mean loss on exception days
    verdict: str


def var_backtest(sessions: Sequence[Session], window: int = 250, refit_every: int = 20,
                 alphas: Sequence[float] = (0.01, 0.05)) -> list[VarBacktest]:
    """One-day-ahead VaR/ES forecasts from three models, scored on unseen sessions."""
    returns = np.array([s.ret for s in sessions])
    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    n = len(returns)
    if n < window + 50:
        return []
    forecasts: dict[tuple[str, float], list[tuple[float, float]]] = {}
    realized: list[float] = []
    har = None
    t_df = 6.0
    for t in range(window, n):
        hist = returns[t - window: t]
        if har is None or (t - window) % refit_every == 0:
            har = HarModel.fit(rv[:t])
            # Degrees of freedom of returns standardized by realized volatility.
            standardized = returns[22:t] / np.sqrt(rv[21:t - 1])
            try:
                fitted_df = stats.t.fit(standardized, floc=0)[0]
                t_df = float(min(max(fitted_df, 2.5), 50.0))
            except (RuntimeError, ValueError):
                pass
        sigma_har = math.sqrt(har.predict(rv[:t]))
        mu, sd = hist.mean(), hist.std(ddof=1)
        for alpha in alphas:
            z = stats.norm.ppf(alpha)
            normal_var = -(mu + z * sd)
            normal_es = -(mu - sd * stats.norm.pdf(z) / alpha)
            q = np.quantile(hist, alpha)
            hist_var = -q
            tail = hist[hist <= q]
            hist_es = -tail.mean() if len(tail) else hist_var
            har_var = -sigma_har * _t_standardized_quantile(t_df, alpha)
            har_es = -sigma_har * _t_standardized_es(t_df, alpha)
            forecasts.setdefault(("Normal", alpha), []).append((normal_var, normal_es))
            forecasts.setdefault(("Histórico 250 sesiones", alpha), []).append((hist_var, hist_es))
            forecasts.setdefault(("HAR-RV + t de Student", alpha), []).append((har_var, har_es))
        realized.append(returns[t])

    actual = np.array(realized)
    results = []
    for (model, alpha), values in forecasts.items():
        var = np.array([v[0] for v in values])
        es = np.array([v[1] for v in values])
        hits = actual < -var
        exceptions = int(hits.sum())
        p = kupiec_pof(exceptions, len(actual), alpha)
        rate = exceptions / len(actual)
        if p >= 0.05:
            verdict = "fiable (tasa de excepciones compatible con el nivel)"
        elif rate > alpha:
            verdict = "SUBESTIMA el riesgo (demasiadas pérdidas superan el VaR)"
        else:
            verdict = "demasiado conservador"
        results.append(VarBacktest(
            model=model, alpha=alpha, observations=len(actual), exceptions=exceptions,
            exception_rate=rate, kupiec_p=p, avg_var_pct=float(var.mean() * 100),
            es_forecast_pct=float(es[hits].mean() * 100) if exceptions else None,
            realized_es_pct=float(-actual[hits].mean() * 100) if exceptions else None,
            verdict=verdict,
        ))
    return sorted(results, key=lambda result: (result.alpha, result.model))


@dataclass
class NextDayRisk:
    alpha: float
    var_pct: float
    es_pct: float
    var_points: float
    es_points: float
    t_df: float


def next_day_risk(sessions: Sequence[Session], alphas: Sequence[float] = (0.01, 0.05)) -> list[NextDayRisk]:
    """Tomorrow's VaR/ES from HAR-RV with Student-t tails (the model validated above)."""
    returns = np.array([s.ret for s in sessions])
    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    har = HarModel.fit(rv)
    sigma = math.sqrt(har.predict(rv))
    standardized = returns[22:] / np.sqrt(rv[21:-1])
    df = float(min(max(stats.t.fit(standardized, floc=0)[0], 2.5), 50.0))
    price = sessions[-1].close
    out = []
    for alpha in alphas:
        var = -sigma * _t_standardized_quantile(df, alpha)
        es = -sigma * _t_standardized_es(df, alpha)
        out.append(NextDayRisk(alpha=alpha, var_pct=var * 100, es_pct=es * 100,
                               var_points=var * price, es_points=es * price, t_df=df))
    return out


# --------------------------------------------------------------------------
# 3. Performance metrics
# --------------------------------------------------------------------------

@dataclass
class Performance:
    observations: int
    total: float
    mean: float
    hit_rate: float
    sharpe: Optional[float]  # per observation (not annualized)
    sortino: Optional[float]
    max_drawdown: float
    calmar: Optional[float]  # total / max drawdown
    ulcer_index: float
    profit_factor: Optional[float]
    probabilistic_sharpe: Optional[float]  # P(true Sharpe > 0)
    trades_needed_for_95pct: Optional[int]


def probabilistic_sharpe(values: np.ndarray, benchmark: float = 0.0) -> Optional[float]:
    """Bailey & Lopez de Prado PSR: P(true SR > benchmark) given skew/kurtosis/sample size."""
    n = len(values)
    sd = values.std(ddof=1)
    if n < 10 or sd == 0:
        return None
    sr = values.mean() / sd
    skew = stats.skew(values)
    kurt = stats.kurtosis(values, fisher=False)
    denominator = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denominator <= 0:
        return None
    return float(stats.norm.cdf((sr - benchmark) * math.sqrt(n - 1) / math.sqrt(denominator)))


def performance(values: Sequence[float]) -> Performance:
    v = np.asarray(values, dtype=float)
    equity = np.cumsum(v)
    peaks = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    drawdowns = peaks - equity
    max_dd = float(drawdowns.max()) if len(v) else 0.0
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    downside = np.sqrt(np.mean(np.minimum(v, 0) ** 2)) if len(v) else 0.0
    gains, losses = v[v > 0].sum(), -v[v < 0].sum()
    sharpe = float(v.mean() / sd) if sd else None
    needed = None
    if sharpe and sharpe > 0:
        needed = int(math.ceil((1.645 / sharpe) ** 2))
    return Performance(
        observations=len(v), total=float(v.sum()), mean=float(v.mean()) if len(v) else 0.0,
        hit_rate=float(np.mean(v > 0)) if len(v) else 0.0, sharpe=sharpe,
        sortino=float(v.mean() / downside) if downside else None, max_drawdown=max_dd,
        calmar=float(v.sum() / max_dd) if max_dd else None,
        ulcer_index=float(np.sqrt(np.mean(drawdowns**2))) if len(v) else 0.0,
        profit_factor=float(gains / losses) if losses else None,
        probabilistic_sharpe=probabilistic_sharpe(v), trades_needed_for_95pct=needed,
    )


# --------------------------------------------------------------------------
# 4. Funded-account Monte Carlo
# --------------------------------------------------------------------------

@dataclass
class PropSimulation:
    trades_in_sample: int
    paths: int
    drawdown_limit: float
    profit_target: float
    max_trades: int
    trailing: bool
    pass_probability: float
    fail_probability: float
    undecided_probability: float
    median_trades_to_pass: Optional[float]
    median_trades_to_fail: Optional[float]
    expectancy_per_trade: float
    warnings: list[str] = field(default_factory=list)


def prop_monte_carlo(
    pnl: Sequence[float], *, drawdown_limit: float, profit_target: float, max_trades: int = 200,
    trailing: bool = True, paths: int = 20000, seed: int = 11,
) -> PropSimulation:
    """Resample trades (i.i.d. bootstrap) until target, drawdown breach or ``max_trades``.

    Trailing mode: the limit trails the equity peak (most evaluation accounts);
    otherwise it is fixed from the starting balance.
    """
    trades = np.asarray(pnl, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(trades, size=(paths, max_trades), replace=True)
    equity = np.cumsum(draws, axis=1)
    if trailing:
        peaks = np.maximum.accumulate(np.concatenate([np.zeros((paths, 1)), equity], axis=1), axis=1)[:, 1:]
        breach = (peaks - equity) >= drawdown_limit
    else:
        breach = equity <= -drawdown_limit
    reach = equity >= profit_target
    first_breach = np.where(breach.any(axis=1), breach.argmax(axis=1), max_trades)
    first_reach = np.where(reach.any(axis=1), reach.argmax(axis=1), max_trades)
    passed = first_reach < first_breach
    failed = first_breach < first_reach
    warnings = []
    if len(trades) < 50:
        warnings.append(
            f"Solo {len(trades)} operaciones para remuestrear: la simulación hereda la incertidumbre de una muestra pequeña."
        )
    return PropSimulation(
        trades_in_sample=len(trades), paths=paths, drawdown_limit=drawdown_limit,
        profit_target=profit_target, max_trades=max_trades, trailing=trailing,
        pass_probability=float(passed.mean()), fail_probability=float(failed.mean()),
        undecided_probability=float(1 - passed.mean() - failed.mean()),
        median_trades_to_pass=float(np.median(first_reach[passed]) + 1) if passed.any() else None,
        median_trades_to_fail=float(np.median(first_breach[failed]) + 1) if failed.any() else None,
        expectancy_per_trade=float(trades.mean()), warnings=warnings,
    )
