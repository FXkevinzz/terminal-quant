"""Statistical primitives shared by the backtests and the strategy signals.

Everything here is deterministic (bootstraps take an explicit seed) and works
on plain sequences, so results can be audited and reproduced exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats as scipy_stats


# MacKinnon (2010) response-surface coefficients, constant-only regression:
# critical value(T) = b0 + b1 / T + b2 / T**2 (+ b3 / T**3).
_ADF_CRITICAL_COEFFICIENTS = {
    0.01: (-3.43035, -6.5393, -16.786, -79.433),
    0.05: (-2.86154, -2.8903, -4.234, -40.040),
    0.10: (-2.56677, -1.5384, -2.809, 0.0),
}
# Engle-Granger residual test with two variables (N=2), constant term.
_ENGLE_GRANGER_CRITICAL_COEFFICIENTS = {
    0.01: (-3.89644, -10.9519, -22.527, 0.0),
    0.05: (-3.33613, -6.1101, -6.823, 0.0),
    0.10: (-3.04445, -4.2412, -2.720, 0.0),
}


def _critical_value(coefficients: tuple[float, ...], observations: int) -> float:
    b0, b1, b2, b3 = coefficients
    t = float(observations)
    return b0 + b1 / t + b2 / t**2 + b3 / t**3


@dataclass(frozen=True)
class UnitRootTest:
    statistic: float
    lags: int
    observations: int
    critical_values: dict[float, float]

    def rejects_unit_root(self, significance: float = 0.05) -> bool:
        """True when the series is stationary at the given level."""
        return self.statistic < self.critical_values[significance]


def _adf_statistic(
    series: np.ndarray,
    lags: int,
    start: Optional[int] = None,
    constant: bool = True,
) -> tuple[float, int, float]:
    """ADF regression with a constant and ``lags`` lagged differences.

    ``start`` (>= lags) fixes the first usable difference so that regressions
    with different lag counts share one sample, as AIC comparison requires.
    Returns (t-statistic on the lagged level, observations, residual SS).
    """
    first = lags if start is None else start
    diff = np.diff(series)
    rows = len(diff) - first
    if rows <= lags + 3:
        raise ValueError("Not enough observations for the ADF regression.")
    y = diff[first:]
    columns = [series[first:-1]]
    if constant:
        columns.insert(0, np.ones(rows))
    level_index = 1 if constant else 0
    for lag in range(1, lags + 1):
        columns.append(diff[first - lag:len(diff) - lag])
    x = np.column_stack(columns)
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError("Singular ADF regression (constant or degenerate series).")
    residuals = y - x @ coefficients
    dof = rows - x.shape[1]
    sigma2 = float(residuals @ residuals) / dof
    covariance = sigma2 * np.linalg.inv(x.T @ x)
    standard_error = math.sqrt(covariance[level_index, level_index])
    if standard_error == 0:
        raise ValueError("Zero standard error in ADF regression.")
    return (
        float(coefficients[level_index] / standard_error),
        rows,
        float(residuals @ residuals),
    )


def adf_test(
    series: Sequence[float],
    *,
    max_lags: Optional[int] = None,
    critical_table: Optional[dict[float, tuple[float, ...]]] = None,
    constant: bool = True,
) -> UnitRootTest:
    """Augmented Dickey-Fuller test, lag length chosen by AIC.

    ``critical_table`` defaults to the plain ADF table; pass the Engle-Granger
    table when testing cointegration residuals (their distribution differs).
    Matches ``statsmodels.tsa.stattools.adfuller(autolag="AIC")``.
    """
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or len(values) < 20 or not np.all(np.isfinite(values)):
        raise ValueError("ADF needs at least 20 finite observations.")
    if max_lags is None:
        # Schwert's rule of thumb.
        max_lags = int(12 * (len(values) / 100.0) ** 0.25)
    max_lags = max(0, min(max_lags, len(values) // 4))

    best_lags: Optional[int] = None
    best_aic = math.inf
    for lags in range(max_lags + 1):
        try:
            _, rows, ssr = _adf_statistic(
                values, lags, start=max_lags, constant=constant
            )
        except ValueError:
            continue
        aic = rows * math.log(max(ssr / rows, 1e-300)) + 2 * (lags + 1 + int(constant))
        if aic < best_aic:
            best_aic, best_lags = aic, lags
    if best_lags is None:
        raise ValueError("ADF regression could not be estimated.")

    # Re-estimate the chosen specification on its full available sample.
    lags = best_lags
    statistic, rows, _ = _adf_statistic(values, lags, constant=constant)
    table = critical_table or _ADF_CRITICAL_COEFFICIENTS
    return UnitRootTest(
        statistic=statistic,
        lags=lags,
        observations=rows,
        critical_values={
            level: _critical_value(coefficients, rows)
            for level, coefficients in table.items()
        },
    )


@dataclass(frozen=True)
class CointegrationResult:
    alpha: float
    beta: float
    residuals: np.ndarray
    test: UnitRootTest
    half_life: Optional[float]

    def is_cointegrated(self, significance: float = 0.05) -> bool:
        return self.test.rejects_unit_root(significance)


def engle_granger(
    dependent: Sequence[float], independent: Sequence[float]
) -> CointegrationResult:
    """Two-step Engle-Granger: OLS hedge ratio, then ADF on the residuals."""
    y = np.asarray(dependent, dtype=float)
    x = np.asarray(independent, dtype=float)
    if y.shape != x.shape or len(y) < 30:
        raise ValueError("Engle-Granger needs two aligned series of 30+ points.")
    if np.ptp(x) == 0:
        raise ValueError("Independent series is constant.")
    design = np.column_stack([np.ones(len(x)), x])
    (alpha, beta), *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - (alpha + beta * x)
    # OLS residuals already have zero mean, so the ADF step omits the constant
    # (as statsmodels.coint does); the EG critical values account for it.
    test = adf_test(
        residuals,
        critical_table=_ENGLE_GRANGER_CRITICAL_COEFFICIENTS,
        constant=False,
    )
    return CointegrationResult(
        alpha=float(alpha),
        beta=float(beta),
        residuals=residuals,
        test=test,
        half_life=half_life(residuals),
    )


def half_life(series: Sequence[float]) -> Optional[float]:
    """Mean-reversion half-life in observations from an AR(1) fit.

    Returns ``None`` when the series does not mean-revert (lambda >= 0).
    """
    values = np.asarray(series, dtype=float)
    if len(values) < 3:
        return None
    lagged = values[:-1]
    delta = np.diff(values)
    design = np.column_stack([np.ones(len(lagged)), lagged])
    (_, slope), *_ = np.linalg.lstsq(design, delta, rcond=None)
    # phi = 1 + slope must lie in (0, 1): phi >= 1 is a unit root or explosive,
    # phi <= 0 oscillates and has no half-life.
    if not -1.0 < slope < -1e-12:
        return None
    return float(-math.log(2) / math.log(1 + slope))


def one_sample_t_test(values: Sequence[float]) -> tuple[float, float]:
    """Two-sided t-test of mean == 0. Returns (t_statistic, p_value).

    A zero-variance sample with a non-zero mean is treated as decisive
    (p = 0); a zero-variance sample at zero is uninformative (p = 1).
    """
    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return 0.0, 1.0
    if float(np.std(data, ddof=1)) == 0.0:
        mean = float(np.mean(data))
        if mean == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean), 0.0
    result = scipy_stats.ttest_1samp(data, 0.0)
    return float(result.statistic), float(result.pvalue)


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (q-values), in input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda index: p_values[index])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        index = order[rank - 1]
        running_min = min(running_min, p_values[index] * m / rank)
        adjusted[index] = min(running_min, 1.0)
    return adjusted


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return 0.0, 1.0
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / trials + z**2 / (4 * trials**2)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 7,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for ``statistic``."""
    data = np.asarray(values, dtype=float)
    if len(data) == 0:
        return math.nan, math.nan
    if len(data) == 1:
        point = float(statistic(data))
        return point, point
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(data), size=(resamples, len(data)))
    estimates = np.array([statistic(data[row]) for row in samples])
    tail = (1 - confidence) / 2
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1 - tail))


def skill_score(model_score: float, reference_score: float) -> Optional[float]:
    """1 - model/reference for loss scores (Brier). >0 means better than reference."""
    if reference_score <= 0:
        return None
    return 1.0 - model_score / reference_score


def deflated_min_sample(sharpe_per_trade: float, z: float = 1.96) -> Optional[int]:
    """Trades needed for a per-trade Sharpe to be distinguishable from zero."""
    if sharpe_per_trade <= 0:
        return None
    return int(math.ceil((z / sharpe_per_trade) ** 2))
