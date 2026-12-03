"""Reference values were produced with statsmodels 0.15 on the same seeded data
(adfuller autolag="AIC", coint trend="c", multipletests fdr_bh)."""

import math

import numpy as np
import pytest

from app.quant.stats import (
    adf_test,
    benjamini_hochberg,
    bootstrap_ci,
    engle_granger,
    half_life,
    one_sample_t_test,
    skill_score,
    wilson_interval,
)


def _seeded_series():
    rng = np.random.default_rng(1)
    # Draw order matters: it reproduces the statsmodels reference run exactly.
    random_walk = np.cumsum(rng.normal(size=400))
    white = rng.normal(size=300)
    ar = [0.0]
    for _ in range(399):
        ar.append(0.9 * ar[-1] + rng.normal())
    es = np.cumsum(rng.normal(0, 0.001, 400)) + np.log(6000)
    noise = [0.0]
    for _ in range(399):
        noise.append(0.7 * noise[-1] + rng.normal(0, 0.0005))
    nq = 0.3 + 1.1 * es + np.array(noise)
    independent = np.cumsum(rng.normal(0, 0.001, 400))
    return random_walk, np.array(ar), white, es, nq, independent


def test_adf_matches_statsmodels():
    random_walk, ar, white, *_ = _seeded_series()
    for series, statistic, lags, critical in (
        (random_walk, -0.9238, 2, -2.8688),
        (ar, -4.7585, 0, -2.8688),
        (white, -15.7979, 0, -2.8713),
    ):
        result = adf_test(series)
        assert result.statistic == pytest.approx(statistic, abs=1e-4)
        assert result.lags == lags
        assert result.critical_values[0.05] == pytest.approx(critical, abs=1e-4)
    assert not adf_test(random_walk).rejects_unit_root()
    assert adf_test(ar).rejects_unit_root()


def test_engle_granger_matches_statsmodels_and_detects_independence():
    *_, es, nq, independent = _seeded_series()
    fit = engle_granger(nq, es)
    assert fit.beta == pytest.approx(1.1044, abs=1e-4)
    assert fit.test.statistic == pytest.approx(-7.7659, abs=1e-4)
    assert fit.test.critical_values[0.05] == pytest.approx(-3.3515, abs=1e-4)
    assert fit.is_cointegrated()
    assert fit.half_life == pytest.approx(2.33, abs=0.01)

    unrelated = engle_granger(independent, es)
    assert unrelated.test.statistic == pytest.approx(-1.6144, abs=1e-4)
    assert not unrelated.is_cointegrated()


def test_half_life_of_ar1_and_random_walk():
    rng = np.random.default_rng(3)
    phi = 0.8
    series = [0.0]
    for _ in range(5000):
        series.append(phi * series[-1] + rng.normal())
    expected = -math.log(2) / math.log(phi)
    assert half_life(series) == pytest.approx(expected, rel=0.1)
    assert half_life(np.arange(100, dtype=float)) is None


def test_benjamini_hochberg_matches_statsmodels():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    expected = [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.1057, 0.216, 0.216, 0.216]
    assert benjamini_hochberg(p) == pytest.approx(expected, abs=1e-4)
    assert benjamini_hochberg([]) == []


def test_t_test_handles_degenerate_samples():
    assert one_sample_t_test([0.001] * 9) == (math.inf, 0.0)
    assert one_sample_t_test([0.0] * 9) == (0.0, 1.0)
    assert one_sample_t_test([1.0]) == (0.0, 1.0)
    statistic, p_value = one_sample_t_test([1.0, -1.0, 1.0, -1.0])
    assert statistic == pytest.approx(0.0)
    assert p_value == pytest.approx(1.0)


def test_intervals_and_skill_score():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)

    ci_low, ci_high = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], seed=1)
    assert ci_low < 3.0 < ci_high
    assert bootstrap_ci([2.5]) == (2.5, 2.5)

    assert skill_score(0.5, 2 / 3) == pytest.approx(0.25)
    assert skill_score(0.5, 0.0) is None
