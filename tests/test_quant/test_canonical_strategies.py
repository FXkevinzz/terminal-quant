import math
from datetime import datetime, timezone

import numpy as np
import pytest

from app.quant.canonical_strategies import (
    Series,
    _band_positions,
    breakout_positions,
    cost_points,
    deflated_sharpe,
    evaluate_h7,
    momentum_positions,
    newey_west_mean,
    pairs_pnl,
    position_pnl,
    rolling_max_prior,
    trend_positions,
)

START = datetime(2024, 9, 2, 0, 0, tzinfo=timezone.utc).timestamp()


def _series(symbol, close, seed=0):
    rng = np.random.default_rng(seed)
    times = START + 900 * np.arange(len(close))
    spread = np.abs(rng.normal(0, 0.5, len(close))) + 0.25
    return Series(symbol, times, close, close + spread, close - spread)


def _random_walk(n, seed, start=6000.0, vol=3.0):
    rng = np.random.default_rng(seed)
    return start + np.cumsum(rng.normal(0, vol, n))


def test_prior_window_excludes_the_current_bar():
    x = np.array([1.0, 2, 3, 10, 4])
    assert np.isnan(rolling_max_prior(x, 3)[2])
    assert rolling_max_prior(x, 3)[3] == 3  # bar 3 itself (10) is not included
    assert rolling_max_prior(x, 3)[4] == 10


def test_breakout_needs_a_close_beyond_the_prior_extreme():
    close = np.array([100.0] * 25 + [105.0, 104.0])
    pos = breakout_positions(close, close + 1, close - 1, n=20)
    assert pos[24] == 0 and pos[25] == 1 and pos[26] == 1  # held until the opposite signal


def test_band_enters_on_extreme_and_exits_at_zero():
    z = np.array([np.nan, 0.5, 2.1, 1.0, -0.1, -2.5, -0.3, 0.2])
    assert list(_band_positions(z, 2.0)) == [0, 0, -1, -1, 0, 1, 1, 0]


def test_reversal_pays_two_contracts_and_pnl_is_lagged():
    close = np.array([100.0, 101.0, 102.0, 101.0])
    pos = np.array([1.0, 1.0, -1.0, -1.0])
    days = np.array(["d"] * 4, dtype=object)
    pnl = position_pnl(pos, close, days, side_cost_points=0.5)
    assert pnl.changes == 3  # open 1, reverse 2
    assert pnl.gross_bps[1] == pytest.approx(1 / 100 * 1e4)  # pos[0] earns bar 1
    assert pnl.gross_bps[3] == pytest.approx(-1 * (101 / 102 - 1) * 1e4)
    assert pnl.cost_bps[2] == pytest.approx(2 * 0.5 / 102 * 1e4)


def test_trend_and_momentum_follow_a_steady_rise():
    close = np.linspace(100, 200, 120)
    assert trend_positions(close)[60:].min() == 1
    assert momentum_positions(close)[30:].min() == 1 and momentum_positions(close)[:21].max() == 0


def test_costs_per_side_in_points():
    assert cost_points("ES") == pytest.approx(0.25 + 2.25 / 50)
    assert cost_points("NQ") == pytest.approx(0.25 + 2.25 / 20)


def test_newey_west_matches_plain_t_on_iid_noise():
    values = np.random.default_rng(1).normal(0.2, 1, 4000)
    t, p = newey_west_mean(values, lag=0)
    assert t == pytest.approx(values.mean() / values.std(ddof=0) * math.sqrt(len(values)), rel=1e-6)
    assert p < 1e-6


def test_deflated_sharpe_penalizes_many_trials():
    values = np.random.default_rng(2).normal(0.05, 1, 500)
    alone = deflated_sharpe(values, [0.05])
    crowded = deflated_sharpe(values, list(np.random.default_rng(3).normal(0, 0.08, 50)))
    assert crowded < alone


def test_random_walks_pass_nothing_and_holdout_stays_locked():
    n = 75_000  # ~2.1 years of 15-min bars
    es = _series("ES", _random_walk(n, 10), 1)
    nq = _series("NQ", _random_walk(n, 11, start=21000.0, vol=12.0), 2)
    report = evaluate_h7(es, nq)
    assert len(report.cells) == 9
    assert not any(cell.passed_development for cell in report.cells)
    assert all(cell.holdout is None for cell in report.cells)
    # Costs are paid: the noise strategies lose net of costs on average.
    assert np.mean([cell.development.mean_net_bps for cell in report.cells]) < 0


def test_pairs_earns_gross_on_a_mean_reverting_spread():
    rng = np.random.default_rng(5)
    n = 6000
    common = np.cumsum(rng.normal(0, 0.0008, n))
    noise = np.zeros(n)
    for t in range(1, n):  # OU spread
        noise[t] = 0.97 * noise[t - 1] + rng.normal(0, 0.0006)
    es = _series("ES", 6000 * np.exp(common + noise), 1)
    nq = _series("NQ", 21000 * np.exp(common), 2)
    pnl = pairs_pnl(es, nq)
    assert pnl.gross_bps.sum() > 0


def test_endpoints_respond_without_data():
    from fastapi.testclient import TestClient

    from app.api import main as api_main

    client = TestClient(api_main.app)
    h7 = client.get("/api/studies/canonical-strategies").json()
    assert h7["cells"] == [] and h7["notes"]
    mm = client.get("/api/studies/market-making").json()
    assert mm["fill_model"] is None and mm["notes"]


def test_market_making_fill_rules_bound_each_other():
    from app.quant.market_making import fit_fill_intensity, simulate

    rng = np.random.default_rng(7)
    n = 4000
    close = np.round((6000 + np.cumsum(rng.normal(0, 1.0, n))) / 0.25) * 0.25
    high = close + np.abs(rng.normal(0, 0.6, n))
    low = close - np.abs(rng.normal(0, 0.6, n))
    times = START + 60 * np.arange(n)
    model = fit_fill_intensity(close, high, low)
    assert model.k > 0 and model.intensities[0] > model.intensities[-1]
    touch = simulate(times, close, high, low, 0.05, model.k, through_ticks=0)
    through = simulate(times, close, high, low, 0.05, model.k, through_ticks=1)
    assert touch.fills >= through.fills > 0
    assert touch.max_abs_inventory <= 5
