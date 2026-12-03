import math
from datetime import date, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.api import main as api_main
from app.quant.risk_metrics import (
    _t_standardized_es,
    _t_standardized_quantile,
    hill_estimator,
    kupiec_pof,
    next_day_risk,
    performance,
    probabilistic_sharpe,
    prop_monte_carlo,
    tail_summary,
    var_backtest,
)
from app.quant.volatility_forecast import Session
from app.storage import db


def test_tail_summary_detects_fat_tails():
    rng = np.random.default_rng(0)
    normal = tail_summary(rng.normal(0, 0.01, 5000))
    fat = tail_summary(stats.t.rvs(3, size=5000, random_state=1) * 0.01)
    assert abs(normal.excess_kurtosis) < 0.3
    assert fat.excess_kurtosis > 3
    assert fat.student_t_df == pytest.approx(3, abs=0.8)
    assert fat.beyond_3sd_observed > fat.beyond_3sd_normal_expected


def test_hill_estimator_recovers_pareto_index():
    rng = np.random.default_rng(2)
    losses = rng.pareto(3.0, 20000) + 1  # tail index 3
    assert hill_estimator(losses, 0.02) == pytest.approx(3.0, abs=0.4)


def test_kupiec_pof():
    assert kupiec_pof(10, 1000, 0.01) == pytest.approx(1.0)  # exactly the expected rate
    assert kupiec_pof(30, 1000, 0.01) < 0.001  # three times too many exceptions
    assert kupiec_pof(0, 1000, 0.01) < 0.01


def test_standardized_t_quantile_and_es():
    # Large df converges to the normal.
    assert _t_standardized_quantile(1000, 0.01) == pytest.approx(stats.norm.ppf(0.01), abs=0.01)
    normal_es = -stats.norm.pdf(stats.norm.ppf(0.01)) / 0.01
    assert _t_standardized_es(1000, 0.01) == pytest.approx(normal_es, abs=0.02)
    # Fatter tails: the 1% ES is further out than the normal one.
    assert _t_standardized_es(4, 0.01) < normal_es


def _sessions(n=700, seed=3):
    """GARCH-like returns with fat tails and a matching realized variance."""
    rng = np.random.default_rng(seed)
    variance, out = 1e-4, []
    for i in range(n):
        shock = stats.t.rvs(4, random_state=rng) / math.sqrt(2)
        ret = math.sqrt(variance) * shock
        out.append(Session(day=date(2020, 1, 1) + timedelta(days=i), close=5000.0, ret=ret,
                           rv=variance * rng.uniform(0.7, 1.3), high=5010, low=4990))
        variance = 2e-6 + 0.1 * ret**2 + 0.88 * variance
    return out


def test_var_backtest_scores_models_out_of_sample():
    results = var_backtest(_sessions())
    models = {(r.model, r.alpha) for r in results}
    assert ("HAR-RV + t de Student", 0.01) in models and ("Normal", 0.05) in models
    for result in results:
        assert result.observations == 700 - 250
        assert 0 <= result.kupiec_p <= 1
    risk = next_day_risk(_sessions())
    assert risk[0].alpha == 0.01 and risk[0].var_points > risk[1].var_points > 0
    assert risk[0].es_points > risk[0].var_points


def test_performance_metrics_and_psr():
    values = [100, -50, 100, -50, 100, -50]
    perf = performance(values)
    assert perf.total == 150 and perf.hit_rate == 0.5
    assert perf.max_drawdown == 50
    assert perf.profit_factor == pytest.approx(2.0)
    rng = np.random.default_rng(4)
    assert probabilistic_sharpe(rng.normal(0.5, 1, 500)) > 0.99
    assert probabilistic_sharpe(rng.normal(-0.5, 1, 500)) < 0.01


def test_prop_monte_carlo_bounds():
    winning = prop_monte_carlo([100.0] * 10, drawdown_limit=500, profit_target=1000, max_trades=50)
    assert winning.pass_probability == 1.0 and winning.median_trades_to_pass == 10
    losing = prop_monte_carlo([-100.0] * 10, drawdown_limit=500, profit_target=1000, max_trades=50)
    assert losing.fail_probability == 1.0 and losing.median_trades_to_fail == 5
    coin = prop_monte_carlo([100.0, -100.0], drawdown_limit=1000, profit_target=1000, max_trades=2000, trailing=False)
    # Symmetric random walk between +1000 and -1000: about 50/50.
    assert coin.pass_probability == pytest.approx(0.5, abs=0.03)
    assert "Solo 2 operaciones" in coin.warnings[0]


def test_prop_risk_endpoint(tmp_path, monkeypatch):
    from app.quant.trade_journal import save_trades

    monkeypatch.setattr(db, "SQLITE_DB_PATH", tmp_path / "app.db")
    items = [
        {"accountId": "A", "openTime": f"2026-12-0{i % 9 + 1}T14:3{i % 10}:00Z",
         "closeTime": f"2026-12-0{i % 9 + 1}T14:4{i % 10}:00Z", "openPrice": 7000, "closePrice": 7004,
         "openVolume": 1, "pnl": 20.0 if i % 2 else -15.0, "ticksPnL": 16 if i % 2 else -12}
        for i in range(10)
    ]
    save_trades(items)
    data = TestClient(api_main.app).get("/api/journal/prop-risk?drawdown_limit=500&profit_target=300").json()
    assert data["trades"] == 10
    assert 0 <= data["simulation"]["pass_probability"] <= 1
    assert data["performance"]["total"] == pytest.approx(25.0)
