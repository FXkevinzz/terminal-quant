from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.quant.volatility_forecast import (
    GarchModel,
    HarModel,
    Session,
    build_sessions,
    diebold_mariano,
    ewma_forecast,
    qlike,
    session_day,
    volatility_report,
)


def test_session_day_follows_globex_open():
    # 17:00 NY (22:00 UTC in December) belongs to that day; 18:00 NY opens the next one.
    assert session_day(datetime(2026, 12, 1, 21, 45, tzinfo=timezone.utc)).isoformat() == "2026-12-01"
    assert session_day(datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)).isoformat() == "2026-12-02"


def test_build_sessions_realized_variance():
    start = datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)  # 18:00 NY
    times, closes = [], []
    price = 100.0
    for i in range(2 * 92):  # two sessions of 23h of 15-minute bars
        moment = start + timedelta(minutes=15 * i) + (timedelta(hours=1) if i >= 92 else timedelta(0))
        times.append(moment.timestamp())
        price *= 1.001 if i % 2 else 0.999
        closes.append(price)
    sessions = build_sessions(times, closes, [c + 0.1 for c in closes], [c - 0.1 for c in closes])
    assert len(sessions) == 2
    # First session has no previous close: 91 intraday returns.
    assert sessions[0].rv == pytest.approx(np.sum(np.diff(np.log(closes[:92])) ** 2))
    # Second session includes the return across the session break.
    assert sessions[1].rv == pytest.approx(np.sum(np.diff(np.log(closes[91:184])) ** 2))


def test_garch_recovers_simulated_parameters():
    rng = np.random.default_rng(0)
    omega, alpha, beta = 2e-6, 0.08, 0.9
    n = 6000
    returns = np.empty(n)
    variance = omega / (1 - alpha - beta)
    for t in range(n):
        returns[t] = rng.normal(0, np.sqrt(variance))
        variance = omega + alpha * returns[t] ** 2 + beta * variance
    model = GarchModel.fit(returns)
    assert model.alpha == pytest.approx(alpha, abs=0.03)
    assert model.beta == pytest.approx(beta, abs=0.04)
    assert model.predict() > 0


def test_har_recovers_persistence_and_beats_ewma_on_har_data():
    rng = np.random.default_rng(1)
    n = 1500
    log_rv = np.zeros(n)
    for t in range(22, n):
        log_rv[t] = (-1.0 + 0.4 * log_rv[t - 1] + 0.3 * log_rv[t - 5:t].mean()
                     + 0.2 * log_rv[t - 22:t].mean() + rng.normal(0, 0.3))
    rv = np.exp(log_rv - 9)
    model = HarModel.fit(rv[:1200])
    assert model.coef[1] == pytest.approx(0.4, abs=0.1)
    assert sum(model.coef[1:]) == pytest.approx(0.9, abs=0.1)

    sessions = [Session(day=datetime(2020, 1, 1).date() + timedelta(days=i), close=100.0,
                        ret=float(rng.normal(0, np.sqrt(v))), rv=float(v), high=101, low=99)
                for i, v in enumerate(rv)]
    report = volatility_report("ES", sessions)
    scores = {score.model: score for score in report.scores}
    assert scores["HAR-RV"].qlike < scores["EWMA"].qlike
    assert scores["HAR-RV"].dm_p_value < 0.05
    assert report.forecast_model == "HAR-RV"
    assert report.next_sigma_points > 0 and report.regime in ("baja", "normal", "alta")


def test_losses_and_tests():
    assert qlike(np.array([2.0]), np.array([2.0]))[0] == pytest.approx(0.0)
    assert qlike(np.array([1.0]), np.array([2.0]))[0] > 0
    better = np.full(200, 0.1) + np.random.default_rng(2).normal(0, 0.01, 200)
    worse = np.full(200, 0.2) + np.random.default_rng(3).normal(0, 0.01, 200)
    statistic, p_value = diebold_mariano(better, worse)
    assert statistic < 0 and p_value < 0.001
    assert ewma_forecast(np.array([1.0, 1.0, 1.0])) == pytest.approx(1.0)


def test_report_warns_with_too_few_sessions():
    sessions = [Session(day=datetime(2020, 1, 1).date() + timedelta(days=i), close=100, ret=0.0, rv=1e-4, high=101, low=99)
                for i in range(50)]
    report = volatility_report("ES", sessions)
    assert report.oos_sessions == 0
    assert "hacen falta" in report.warnings[0]
