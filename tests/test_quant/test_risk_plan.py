from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant import execution_rules
from app.quant.execution_rules import FORWARD_MIN_TRADES, forward_check
from app.quant.risk_plan import (
    normalized_excursions,
    stop_for_probability,
    touch_probability,
)
from app.quant.trade_journal import JournalTrade


def _minutes(days=5, seed=0):
    """1-min random walk covering whole New York sessions (EST = UTC-5)."""
    rng = np.random.default_rng(seed)
    times = []
    for d in range(days):
        start = datetime(2026, 12, 1 + d, 9, 0, tzinfo=timezone(timedelta(hours=-5))).timestamp()
        times.extend(start + 60 * np.arange(8 * 60))
    times = np.array(times)
    close = 6000 + np.cumsum(rng.normal(0, 1.0, len(times)))
    high, low = close + 0.5, close - 0.5
    return times, high, low, close


def test_excursions_are_normalized_and_scale_with_sigma():
    times, high, low, close = _minutes()
    sigma = {date(2026, 12, 1 + d): 50.0 for d in range(5)}
    exc = normalized_excursions(times, high, low, close, sigma, horizon=10)
    assert len(exc) > 0 and (exc >= 0).all()
    # Same data, double sigma -> half the normalized excursion.
    exc2 = normalized_excursions(times, high, low, close, {k: 100.0 for k in sigma}, horizon=10)
    assert exc2 == pytest.approx(exc / 2)


def test_touch_probability_is_monotone_and_quantile_is_consistent():
    exc = np.random.default_rng(1).exponential(0.1, 5000)
    probs = [touch_probability(exc, stop, 50.0) for stop in (2, 5, 10, 20)]
    assert all(a >= b for a, b in zip(probs, probs[1:]))
    stop50 = stop_for_probability(exc, 0.5, 50.0)
    assert touch_probability(exc, stop50, 50.0) == pytest.approx(0.5, abs=0.01)
    # Higher forecast volatility -> the same stop is touched more often.
    assert touch_probability(exc, 5, 80.0) > touch_probability(exc, 5, 50.0)


def test_risk_plan_endpoint_without_data():
    data = TestClient(api_main.app).get("/api/risk/plan?symbol=ES").json()
    assert data["forecast_sigma_points"] is None and data["notes"]


def _trade(day: int) -> JournalTrade:
    opened = datetime(2026, 12, day, 15, 0, tzinfo=timezone.utc)
    return JournalTrade("a", opened, opened + timedelta(minutes=5), 7000, 7002, 1, "long", 100.0, 8, "ESZ6", "ES", 300)


def test_forward_check_waits_for_the_preregistered_sample(monkeypatch):
    assert forward_check([]).status == "recogiendo"
    old = JournalTrade("a", datetime(2026, 11, 3, tzinfo=timezone.utc), datetime(2026, 11, 3, 0, 5, tzinfo=timezone.utc),
                       7000, 7001, 1, "long", 50.0, 4, "ESZ6", "ES", 300)
    assert forward_check([old]).trades == 0  # before the forward start

    def fake_evaluate(trades, duckdb_path=None, rules=()):
        outcome = execution_rules.RuleOutcome(
            rule="R5", description="", trades=len(trades), taken=len(trades) - 2, changed=2,
            actual_total=100.0 * len(trades), pessimistic_total=120.0 * len(trades), optimistic_total=0.0,
            mean_change_pessimistic=20.0, change_ci_95=(1.0, 2.0), change_p_value=0.02,
        )
        return execution_rules.ExecutionReport(len(trades), 0.0, [outcome], [])

    monkeypatch.setattr(execution_rules, "evaluate_rules", fake_evaluate)
    few = forward_check([_trade(d) for d in range(1, 11)])
    assert few.status == "recogiendo" and few.skipped == 2
    many = forward_check([_trade(1 + d % 28) for d in range(FORWARD_MIN_TRADES)])
    assert many.status == "confirmada" and many.p_value_one_sided == pytest.approx(0.01)


def test_sessions_missing_counts_closed_weekdays_only():
    from app.quant.risk_plan import sessions_missing

    tuesday_morning = datetime(2026, 12, 1, 10, 25, tzinfo=timezone(timedelta(hours=-5)))
    assert sessions_missing(date(2026, 11, 27), tuesday_morning) == 1  # Monday 30-11 missing
    assert sessions_missing(date(2026, 11, 30), tuesday_morning) == 0  # Tuesday not closed yet
    tuesday_evening = tuesday_morning.replace(hour=17, minute=30)
    assert sessions_missing(date(2026, 11, 30), tuesday_evening) == 1
    monday_morning = datetime(2026, 11, 30, 9, 0, tzinfo=timezone(timedelta(hours=-5)))
    assert sessions_missing(date(2026, 11, 27), monday_morning) == 0  # weekend skipped


def test_the_session_still_trading_is_not_used():
    from app.quant.volatility_forecast import Session, complete_sessions

    days = [date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1)]
    sessions = [Session(d, 7000.0, 0.0, 1e-4, 7010.0, 6990.0) for d in days]
    est = timezone(timedelta(hours=-5))
    tuesday_morning = datetime(2026, 12, 1, 10, 30, tzinfo=est)
    assert [s.day for s in complete_sessions(sessions, tuesday_morning)] == days[:2]
    after_close = datetime(2026, 12, 1, 17, 15, tzinfo=est)  # daily break: Tuesday is complete
    assert [s.day for s in complete_sessions(sessions, after_close)] == days
    evening = datetime(2026, 12, 1, 19, 0, tzinfo=est)  # Wednesday's session is the one trading
    assert [s.day for s in complete_sessions(sessions, evening)] == days
