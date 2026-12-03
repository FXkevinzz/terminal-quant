from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.event_study import (
    Bars,
    Event,
    TradeOutcome,
    evaluate_family,
    holdout_check,
    prior_extreme_breaks,
    trade_outcome,
)
from app.quant.strategy_backtest import CostModel
from app.quant.volatility_forecast import session_day

FREE = CostModel(slippage_ticks_per_side=0, commission_usd_per_side=0)


def _bars(closes, start=datetime(2026, 1, 5, 23, 0, tzinfo=timezone.utc), symbol="NQ"):
    """15m bars; every 92 bars (23 h) the 1-hour Globex break is skipped."""
    closes = np.asarray(closes, dtype=float)
    times = np.array([
        (start + timedelta(minutes=15 * i) + timedelta(hours=i // 92)).timestamp() for i in range(len(closes))
    ])
    opens = np.concatenate([[closes[0]], closes[:-1]])
    opens[::92] = closes[::92]  # a new session can open with a gap
    bars = Bars(symbol, times, opens, np.maximum(opens, closes) + 0.5, np.minimum(opens, closes) - 0.5, closes)
    bars.days = [session_day(datetime.fromtimestamp(t, timezone.utc)) for t in times]
    return bars


def test_first_close_below_prior_low_is_the_event():
    # Session 1 (92 bars around 1000, low 999.5) then session 2 opening above, breaking down later.
    first = [1000.0] * 92
    second = [1001.0, 1000.5, 1000.0, 998.0, 997.0, 990.0] + [990.0] * 86
    bars = _bars(first + second)
    events = prior_extreme_breaks(bars)
    lows = [event for event in events if event.side == "low"]
    assert len(lows) == 1
    assert lows[0].index == 92 + 3  # first close below 999.5 * (1 - 0.0002)
    assert lows[0].direction == -1
    assert lows[0].context["prior_trend"] == "a favor"  # it was already falling


def test_no_event_when_the_session_opens_beyond_the_level():
    first = [1000.0] * 92
    second = [990.0] * 92  # opens below the prior low: not a "break"
    events = prior_extreme_breaks(_bars(first + second))
    assert not [event for event in events if event.side == "low"]


def test_trade_outcome_uses_next_open_and_costs():
    bars = _bars([100.0, 100.0, 101.0, 102.0, 103.0, 104.0])
    event = Event("NQ", 1, 1, "high", date(2026, 1, 6), {})
    # Entry at bar 2 open (= bar 1 close 100), exit at bar 1 + 4 = bar 5 close (104): +400 bps.
    assert trade_outcome(bars, event, 4, FREE) == pytest.approx(400.0)
    assert trade_outcome(bars, event, 4) < 400.0  # costs reduce it
    assert trade_outcome(bars, event, 10, FREE) is None  # beyond the data


def _outcomes(values, day, symbol="NQ", side="low", context=None):
    return [TradeOutcome(Event(symbol, i, -1, side, day, context or {"session_segment": "RTH"}), 4, v)
            for i, v in enumerate(values)]


def test_family_statistics_and_locked_holdout():
    rng = np.random.default_rng(0)
    winner = _outcomes(rng.normal(8, 10, 120), date(2026, 1, 10))  # strong edge in development
    noise = _outcomes(rng.normal(0, 10, 120), date(2026, 1, 10), side="high")
    holdout = _outcomes(rng.normal(8, 10, 80), date(2026, 7, 1))  # same edge after the split
    cells = evaluate_family("HX", winner + noise + holdout, [None, "session_segment"])
    development = {(c.side, c.condition): c for c in cells if c.period == "desarrollo"}
    assert development[("low", "todas")].passes
    assert not development[("high", "todas")].passes
    checks = holdout_check(cells)
    assert {c.side for c in checks} == {"low"}  # the failed cell's holdout is never checked
    assert all(c.passes for c in checks)


def test_research_endpoint_hides_holdout_of_failed_hypotheses(monkeypatch):
    from app.quant.event_study import HypothesisReport

    failing = evaluate_family("H1", _outcomes([1.0, -2.0, 0.5, -1.0] * 20, date(2026, 1, 10))
                              + _outcomes([5.0, -5.0] * 20, date(2026, 7, 1)), [None])
    report = HypothesisReport("H1", 1, [], holdout_check(failing), failing, {"NQ": 80})
    monkeypatch.setattr(api_main, "_cached_research", lambda _key: {"H1": report})
    data = TestClient(api_main.app).get("/api/research/hypotheses").json()
    assert data["registry"]["hypotheses"][0]["id"] == "H1"
    h1 = data["results"]["H1"]
    assert all(cell["period"] == "desarrollo" for cell in h1["development"])
    assert h1["holdout_checks"] == []
