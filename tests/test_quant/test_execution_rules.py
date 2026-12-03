from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.quant.execution_rules import Bar, Rule, manage_path, random_entry_control, simulate_rule
from app.quant.trade_journal import JournalTrade

T0 = datetime(2026, 11, 20, 15, 0, tzinfo=timezone.utc)
BE6 = Rule("R1", "be", breakeven_trigger=6.0)
STOP10 = Rule("R2", "stop", stop=10.0)


def _path(points, entry=7000.0, spread=0.5):
    """1m bars whose closes are entry + points (high/low +-spread)."""
    bars, previous = [], entry
    for i, p in enumerate(points):
        close = entry + p
        bars.append(Bar(T0 + timedelta(minutes=i + 1), previous, max(previous, close) + spread,
                        min(previous, close) - spread, close))
        previous = close
    return bars


def test_breakeven_saves_a_loser_and_kills_a_pullback_winner():
    loser = _path([3, 7, 2, -5, -15])  # +7 then collapses
    assert manage_path(1, 7000.0, loser, BE6, optimistic=False) == pytest.approx(7000.0 - 0.25)
    winner = _path([3, 7, 1, -0.2, 10, 40])  # +7, back to entry, then runs
    assert manage_path(1, 7000.0, winner, BE6, optimistic=False) == pytest.approx(7000.0 - 0.25)
    no_trigger = _path([2, 3, -4, 5])  # never reaches +6
    assert manage_path(1, 7000.0, no_trigger, BE6, optimistic=False) is None


def test_fixed_stop_and_short_side():
    down = _path([-3, -8, -12])
    assert manage_path(1, 7000.0, down, STOP10, optimistic=False) == pytest.approx(7000.0 - 10.25)
    # Short: adverse is up.
    assert manage_path(-1, 7000.0, _path([3, 8, 12]), STOP10, optimistic=True) == pytest.approx(7000.0 + 10.25)


def test_intrabar_ambiguity_gives_two_bounds():
    # One bar reaches +7 and -12: worst case stopped at -10, best case break-even first then out at entry.
    bar = [Bar(T0 + timedelta(minutes=1), 7000.0, 7007.0, 6988.0, 6995.0)]
    both = Rule("R3", "be+stop", breakeven_trigger=6.0, stop=10.0)
    assert manage_path(1, 7000.0, bar, both, optimistic=False) == pytest.approx(7000.0 - 10.25)
    assert manage_path(1, 7000.0, bar, both, optimistic=True) == pytest.approx(7000.0 - 0.25)


def _trade(side, pnl, minutes, price=7000.0):
    return JournalTrade("A", T0, T0 + timedelta(minutes=minutes), price, price, 1, side, pnl, pnl / 1.25,
                        instrument="MES", root="ES", duration_seconds=minutes * 60)


def test_simulate_rule_bounds_and_no_chase():
    bars = [Bar(T0 - timedelta(minutes=40 - i), 7100.0 - 2 * i, 7101.0 - 2 * i, 7099.0 - 2 * i, 7099.0 - 2 * i)
            for i in range(40)]  # a falling market before the entry
    bars += _path([3, 7, 2, -5, -15])
    minutes = {"ES": bars}
    loser = _trade("long", -75.0, 7)
    pessimistic, optimistic, changed, taken = simulate_rule([loser], BE6, minutes)
    assert changed == 1 and taken == 1
    assert pessimistic[0] <= optimistic[0]
    assert optimistic[0] == pytest.approx(-0.25 / 0.25 * 1.25)  # out at entry minus one tick on MES
    # No-chase skips a short entered after the fall, keeps a long.
    short = _trade("short", 50.0, 7)
    pes, _, skipped, kept = simulate_rule([short, loser], Rule("R5", "no chase", no_chase=True), minutes)
    assert pes[0] == 0.0 and skipped == 1 and kept == 1


def test_random_control_is_near_zero_for_a_stop_on_a_random_walk():
    rng = np.random.default_rng(0)
    closes = 7000 + np.cumsum(rng.normal(0, 1.0, 20000))
    start = datetime(2026, 10, 1, 13, 30, tzinfo=timezone.utc)
    bars, previous = [], closes[0]
    for i, close in enumerate(closes):
        bars.append(Bar(start + timedelta(minutes=i), previous, max(previous, close) + 0.25,
                        min(previous, close) - 0.25, close))
        previous = close
    # Make every bar fall inside the 09:30-11:30 window used by the control.
    bars = [Bar(datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc) + timedelta(days=i // 120, minutes=i % 120),
                b.open, b.high, b.low, b.close) for i, b in enumerate(bars)]
    change = random_entry_control(bars, STOP10, [10, 20, 30], samples=2000)
    assert abs(change) < 0.5  # a stop does not create or destroy edge on a driftless walk
