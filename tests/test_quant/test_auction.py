from datetime import date, datetime, timedelta

import pytest

from app.quant.auction import (
    NEW_YORK,
    Auction,
    Bar,
    Signal,
    build_auction,
    cost_points,
    find_signals,
    simulate,
    value_area,
    volume_profile,
)

DAY = date(2026, 12, 2)


def _bars(spec, start=(9, 30), minutes=15):
    """spec: list of (open, high, low, close[, volume])."""
    t0 = datetime(DAY.year, DAY.month, DAY.day, *start, tzinfo=NEW_YORK)
    out = []
    for i, row in enumerate(spec):
        o, h, low, c = row[:4]
        v = row[4] if len(row) > 4 else 1000
        out.append(Bar(t0 + timedelta(minutes=minutes * i), o, h, low, c, v))
    return out


def _prior(val=100.0, poc=105.0, vah=110.0):
    return Auction(date(2026, 12, 1), 105, 115, 95, 105, poc, vah, val, 112, 98, 1e5)


def test_value_area_holds_70_percent_around_the_poc():
    profile = {100.0: 10, 101.0: 50, 102.0: 100, 103.0: 40, 104.0: 5}
    poc, val, vah = value_area(profile)
    assert poc == 102.0 and (val, vah) == (101.0, 102.0)  # 150 of 205 >= 70%: the larger neighbour (101) is enough


def test_profile_spreads_volume_over_the_range():
    profile = volume_profile(_bars([(100, 103, 100, 102, 400)]))
    assert profile == {100.0: 100, 101.0: 100, 102.0: 100, 103.0: 100}
    auction = build_auction(DAY, _bars([(100, 103, 100, 102, 400)] * 4 + [(102, 110, 102, 109, 10)]))
    assert auction.ib_high == 103 and auction.ib_low == 100 and auction.poc in (100.0, 101.0, 102.0, 103.0)


def test_a1_eighty_percent_rule_short_from_above_value():
    # Opens above VAH 110, then two closes inside value -> short toward VAL 100.
    bars = _bars([(113, 114, 111, 112), (112, 112.5, 108, 109), (109, 110, 106, 107), (107, 107.5, 104, 105), (105, 106, 99, 100)])
    signals = [s for s in find_signals(bars + bars[-1:] * 3, _prior(), 0.25) if s.setup == "A1_regla_80"]
    assert signals and signals[0].direction == -1 and signals[0].target == 100.0
    assert signals[0].stop == pytest.approx(114.25)  # session extreme + 1 tick
    trade = simulate(bars + bars[-1:] * 3, signals[0], "ES", DAY)
    assert trade.exit_reason == "objetivo" and trade.net_points == pytest.approx(107 - 100 - cost_points("ES"))


def test_stop_wins_when_stop_and_target_share_a_bar():
    bars = _bars([(100, 101, 99, 100), (100, 120, 80, 100), (100, 101, 99, 100)])
    trade = simulate(bars, Signal("X", 1, 0, stop=95, target=110), "ES", DAY)
    assert trade.exit_reason == "stop" and trade.net_points == pytest.approx(-5 - cost_points("ES"))


def test_ib_breakout_and_failed_breakout():
    ib = [(100, 104, 99, 102)] * 4  # IB 99-104, mid 101.5, range 5
    breakout = _bars(ib + [(102, 106, 101, 105.5), (105.5, 112, 105, 111)])
    a3 = [s for s in find_signals(breakout, _prior(val=50, poc=55, vah=60), 0.25) if s.setup == "A3_ruptura_IB"]
    assert a3[0].direction == 1 and a3[0].stop == 101.5 and a3[0].target == 109.0
    failed = _bars(ib + [(102, 105, 101, 103), (103, 103.5, 101, 101.2), (101.2, 102, 101, 101.5)])
    a4 = [s for s in find_signals(failed, _prior(val=50, poc=55, vah=60), 0.25) if s.setup == "A4_ruptura_fallida_IB"]
    assert a4[0].direction == -1 and a4[0].stop == 105.25 and a4[0].target == 101.5


def test_value_edge_rejection_only_after_the_ib():
    early = _bars([(108, 111, 107, 109)] + [(105, 106, 104, 105)] * 6)
    assert not [s for s in find_signals(early, _prior(), 0.25) if s.setup == "A2_rechazo_borde_valor"]
    late = _bars([(105, 106, 104, 105)] * 4 + [(108, 111, 107, 109), (109, 109.5, 104, 104.5), (104.5, 105, 103, 104)])
    a2 = [s for s in find_signals(late, _prior(), 0.25) if s.setup == "A2_rechazo_borde_valor"]
    assert a2[0].direction == -1 and a2[0].target == 105.0 and a2[0].stop == 111.25
