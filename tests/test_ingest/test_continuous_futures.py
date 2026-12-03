from datetime import date, datetime, timedelta, timezone

import pytest

from app.ingest.continuous_futures import (
    back_adjust,
    carry_points,
    roll_date,
    switch_time,
    third_friday,
)


def test_calendar_rules():
    assert third_friday(2026, 9) == date(2026, 9, 18)
    assert third_friday(2025, 12) == date(2025, 12, 19)
    assert roll_date(date(2026, 9, 18)) == date(2026, 9, 10)  # Thursday, 8 days before
    # Roll Thursday -> Globex reopens Sunday 18:00 New York (22:00 UTC in September).
    assert switch_time(date(2026, 9, 10)) == datetime(2026, 9, 13, 22, 0, tzinfo=timezone.utc)
    assert switch_time(date(2025, 12, 11)) == datetime(2025, 12, 14, 23, 0, tzinfo=timezone.utc)


def test_back_adjust_removes_only_the_carry_at_the_sunday_switch():
    # Friday 2026-09-11 afternoon to Monday, ES around 7000; switch Sunday 22:00 UTC.
    friday = datetime(2026, 9, 11, 19, 0, tzinfo=timezone.utc)
    old = [{"time": friday + timedelta(minutes=15 * i), "open": 7000.0, "high": 7001.0, "low": 6999.0, "close": 7000.0}
           for i in range(8)]
    sunday = datetime(2026, 9, 13, 22, 0, tzinfo=timezone.utc)
    carry = carry_points(7000.0, "ES", 91)
    weekend_move = -20.0
    new = [{"time": sunday + timedelta(minutes=15 * i), "open": 7000 + carry + weekend_move,
            "high": 7001 + carry + weekend_move, "low": 6999 + carry + weekend_move,
            "close": 7000 + carry + weekend_move} for i in range(8)]

    adjusted, rolls = back_adjust(old + new, "ES")

    assert len(rolls) == 1
    roll = rolls[0]
    assert roll.switch_at == sunday
    assert roll.carry == pytest.approx(carry)
    assert roll.residual == pytest.approx(weekend_move)
    # Newest contract unchanged; older bars shifted up by the carry only.
    assert adjusted[-1]["close"] == pytest.approx(new[-1]["close"])
    assert adjusted[0]["close"] == pytest.approx(7000.0 + carry)
    # The genuine weekend move survives the adjustment.
    assert adjusted[8]["open"] - adjusted[7]["close"] == pytest.approx(weekend_move)


def test_delayed_weekday_switch_is_detected():
    friday = datetime(2025, 9, 12, 19, 0, tzinfo=timezone.utc)
    carry = carry_points(24005.0, "NQ", 91)  # carry uses the close right before the switch
    bars = [{"time": friday + timedelta(minutes=15 * i), "open": 24000.0, "high": 24001.0, "low": 23999.0, "close": 24000.0}
            for i in range(4)]
    sunday = datetime(2025, 9, 14, 22, 0, tzinfo=timezone.utc)
    bars += [{"time": sunday + timedelta(minutes=15 * i), "open": 24005.0, "high": 24006.0, "low": 24004.0, "close": 24005.0}
             for i in range(4)]  # Sunday reopen: still the old contract (+5 move)
    monday = datetime(2025, 9, 15, 22, 0, tzinfo=timezone.utc)  # after the daily break
    switched = 24005.0 + carry + 10
    bars += [{"time": monday + timedelta(minutes=15 * i), "open": switched, "high": switched + 1,
              "low": switched - 1, "close": switched} for i in range(4)]

    adjusted, rolls = back_adjust(bars, "NQ")

    assert rolls[0].switch_at == monday
    assert rolls[0].residual == pytest.approx(10.0)
    # No fake jump at the Sunday reopen after adjustment.
    assert adjusted[4]["open"] - adjusted[3]["close"] == pytest.approx(5.0)


def test_empty_series():
    assert back_adjust([], "ES") == ([], [])


def test_series_with_a_hole_is_refused_not_misadjusted():
    """A download missing months must not place the missing rolls at the end of the hole."""
    from app.ingest.continuous_futures import IncompleteSeriesError, find_holes

    def block(start, price, count=8):
        return [{"time": start + timedelta(minutes=15 * i), "open": price, "high": price + 1,
                 "low": price - 1, "close": price} for i in range(count)]

    early = block(datetime(2025, 8, 20, 14, 0, tzinfo=timezone.utc), 23400.0)
    late = block(datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc), 25870.0)  # 15 months later
    assert len(find_holes(early + late)) == 1
    with pytest.raises(IncompleteSeriesError, match="hueco de 2025-08-20 a 2026-11-22"):
        back_adjust(early + late, "NQ")
    # A normal weekend is not a hole.
    friday = block(datetime(2026, 11, 20, 20, 0, tzinfo=timezone.utc), 25200.0)
    sunday = block(datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc), 25600.0)
    assert find_holes(friday + sunday) == []
