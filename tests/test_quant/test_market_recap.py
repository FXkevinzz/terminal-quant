from datetime import date, datetime, timedelta

from app.quant.auction import NEW_YORK, Bar
from app.quant.market_recap import build_recap, classify_day, level_outcome


def test_day_types():
    assert classify_day(100, 30, 40, 30, 0.5).startswith("día neutral")
    assert classify_day(100, 30, 70, 0, 0.95) == "día de tendencia alcista"
    assert classify_day(35, 30, 5, 0, 0.5) == "día de rotación (sin extensión del IB)"
    assert classify_day(50, 30, 20, 0, 0.6) == "día normal con extensión alcista"


def _bars(day, prices, start=(9, 30)):
    t0 = datetime(day.year, day.month, day.day, *start, tzinfo=NEW_YORK)
    return [Bar(t0 + timedelta(minutes=i), p, p + 0.5, p - 0.5, p, 100) for i, p in enumerate(prices)]


def test_level_held_or_broken_30_minutes_later():
    rth = _bars(date(2026, 12, 2), [105 - 0.1 * i for i in range(50)] + [100 + 0.2 * i for i in range(60)])
    held = level_outcome("VAL", 100.0, rth)
    assert held.came_from == "arriba" and held.verdict == "aguantó (rebotó)"
    assert level_outcome("Lejos", 200.0, rth).verdict == "no se tocó"


def test_recap_uses_prior_day_auction_and_only_pre_open_expectations():
    prior, today = date(2026, 12, 1), date(2026, 12, 2)
    bars = _bars(prior, [100 + (i % 20) * 0.25 for i in range(390)]) + _bars(today, [110 + 0.05 * i for i in range(390)])
    recap = build_recap("ES", today, bars, har_sigma=20.0,
                        gex={"regime": "positive", "regime_confidence": "robust", "call_wall": 120.0,
                             "expected_move_session": None, "taken_at": "01-12 22:07"})
    assert recap.open_type == "arriba del valor" and recap.prior_day == "2026-12-01"
    assert recap.day_type.startswith("día de tendencia alcista") or recap.day_type.startswith("día normal")
    assert recap.expected_range_har == round(20 * (8 / 3.141592653589793) ** 0.5, 1)
    assert any(t.startswith("Gamma positiva") for t in recap.takeaways)
    assert any(lv.name == "Call wall" for lv in recap.levels)
