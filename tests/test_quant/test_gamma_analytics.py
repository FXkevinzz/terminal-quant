"""
Tests for Gamma Analytics:
- Distance to G-Flip, Call Wall, Put Wall.
- Relative positioning classification.
- Gamma sweep zone identification.
"""

from datetime import datetime, timezone
from app.briefing.schemas import InstrumentLevels
from app.quant.gamma_analytics import analyze_gamma_positioning


def test_gamma_positioning_below_put_wall():
    now = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    spx = InstrumentLevels(
        symbol="SPX",
        spot=7353.73,
        spot_ts=now,
        call_wall_major=7700.0,
        put_wall_major=7400.0,
        g_flip=7496.0,
    )

    pos = analyze_gamma_positioning(spx)

    assert pos.spot == 7353.73
    assert pos.is_above_gflip is False
    assert pos.distance_to_gflip_pts == -142.27
    assert pos.relative_zone == "below_put_wall"
    assert pos.distance_to_put_wall_pts == -46.27
    assert len(pos.sweep_zones) >= 1
    assert any("Spot bajo Put Wall" in z for z in pos.sweep_zones)


def test_gamma_positioning_between_gflip_and_call_wall():
    now = datetime(2026, 10, 15, 8, 0, 0, tzinfo=timezone.utc)
    spx = InstrumentLevels(
        symbol="SPX",
        spot=7550.0,
        spot_ts=now,
        call_wall_major=7600.0,
        put_wall_major=7450.0,
        g_flip=7500.0,
    )

    pos = analyze_gamma_positioning(spx)

    assert pos.is_above_gflip is True
    assert pos.relative_zone == "between_gflip_and_call_wall"
    assert pos.distance_to_call_wall_pts == 50.0
