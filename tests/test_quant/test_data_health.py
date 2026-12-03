"""
Unit tests for data health quality control and stale level exclusion.
"""

from datetime import datetime, timedelta, timezone
from app.briefing.schemas import OverallHealthStatus, PriceLevel, SourceStatus
from app.quant.data_health import (
    build_overall_health,
    evaluate_source_health,
    filter_stale_levels,
)


def test_evaluate_source_health():
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    fresh_ts = now - timedelta(minutes=15)
    delayed_ts = now - timedelta(hours=3)
    down_ts = now - timedelta(hours=6)

    thresholds = {"gex_levels": 7200.0}  # 2 hours

    h_fresh = evaluate_source_health("gex_levels", fresh_ts, as_of=now, thresholds=thresholds)
    assert h_fresh.status == SourceStatus.OK
    assert h_fresh.age_seconds == 900.0

    h_delayed = evaluate_source_health("gex_levels", delayed_ts, as_of=now, thresholds=thresholds)
    assert h_delayed.status == SourceStatus.DELAYED

    h_down = evaluate_source_health("gex_levels", down_ts, as_of=now, thresholds=thresholds)
    assert h_down.status == SourceStatus.DOWN


def test_build_overall_health():
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    s1 = evaluate_source_health("s1", now - timedelta(minutes=5), as_of=now, thresholds={"s1": 3600.0})
    s2 = evaluate_source_health("s2", now - timedelta(minutes=10), as_of=now, thresholds={"s2": 3600.0})
    assert build_overall_health([s1, s2]).overall == OverallHealthStatus.OK

    s3 = evaluate_source_health("s3", now - timedelta(minutes=90), as_of=now, thresholds={"s3": 3600.0})
    assert build_overall_health([s1, s3]).overall == OverallHealthStatus.DEGRADED

    s4 = evaluate_source_health("s4", now - timedelta(hours=5), as_of=now, thresholds={"s4": 3600.0})
    assert build_overall_health([s1, s4]).overall == OverallHealthStatus.STALE


def test_filter_stale_levels():
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    fresh_lvl = PriceLevel(
        price=7350.0,
        type="put_wall",
        source="manual_upload",
        ts=now - timedelta(hours=1),
        strength=5,
    )
    stale_lvl = PriceLevel(
        price=7400.0,
        type="call_wall",
        source="manual_upload",
        ts=now - timedelta(hours=8),  # 8h > 4h max_age
        strength=5,
    )

    valid, stale, warnings = filter_stale_levels(
        [fresh_lvl, stale_lvl],
        as_of=now,
        thresholds={"manual_upload": 14400.0},
    )

    assert len(valid) == 1
    assert valid[0].price == 7350.0
    assert len(stale) == 1
    assert stale[0].price == 7400.0
    assert len(warnings) == 1
    assert "NIVEL EXCLUIDO POR ANTIGÜEDAD" in warnings[0]
