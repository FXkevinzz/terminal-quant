from datetime import datetime, timedelta, timezone

import duckdb
import numpy as np
import pytest

from app.quant.level_reactions import (
    BarArrays,
    LevelPoint,
    StudyParams,
    auction_levels,
    evaluate_levels,
    run_study,
    validate_level_source,
)
from app.storage import db
from scripts.import_atas_history import ATAS_BARS_SCHEMA

START = datetime(2026, 11, 2, 14, 30, tzinfo=timezone.utc)
PARAMS = StudyParams(tol_pct=0.02, target_pct=0.1, horizon_bars=30, cooldown_bars=30)


def _bars(closes, spread=0.5):
    closes = np.asarray(closes, dtype=float)
    times = np.array([START.timestamp() + 60 * i for i in range(len(closes))])
    return BarArrays(times=times, high=closes + spread, low=closes - spread, close=closes)


def test_bounce_break_and_undecided_are_classified():
    level = 1000.0  # target = 1.0, tol = 0.2
    # Approach from above, touch, then bounce up by > 1.
    bounce = _bars([1003, 1002, 1000.4, 1001, 1002, 1003], spread=0.3)
    outcome = evaluate_levels(bounce, np.full(6, level), PARAMS)
    assert (outcome.touches, outcome.bounces, outcome.breaks) == (1, 1, 0)

    breaks = _bars([1003, 1002, 1000.4, 999.5, 998.5, 997], spread=0.3)
    outcome = evaluate_levels(breaks, np.full(6, level), PARAMS)
    assert (outcome.touches, outcome.bounces, outcome.breaks) == (1, 0, 1)

    flat = _bars([1003, 1002, 1000.4] + [1000.1] * 40, spread=0.1)
    outcome = evaluate_levels(flat, np.full(43, level), PARAMS)
    assert outcome.undecided == 1


def test_levels_are_point_in_time():
    closes = [1003, 1002, 1000.4, 1001, 1002, 1003]
    bars = {"ES": _bars(closes, spread=0.3)}
    late = LevelPoint("ES", "x", START + timedelta(minutes=10), 1000.0)
    report = run_study(bars, [late], PARAMS, min_decided=1)
    assert report.results[0].real.touches == 0  # the level did not exist yet


def test_a_real_barrier_beats_placebo_and_random_walk_does_not():
    rng = np.random.default_rng(4)
    # Price mean-reverts around 1004 and is repelled from 1000 (a true floor);
    # placebo levels inside the same range are not special.
    closes = [1004.0]
    for _ in range(20000):
        step = rng.normal(0, 0.6)
        nxt = closes[-1] + 0.05 * (1004 - closes[-1]) + step
        if nxt < 1000.3:
            nxt = 1000.3 + abs(step) * 3  # bounce off the floor
        closes.append(nxt)
    bars = {"ES": _bars(closes, spread=0.2)}
    floor = [LevelPoint("ES", "floor", START - timedelta(minutes=1), 1000.0)]
    report = run_study(bars, floor, StudyParams(max_age_hours=1000), min_decided=10)
    result = report.results[0]
    assert result.edge_pp > 15
    assert result.q_value < 0.05
    assert "FRENA" in result.verdict

    walk = 1010 + np.cumsum(rng.normal(0, 0.6, 20000))
    random_level = [LevelPoint("ES", "random", START - timedelta(minutes=1), float(np.median(walk)))]
    report = run_study({"ES": _bars(walk, spread=0.2)}, random_level, StudyParams(max_age_hours=1000))
    assert report.results[0].q_value is None or report.results[0].q_value > 0.05


def _write(path, rows):
    db.init_duckdb_storage(path)
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        connection.executemany(
            "INSERT INTO atas_bars VALUES ('ES', ?, 60, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0, 'ESZ6')", rows
        )


def test_auction_levels_poc_value_area_and_availability(tmp_path):
    path = tmp_path / "h.duckdb"
    # One full Globex session (18:00 NY = 23:00 UTC in November) of 700 bars around 100,
    # heavy volume at 101, then the next session's first bar.
    session = datetime(2026, 11, 2, 23, 0)
    rows = []
    for i in range(700):
        price = 101.0 if i % 2 else 100.0
        volume = 50 if price == 101.0 else 10
        rows.append((session + timedelta(minutes=i), price, price, price, price, volume))
    _write(path, rows)

    levels = {point.level_type: point for point in auction_levels(path, "ES")}
    assert levels["prior_poc"].price == 101.0
    assert levels["prior_high"].price == 101.0 and levels["prior_low"].price == 100.0
    assert levels["prior_val"].price <= levels["prior_poc"].price <= levels["prior_vah"].price
    # Known only when the next session opens (18:00 NY the following day).
    assert levels["prior_poc"].available_at == datetime(2026, 11, 3, 23, 0, tzinfo=timezone.utc)


def test_level_source_with_drifting_spot_is_rejected(tmp_path):
    path = tmp_path / "h.duckdb"
    base = datetime(2026, 11, 2, 15, 0)
    rows = [(base + timedelta(minutes=i), 7000.0 + i * 0.1, 7001, 6999, 7000.0 + i * 0.1, 10) for i in range(100)]
    _write(path, rows)
    aligned = [((base + timedelta(minutes=i)).replace(tzinfo=timezone.utc), 6990.0 + i * 0.1) for i in range(100)]
    drifting = [((base + timedelta(minutes=i)).replace(tzinfo=timezone.utc), 6990.0 + i * 3.0) for i in range(100)]

    ok, reason = validate_level_source(path, "ES", aligned)
    assert ok, reason
    ok, reason = validate_level_source(path, "ES", drifting)
    assert not ok and "no sigue al futuro" in reason


def test_too_few_observations_are_rejected(tmp_path):
    ok, reason = validate_level_source(tmp_path / "none.duckdb", "ES", [])
    assert not ok and "pocas" in reason


@pytest.mark.parametrize("offset", [0.15, -0.3])
def test_placebo_paths_follow_the_real_level(offset):
    closes = [1003, 1002, 1000.4, 1001, 1002, 1003]
    path = np.full(6, 1000.0)
    shifted = evaluate_levels(_bars(closes, 0.3), path * (1 + offset / 100), PARAMS)
    assert shifted.touches <= 1
