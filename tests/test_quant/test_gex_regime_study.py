from datetime import date, datetime, timedelta

import duckdb
import numpy as np

from app.quant.atas_live import LEVEL_COLUMNS, init_live_storage
from app.quant.gex_regime_study import MIN_SESSIONS, Snapshot, evaluate_h6, load_daily_snapshots
from app.quant.volatility_forecast import Session


def _sessions(n=400, seed=3, boost_after=frozenset()):
    rng = np.random.default_rng(seed)
    sessions, day, price = [], date(2025, 1, 1), 6000.0
    for i in range(n):
        rv = 1e-4 * rng.lognormal(0, 0.3)
        if day in boost_after:
            rv *= 3
        sigma = rv ** 0.5
        sessions.append(Session(day, price, float(rng.normal(0, sigma)), rv, price * (1 + sigma), price * (1 - sigma)))
        day += timedelta(days=1)
    return sessions


def test_h6_waits_for_the_preregistered_sample():
    sessions = _sessions()
    snaps = [Snapshot(s.day, "negative", "robust", 50.0) for s in sessions[300:310]]
    report = evaluate_h6(snaps, sessions)
    assert report.status == "insuficiente" and report.primary_p is None
    assert report.paired_sessions == 10


def test_h6_detects_a_planted_effect_and_rejects_noise():
    base = _sessions()
    days = [s.day for s in base[250:390]]
    regimes = {day: ("negative" if i % 2 else "positive") for i, day in enumerate(days)}
    boosted = frozenset(day + timedelta(days=1) for day, regime in regimes.items() if regime == "negative")
    sessions = _sessions(boost_after=boosted)
    snaps = [Snapshot(day, regime, "robust", 60.0) for day, regime in regimes.items()]

    planted = evaluate_h6(snaps, sessions)
    assert planted.status == "evaluada" and planted.paired_sessions >= MIN_SESSIONS
    assert planted.primary_p < 0.01 and planted.passed
    assert planted.groups["negative"].mean_surprise > planted.groups["positive"].mean_surprise

    noise = evaluate_h6(snaps, base)
    assert noise.status == "evaluada" and not noise.passed


def test_daily_snapshots_are_loaded_by_session(tmp_path):
    path = init_live_storage(tmp_path / "live.duckdb")
    stamp = datetime(2026, 12, 1, 21, 59)  # 16:59 New York
    values = {name: None for name in LEVEL_COLUMNS}
    values.update(recorded_at=stamp, market_time=stamp, symbol="ES", regime="negative",
                  regime_confidence="robust", expected_move_session=40.0, snapshot_kind="daily")
    with duckdb.connect(str(path)) as connection:
        connection.execute(
            f"INSERT INTO atas_gex_levels ({', '.join(LEVEL_COLUMNS)}) VALUES ({', '.join('?' for _ in LEVEL_COLUMNS)})",
            [values[name] for name in LEVEL_COLUMNS],
        )
    snaps = load_daily_snapshots(path)
    assert snaps == [Snapshot(date(2026, 12, 1), "negative", "robust", 40.0)]


def test_gex_regime_endpoint_reports_insufficient_sample():
    from fastapi.testclient import TestClient

    from app.api import main as api_main

    data = TestClient(api_main.app).get("/api/studies/gex-regime").json()
    assert data["status"] == "insuficiente" and data["min_sessions"] == MIN_SESSIONS
