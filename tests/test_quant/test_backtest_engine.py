from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
import pytest

from app.quant.backtest_engine import (
    HistoricalSession,
    MarketBar,
    PointInTimeBacktester,
)
from app.storage import db


NEW_YORK = ZoneInfo("America/New_York")


def _utc_naive(session_date: date, local_time: time) -> datetime:
    return (
        datetime.combine(session_date, local_time, tzinfo=NEW_YORK)
        .astimezone(timezone.utc)
        .replace(tzinfo=None)
    )


def _temporary_duckdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(db, "CLEAN_DIR", tmp_path / "clean")
    monkeypatch.setattr(db, "SQLITE_DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(db, "DUCKDB_PATH", tmp_path / "clean" / "historical.duckdb")
    db.init_storage()
    return db.DUCKDB_PATH


def _insert_snapshot(
    connection,
    session_date: date,
    snapshot_time: time,
    received_time: time,
    spot: float = 100.0,
    regime: str = "positive",
):
    connection.execute(
        """
        INSERT INTO gex_snapshots (
            unit, timestamp, received_at, spot, call_wall, put_wall, regime
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            "SPX",
            _utc_naive(session_date, snapshot_time),
            _utc_naive(session_date, received_time),
            spot,
            101.0,
            99.0,
            regime,
        ],
    )


def _insert_outcome_bar(
    connection, session_date: date, outcome: str, ambiguous: bool = False
):
    high_low = {
        "A": (102.0, 100.0),
        "B": (100.0, 98.0),
        "C": (100.5, 99.5),
    }
    high, low = (102.0, 98.0) if ambiguous else high_low[outcome]
    start_timestamp = _utc_naive(session_date, time(9, 30))
    rows = [
        (
            "SPX",
            start_timestamp + timedelta(minutes=index),
            60,
            100.0,
            high if index == 0 else 100.5,
            low if index == 0 else 99.5,
            100.0,
        )
        for index in range(390)
    ]
    connection.executemany(
        """
        INSERT INTO market_bars (
            symbol, bar_timestamp, bar_interval_seconds, open, high, low, close
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def _session_with_bars(
    *bars: MarketBar, bars_complete: bool = True
) -> HistoricalSession:
    session_date = date(2026, 11, 6)
    return HistoricalSession(
        session_date=session_date,
        as_of=datetime.combine(session_date, time(9, 30), tzinfo=NEW_YORK),
        gex_timestamp=datetime(2026, 11, 6, 13, 30, tzinfo=timezone.utc),
        snapshot_received_at=datetime(2026, 11, 6, 13, 45, tzinfo=timezone.utc),
        instrument="SPX",
        gamma_regime="positive",
        spot=100.0,
        call_wall=101.0,
        put_wall=99.0,
        bars=bars,
        bars_complete=bars_complete,
    )


def test_point_in_time_loader_ignores_late_and_future_snapshots(
    tmp_path, monkeypatch
):
    duckdb_path = _temporary_duckdb(tmp_path, monkeypatch)
    session_date = date(2026, 11, 6)
    with duckdb.connect(str(duckdb_path)) as connection:
        _insert_snapshot(connection, session_date, time(8, 45), time(9, 0), spot=100.0)
        _insert_snapshot(connection, session_date, time(8, 50), time(9, 31), spot=200.0)
        _insert_snapshot(connection, session_date, time(9, 31), time(9, 32), spot=300.0)
        _insert_outcome_bar(connection, session_date, "C")

    sessions = PointInTimeBacktester(duckdb_path).load_point_in_time_data(
        session_date, session_date
    )

    assert len(sessions) == 1
    assert sessions[0].spot == 100.0
    assert sessions[0].gex_timestamp == datetime(
        2026, 11, 6, 13, 45, tzinfo=timezone.utc
    )
    assert sessions[0].snapshot_received_at == datetime(
        2026, 11, 6, 14, 0, tzinfo=timezone.utc
    )
    assert sessions[0].bars[0].high == 100.5
    assert sessions[0].bars_complete


@pytest.mark.parametrize(
    ("high", "low", "expected"),
    [
        (101.5, 99.5, "A"),
        (100.5, 98.5, "B"),
        (100.5, 99.5, "C"),
        (101.5, 98.5, None),
    ],
)
def test_classifies_first_wall_touch_or_excludes_ambiguous_bar(high, low, expected):
    session = _session_with_bars(
        MarketBar(
            timestamp=datetime(2026, 11, 6, 15, 0, tzinfo=timezone.utc),
            open=100.0,
            high=high,
            low=low,
            close=100.0,
        )
    )

    assert PointInTimeBacktester.classify_scenario_outcome(session) == expected


def test_incomplete_bar_coverage_is_not_labeled_as_range():
    session = _session_with_bars(
        MarketBar(
            timestamp=datetime(2026, 11, 6, 15, 0, tzinfo=timezone.utc),
            open=100.0,
            high=100.5,
            low=99.5,
            close=100.0,
        ),
        bars_complete=False,
    )

    assert PointInTimeBacktester.classify_scenario_outcome(session) is None


def test_run_uses_training_only_for_holdout_probabilities(tmp_path, monkeypatch):
    duckdb_path = _temporary_duckdb(tmp_path, monkeypatch)
    session_dates = []
    current_date = date(2026, 11, 2)
    while len(session_dates) < 10:
        if current_date.weekday() < 5:
            session_dates.append(current_date)
        current_date += timedelta(days=1)

    outcomes = ["A", "A", "A", "A", "B", "B", "C", "C", "A", "C"]
    with duckdb.connect(str(duckdb_path)) as connection:
        for session_date, outcome in zip(session_dates, outcomes):
            _insert_snapshot(
                connection, session_date, time(8, 45), time(9, 0), regime="positive"
            )
            _insert_outcome_bar(connection, session_date, outcome)

    result = PointInTimeBacktester(duckdb_path).run(
        session_dates[0], session_dates[-1]
    )

    assert result.loaded_sessions == 10
    assert result.training_sessions == 8
    assert result.holdout_sessions == 2
    assert result.excluded_sessions == 0
    assert len(result.forecasts) == 2
    for forecast in result.forecasts:
        assert forecast.probabilities.a == pytest.approx(5 / 11)
        assert forecast.probabilities.b == pytest.approx(3 / 11)
        assert forecast.probabilities.c == pytest.approx(3 / 11)
        assert forecast.probability_source == "regime_history"

    expected_brier = (
        (1 - 5 / 11) ** 2 + (3 / 11) ** 2 + (3 / 11) ** 2
        + (5 / 11) ** 2 + (3 / 11) ** 2 + (1 - 3 / 11) ** 2
    ) / 2
    assert result.oos_brier_score == pytest.approx(expected_brier)

    skill = result.skill
    assert skill is not None
    assert skill.uniform_brier == pytest.approx(2 / 3)
    # Single regime: the regime model equals training climatology -> zero skill.
    assert skill.climatology_brier == pytest.approx(expected_brier)
    assert skill.skill_vs_climatology == pytest.approx(0.0)
    assert skill.skill_vs_uniform == pytest.approx(1 - expected_brier / (2 / 3))
    assert skill.holdout_by_regime == {"positive": 2}
    assert skill.training_by_regime == {"positive": 8}
    assert skill.sufficient_sample is False


def test_ambiguous_outcome_does_not_move_holdout_boundary(tmp_path, monkeypatch):
    duckdb_path = _temporary_duckdb(tmp_path, monkeypatch)
    session_dates = []
    current_date = date(2026, 11, 2)
    while len(session_dates) < 10:
        if current_date.weekday() < 5:
            session_dates.append(current_date)
        current_date += timedelta(days=1)

    with duckdb.connect(str(duckdb_path)) as connection:
        for session_date in session_dates[:9]:
            _insert_snapshot(connection, session_date, time(8, 45), time(9, 0))
            _insert_outcome_bar(connection, session_date, "A")
        ambiguous_date = session_dates[-1]
        _insert_snapshot(connection, ambiguous_date, time(8, 45), time(9, 0))
        _insert_outcome_bar(connection, ambiguous_date, "A", ambiguous=True)

    result = PointInTimeBacktester(duckdb_path).run(
        session_dates[0], session_dates[-1]
    )

    assert result.training_sessions == 8
    assert result.holdout_sessions == 1
    assert result.excluded_sessions == 1
    assert result.forecasts[0].as_of.date() == session_dates[8]
