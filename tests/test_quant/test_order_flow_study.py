from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.quant.order_flow_study import StudySpec, build_features, newey_west_slope, run_study
from app.quant.strategy_backtest import CostModel
from app.storage import db
from scripts.import_atas_history import ATAS_BARS_SCHEMA

SPEC = StudySpec("HT", 900, 4, 96, (1,), date(2026, 1, 20))
FREE = CostModel(slippage_ticks_per_side=0, commission_usd_per_side=0)


def _write(path, symbol, n, seed, predictive):
    """15m bars where (optionally) the bar's delta imbalance predicts the next bar's move."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1)
    price = 5000.0
    rows = []
    imbalance = rng.normal(0, 0.2, n)
    for i in range(n):
        drift = 0.0006 * imbalance[i - 1] / 0.2 if predictive and i else 0.0
        open_price = price
        close = open_price * (1 + drift + rng.normal(0, 0.0005))
        volume = 1000.0
        delta = imbalance[i] * volume
        rows.append((symbol, start + timedelta(minutes=15 * i), 900, open_price, max(open_price, close) + 0.25,
                     min(open_price, close) - 0.25, close, volume, 0, 0, delta, max(delta, 0) + 5, min(delta, 0) - 5,
                     100, "TEST"))
        price = close
    db.init_duckdb_storage(path)
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        connection.register("rows", pd.DataFrame(rows, columns=[
            "symbol", "bar_timestamp", "bar_interval_seconds", "open", "high", "low", "close", "volume",
            "bid_volume", "ask_volume", "delta", "max_delta", "min_delta", "ticks", "contract"]))
        connection.execute("INSERT INTO atas_bars SELECT * FROM rows")


def test_newey_west_slope_detects_relation_and_handles_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    slope, t, p = newey_west_slope(x, 0.3 * x + rng.normal(size=5000), lag=2)
    assert slope == pytest.approx(0.3, abs=0.05) and p < 1e-6
    _, _, p_noise = newey_west_slope(x, rng.normal(size=5000), lag=2)
    assert p_noise > 0.01
    assert newey_west_slope(np.zeros(10), np.ones(10), 1) == (0.0, 0.0, 1.0)


def test_features_use_only_past_data_for_standardization():
    frame = pd.DataFrame({
        "t": np.arange(800) * 900.0, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "volume": 1000.0, "delta": np.r_[np.zeros(799), 900.0], "max_delta": 900.0, "min_delta": 0.0,
    })
    df = build_features(frame, SPEC)
    # The last bar's huge imbalance is scored against the previous 500 bars only.
    assert df["imbalance_1"].iloc[-1] == pytest.approx(0.9)
    assert np.isnan(df["z_imbalance_1"].iloc[-1]) or df["z_imbalance_1"].iloc[-1] > 5


def test_study_finds_a_planted_edge_and_respects_the_holdout(tmp_path):
    path = tmp_path / "h.duckdb"
    _write(path, "ES", 3000, seed=2, predictive=True)
    report = run_study(SPEC, symbols=("ES",), duckdb_path=path, costs=FREE)
    passing = {c.feature for c in report.passes}
    assert "imbalance_1" in passing
    # Holdout cells are only evaluated for features that passed development.
    assert {c.feature for c in report.holdout_checks} == passing
    assert all(c.period == "reserva" for c in report.holdout_checks)


def test_study_finds_nothing_in_noise(tmp_path):
    path = tmp_path / "h.duckdb"
    _write(path, "ES", 3000, seed=3, predictive=False)
    report = run_study(SPEC, symbols=("ES",), duckdb_path=path, costs=FREE)
    assert report.passes == []
    assert report.holdout_checks == []
