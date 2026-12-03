"""Tests for Phase 5 API Endpoints."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.api.main import app
from app.quant.journal import TradeRecord
from app.storage import db

client = TestClient(app)


def test_api_scorecard_includes_journal_metrics(tmp_path, monkeypatch):
    sqlite_path = tmp_path / "app.db"
    monkeypatch.setattr(db, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(db, "CLEAN_DIR", tmp_path / "clean")
    monkeypatch.setattr(db, "SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr(db, "DUCKDB_PATH", tmp_path / "clean" / "historical.duckdb")
    monkeypatch.setattr(api_main, "SQLITE_DB_PATH", sqlite_path)
    db.init_storage()

    db.save_trade_record(
        TradeRecord(
            entry_time=datetime(2026, 11, 13, 14, 30, tzinfo=timezone.utc),
            instrument="MNQ",
            scenario="A",
            probability=0.8,
            result="winner",
            pnl=100.0,
        )
    )
    db.save_trade_record(
        TradeRecord(
            entry_time=datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc),
            instrument="MES",
            scenario="B",
            probability=0.3,
            result="loser",
            pnl=-50.0,
        )
    )

    response = client.get("/api/scorecard?as_of_date=2026-11-14")

    assert response.status_code == 200
    data = response.json()
    assert data["total_trades"] == 2
    assert data["brier_score"] == pytest.approx(0.065)


def test_api_session_outcome_and_scorecard():
    # 1. Post a session outcome
    payload = {
        "report_id": "BRF-20261106-PRE-TEST",
        "session_date": "2026-11-06",
        "spx_open": 7350.0,
        "spx_close": 7410.0,
        "spx_low": 7340.0,
        "spx_high": 7425.0,
    }
    resp = client.post("/api/session-outcome", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "recorded"
    outcome = data["outcome"]
    assert outcome["session_date"] == "2026-11-06"
    assert outcome["actual_change_pct"] > 0

    # 2. Get scorecard
    resp_sc = client.get("/api/scorecard?as_of_date=2026-11-06")
    assert resp_sc.status_code == 200
    sc = resp_sc.json()
    assert "hit_rate_all" in sc
    assert sc["n_all"] >= 1


def test_api_analogs_use_real_session_history(monkeypatch):
    import pandas as pd

    from app.api import main as api_main

    rows = [
        {"date": f"2026-10-{d:02d}", "vix": 18.0 + (d % 3), "vix_change_pct": 0.0,
         "spx_return_1d": 0.2 * ((d % 5) - 2), "spx_forward_return_1d": 0.3 if d % 2 else -0.3,
         "gamma_regime": "negative" if d % 2 else None, "dist_gflip_pct": None}
        for d in range(1, 29)
    ]
    monkeypatch.setattr(api_main, "_analog_history", lambda symbol="ES": (pd.DataFrame(rows), []))
    data = client.get("/api/analogs?vix=19.0&gamma_regime=negative&spx_1d_return_pct=0.0").json()
    assert [a["tier"] for a in data] == ["long_history", "gamma_conditional"]
    assert "Vol. realizada ES" in data[0]["criteria"]
    gamma = data[1]
    assert gamma["sample_size"] == 14 and gamma["base_rate"] == 1.0  # odd days: negative gamma, next up
    # No recorded regime: the gamma tier is omitted instead of repeating the whole sample.
    for row in rows:
        row["gamma_regime"] = None
    assert [a["tier"] for a in client.get("/api/analogs?vix=19.0&gamma_regime=negative").json()] == ["long_history"]


def _seed_breakout_bars(duckdb_path):
    """NQ bars with periodic range breakouts so the breakout strategy trades."""
    import duckdb
    from datetime import timedelta

    db.init_duckdb_storage(duckdb_path)
    start = datetime(2026, 11, 2, 14, 30)
    rows = []
    price = 21000.0
    for index in range(400):
        timestamp = start + timedelta(minutes=15 * index)
        if index % 30 == 25:
            open_p, close_p = price, price + 40
            high_p, low_p = close_p + 2, open_p - 1
        else:
            open_p = price
            close_p = price + (1 if index % 2 else -1)
            high_p, low_p = max(open_p, close_p) + 3, min(open_p, close_p) - 3
        rows.append(("NQ", timestamp, 900, open_p, high_p, low_p, close_p))
        price = close_p
    with duckdb.connect(str(duckdb_path)) as connection:
        connection.executemany(
            "INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?)", rows
        )
        connection.execute(
            "INSERT INTO gex_snapshots (received_at, unit, timestamp, regime) "
            "VALUES (?, 'NQ', ?, 'Positive_GEX')",
            [start, start],
        )


def test_api_backtest_replays_real_bars_with_costs(tmp_path, monkeypatch):
    duckdb_path = tmp_path / "historical.duckdb"
    _seed_breakout_bars(duckdb_path)
    monkeypatch.setattr(api_main, "DUCKDB_PATH", duckdb_path)

    resp = client.get("/api/backtest?slippage_pts=0.5&commission_per_trade=1.25")
    assert resp.status_code == 200
    data = resp.json()
    assert data["units"] == "bps"
    assert data["total_trades"] > 0
    assert data["bars_loaded"] == {"NQ": 400}
    assert len(data["equity_curve"]) == data["total_trades"] + 1
    assert set(data["metrics_by_regime"]) == {"positive"}
    breakout = data["per_strategy"]["breakout"]
    assert breakout["trades"] == data["total_trades"]
    assert "muestra insuficiente" in breakout["verdict"]
    assert any("Sin barras de ES" in warning for warning in data["warnings"])

    cheaper = client.get("/api/backtest?slippage_pts=0&commission_per_trade=0").json()
    assert cheaper["total_net_pnl_pts"] > data["total_net_pnl_pts"]


def test_api_backtest_without_data_reports_it(tmp_path, monkeypatch):
    monkeypatch.setattr(api_main, "DUCKDB_PATH", tmp_path / "missing.duckdb")
    data = client.get("/api/backtest").json()
    assert data["total_trades"] == 0
    assert any("No hay barras" in warning for warning in data["warnings"])


def test_api_upload_raw_text():
    raw_text = """
    NDX
    27050.00 "Call Wall / Major Wall"
    26600.00 "Soporte por Confluencia (DEX/RHO)"

    SPX
    7500.00 "Call Wall / Major Wall"
    7350.00 "Put Wall Major"
    """
    resp = client.post("/api/upload/text", json={"text": raw_text, "default_instrument": "SPX"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["total_parsed"] == 4
    assert "NDX" in data["instruments_updated"]
    assert "SPX" in data["instruments_updated"]


def test_api_upload_gex_pipe_line():
    gex_line = "SPX|V=4|UNIT=SPX|TS=2026-11-06T14:30:02.160Z|STAMP=1793975402160|SPOT=7398.26|CW=7700|PW=7000|REGIME=Negative_GEX|EMS=114.56|GP=7300:-100_7400:-200_7500:300"
    resp = client.post("/api/upload/text", json={"text": gex_line, "default_instrument": "SPX"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert "SPX" in data["instruments_updated"]
    assert data["total_parsed"] >= 2


