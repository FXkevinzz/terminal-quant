from datetime import datetime, timedelta

import duckdb
import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.trade_journal import (
    analyze,
    enrich,
    infer_instrument,
    load_saved_items,
    normalize,
    save_trades,
)
from app.storage import db
from scripts.import_atas_history import ATAS_BARS_SCHEMA


def _item(open_time, close_time, open_price, close_price, volume, ticks, pnl, account="A"):
    return {
        "accountId": account, "openTime": open_time, "closeTime": close_time,
        "openPrice": open_price, "closePrice": close_price, "openVolume": volume,
        "closeVolume": -volume, "pnl": pnl, "ticksPnL": ticks,
    }


def test_instrument_is_inferred_from_tick_value_and_price():
    assert infer_instrument(_item("t", "t", 7300, 7310, 1, 40, 50.0)) == "MES"
    assert infer_instrument(_item("t", "t", 7300, 7310, 1, 40, 500.0)) == "ES"
    assert infer_instrument(_item("t", "t", 26000, 26010, 2, 40, 40.0)) == "MNQ"
    assert infer_instrument(_item("t", "t", 26000, 26010, 1, 40, 200.0)) == "NQ"
    assert infer_instrument(_item("t", "t", 73000.0, 0, 0.001, 0, 0.0)) is None  # crypto, not NQ
    assert infer_instrument({"openPrice": 0.0}) is None


def _write_bars(path, start, closes, deltas):
    db.init_duckdb_storage(path)
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        for index, (close, delta) in enumerate(zip(closes, deltas)):
            moment = start + timedelta(minutes=index)
            connection.execute(
                "INSERT INTO atas_bars VALUES ('ES', ?, 60, ?, ?, ?, ?, 100, 50, 50, ?, 0, 0, 10, 'ESZ6')",
                [moment, close, close + 1, close - 1, close, delta],
            )


def test_enrich_computes_excursions_and_pre_entry_context(tmp_path):
    path = tmp_path / "h.duckdb"
    # 13:30 UTC = 08:30 New York (December, UTC-5): 60 rising bars then a dip.
    start = datetime(2026, 12, 1, 13, 30)
    closes = [7000 + i for i in range(60)] + [7055, 7050, 7058, 7065]
    deltas = [10] * 60 + [-5, -5, 5, 5]
    _write_bars(path, start, closes, deltas)
    entry = (start + timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    exit_ = (start + timedelta(minutes=63, seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Long 1 MES at 7055, closed at 7065 (+40 ticks, $50).
    trades = enrich(normalize([_item(entry, exit_, 7055, 7065, 1, 40, 50.0)]), path)

    trade = trades[0]
    assert trade.instrument == "MES" and trade.side == "long"
    assert trade.mae_points == pytest.approx(7055 - 7049)  # low of the 7050 bar
    assert trade.mfe_points == pytest.approx(7066 - 7055)  # high of the 7065 bar
    assert trade.trend_30m == "alcista"
    assert trade.session_cvd_sign == "positivo"
    assert trade.with_flow is True  # the last 15 bars before entry had positive delta
    assert trade.hour_ny == 9


def test_analysis_groups_and_sample_warning():
    items = [
        _item("2026-12-01T14:35:00Z", "2026-12-01T14:40:00Z", 7000, 7010, 1, 40, 50.0),
        _item("2026-12-01T14:45:00Z", "2026-12-01T14:47:00Z", 7010, 7000, 1, -40, -50.0),
        _item("2026-12-01T15:00:00Z", "2026-12-01T15:20:00Z", 7020, 7000, -1, 80, 100.0),
    ]
    report = analyze(normalize(items))
    assert report["overall"]["trades"] == 3
    assert report["overall"]["total_pnl"] == 100.0
    sides = {row["group"]: row for row in report["breakdowns"] if row["dimension"] == "Dirección"}
    assert sides["short"]["hit_rate"] == 1.0 and sides["long"]["trades"] == 2
    assert "Solo 3 operaciones" in report["sample_warning"]


def test_saved_trades_are_deduplicated_and_served_by_api(tmp_path, monkeypatch):
    sqlite_path = tmp_path / "app.db"
    monkeypatch.setattr(db, "SQLITE_DB_PATH", sqlite_path)
    items = [_item("2026-12-01T14:35:00Z", "2026-12-01T14:40:00Z", 7000, 7010, 1, 40, 50.0)]
    assert save_trades(items) == 1
    assert save_trades(items) == 0
    assert len(load_saved_items()) == 1

    data = TestClient(api_main.app).get("/api/journal/atas").json()
    assert data["imported_trades"] == 1
    assert data["overall"]["trades"] == 1
