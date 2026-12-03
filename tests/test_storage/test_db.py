"""
Unit tests for data storage (raw snapshots, DuckDB, SQLite).
"""

import sqlite3
from datetime import datetime, timezone
import duckdb
from app.quant.journal import TradeRecord
from app.storage import db
from app.storage.db import (
    DUCKDB_PATH,
    SQLITE_DB_PATH,
    get_trade_records,
    init_storage,
    save_raw_snapshot,
    save_trade_record,
)


def test_init_storage_and_save_raw():
    init_storage()

    assert SQLITE_DB_PATH.exists()
    assert DUCKDB_PATH.exists()

    # Save a test snapshot
    payload = "SPX|V=4|UNIT=SPX|SPOT=7353.73"
    path = save_raw_snapshot("gex_levels", "SPX_test", payload)

    assert path.exists()
    assert "gex_levels" in str(path)
    with open(path, "r", encoding="utf-8") as f:
        assert f.read() == payload

    # Verify SQLite tables
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0] for row in cursor.fetchall()}
        assert "briefings" in tables
        assert "audit_log" in tables
        assert "trade_records" in tables

    # Verify DuckDB tables
    duck_conn = duckdb.connect(str(DUCKDB_PATH))
    tables = [row[0] for row in duck_conn.execute("SHOW TABLES").fetchall()]
    assert "gex_snapshots" in tables
    duck_conn.close()


def test_trade_records_round_trip_in_insertion_order(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(db, "CLEAN_DIR", tmp_path / "clean")
    monkeypatch.setattr(db, "SQLITE_DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(db, "DUCKDB_PATH", tmp_path / "clean" / "historical.duckdb")
    init_storage()

    first = TradeRecord(
        entry_time=datetime(2026, 11, 13, 14, 30, tzinfo=timezone.utc),
        instrument="MNQ",
        scenario="A",
        probability=0.72,
        result="winner",
        pnl=125.5,
    )
    second = TradeRecord(
        entry_time=datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc),
        instrument="MES",
        scenario="C",
        probability=0.25,
        result="loser",
        pnl=-40.0,
    )

    save_trade_record(first)
    save_trade_record(second)

    assert get_trade_records() == [first, second]
