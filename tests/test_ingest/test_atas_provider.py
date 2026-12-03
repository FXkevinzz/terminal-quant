from datetime import datetime, timedelta

import duckdb
import pytest

from app.ingest.atas_provider import (
    get_cumulative_delta,
    get_latest_ticks,
    get_order_book_snapshot,
)


def _create_order_flow_table(db_path):
    with duckdb.connect(str(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE order_flow_ticks (
                id UBIGINT PRIMARY KEY,
                source VARCHAR NOT NULL DEFAULT 'atas',
                symbol VARCHAR NOT NULL,
                msg_type VARCHAR NOT NULL,
                timestamp_utc TIMESTAMP NOT NULL,
                price DOUBLE,
                volume BIGINT,
                side VARCHAR,
                bid DOUBLE,
                ask DOUBLE,
                bid_size BIGINT,
                ask_size BIGINT,
                received_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def test_atas_provider_reads_recent_ticks_delta_and_latest_dom(tmp_path):
    db_path = tmp_path / "historical.duckdb"
    _create_order_flow_table(db_path)
    start = datetime(2026, 11, 24, 19, 0)
    with duckdb.connect(str(db_path)) as connection:
        connection.executemany(
            """
            INSERT INTO order_flow_ticks (
                id, symbol, msg_type, timestamp_utc, price, volume, side,
                bid, ask, bid_size, ask_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (1, "ES", "tick", start, 7500.0, 10, "buy", None, None, None, None),
                (
                    2, "ES", "tick", start + timedelta(seconds=1),
                    7500.25, 3, "sell", None, None, None, None,
                ),
                (
                    3, "ES", "tick", start + timedelta(seconds=2),
                    7500.5, 5, "buy", None, None, None, None,
                ),
                (
                    4, "ES", "dom", start + timedelta(seconds=3),
                    None, None, None, 7500.25, 7500.5, 12, 9,
                ),
            ],
        )

    ticks = get_latest_ticks("es", limit=2, db_path=db_path)
    snapshot = get_order_book_snapshot("ES", db_path=db_path)

    assert [tick["id"] for tick in ticks] == [3, 2]
    assert get_cumulative_delta("ES", limit=2, db_path=db_path) == 2
    assert snapshot is not None
    assert snapshot["id"] == 4
    assert snapshot["bid"] == 7500.25
    assert snapshot["ask"] == 7500.5
    assert snapshot["bid_size"] == 12
    assert snapshot["ask_size"] == 9


def test_atas_provider_returns_empty_values_when_database_is_missing(tmp_path):
    missing_db = tmp_path / "missing.duckdb"

    assert get_latest_ticks(db_path=missing_db) == []
    assert get_cumulative_delta("ES", db_path=missing_db) == 0
    assert get_order_book_snapshot("ES", db_path=missing_db) is None


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_atas_provider_rejects_invalid_limits(tmp_path, limit):
    with pytest.raises(ValueError, match="entero positivo"):
        get_latest_ticks(limit=limit, db_path=tmp_path / "missing.duckdb")


def test_atas_provider_rejects_empty_symbol(tmp_path):
    with pytest.raises(ValueError, match="símbolo"):
        get_cumulative_delta(" ", db_path=tmp_path / "missing.duckdb")
