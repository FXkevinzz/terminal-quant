import duckdb

from app.storage import db


def test_init_duckdb_storage_migrates_legacy_analytics_columns(tmp_path):
    database_path = tmp_path / "clean" / "historical.duckdb"
    database_path.parent.mkdir(parents=True)
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE gex_snapshots (
                received_at TIMESTAMP, unit VARCHAR, version INTEGER,
                timestamp TIMESTAMP, spot DOUBLE, call_wall DOUBLE,
                put_wall DOUBLE, zero_dex DOUBLE, regime VARCHAR,
                expected_move_sigma DOUBLE, iv_percentile DOUBLE,
                net_gamma DOUBLE, raw_payload VARCHAR
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE market_bars (
                symbol VARCHAR, bar_timestamp TIMESTAMP, open DOUBLE,
                high DOUBLE, low DOUBLE, close DOUBLE
            )
            """
        )
        connection.execute(
            """
            INSERT INTO market_bars VALUES (
                'NQ', TIMESTAMP '2026-11-09 14:30:00',
                100, 101, 99, 100
            )
            """
        )

    db.init_duckdb_storage(database_path)

    with duckdb.connect(str(database_path), read_only=True) as connection:
        snapshot_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info('gex_snapshots')"
            ).fetchall()
        }
        bar_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info('market_bars')"
            ).fetchall()
        }
        legacy_interval = connection.execute(
            "SELECT bar_interval_seconds FROM market_bars"
        ).fetchone()[0]

    assert "gamma_flip" in snapshot_columns
    assert "bar_interval_seconds" in bar_columns
    assert legacy_interval is None
