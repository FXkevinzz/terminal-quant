import duckdb
import pytest

from scripts.import_bars_csv import load_bars, main


CSV = """Date,Time,Open,High,Low,Close,Volume
2026-11-02,09:30,100,101,99.5,100.5,10
2026-11-02,09:31,100.5,102,100,101.5,12
2026-11-02,09:45,101.5,101.75,100.25,100.75,8
2026-11-02,09:46,100.75,100.75,98,99,9
2026-11-02,09:47,99,100,99,105,9
"""


def test_load_bars_resamples_to_15_minutes_and_converts_timezone(tmp_path):
    path = tmp_path / "nq.csv"
    path.write_text(CSV, encoding="utf-8")

    bars = load_bars(
        path,
        timezone_name="America/New_York",
        source_interval_seconds=None,
        target_interval_seconds=900,
        timestamp_is_close=False,
    )

    # The 09:47 row has close above high and is rejected.
    assert len(bars) == 2
    first, second = bars.iloc[0], bars.iloc[1]
    assert str(first["timestamp"]) == "2026-11-02 14:30:00+00:00"
    assert (first["open"], first["high"], first["low"], first["close"]) == (100, 102, 99.5, 101.5)
    assert (second["open"], second["high"], second["low"], second["close"]) == (101.5, 101.75, 98, 99)


def test_import_is_idempotent(tmp_path):
    path = tmp_path / "nq.csv"
    path.write_text(CSV, encoding="utf-8")
    duckdb_path = tmp_path / "h.duckdb"
    arguments = [str(path), "--symbol", "nq", "--tz", "America/New_York", "--duckdb", str(duckdb_path), "--apply"]

    assert main(arguments) == 0
    assert main(arguments) == 0

    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT symbol, bar_interval_seconds, COUNT(*) FROM market_bars GROUP BY 1, 2"
        ).fetchall()
    assert rows == [("NQ", 900, 2)]


def test_missing_columns_are_reported(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_bars(path, timezone_name="UTC", source_interval_seconds=None,
                  target_interval_seconds=900, timestamp_is_close=False)
