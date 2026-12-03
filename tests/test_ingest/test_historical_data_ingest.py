import json
from datetime import datetime

import pytest

from scripts.ingest_historical_data import aggregate_spot_bars, load_dataset


def _row(timestamp, spot, regime="Positive GEX"):
    return {
        "datetime_utc": timestamp,
        "spot": spot,
        "call_wall": 102.0,
        "put_wall": 98.0,
        "gamma_flip": None,
        "regime": regime,
    }


def _write_dataset(path, rows):
    path.write_text(
        json.dumps(
            {
                "schema": "gex-backtest-v1",
                "symbol": "NQ",
                "count": len(rows),
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_load_dataset_maps_symbol_timestamp_and_gex_regime(tmp_path):
    source = _write_dataset(
        tmp_path / "source.json",
        [_row("2026-11-09T14:31:00Z", 100.0)],
    )

    symbol, observations = load_dataset(source)

    assert symbol == "NQ"
    assert len(observations) == 1
    assert observations[0].timestamp == datetime.fromisoformat(
        "2026-11-09T14:31:00+00:00"
    )
    assert observations[0].regime == "positive"
    assert observations[0].gamma_flip is None


def test_spot_aggregation_builds_ohlc_without_filling_empty_buckets(tmp_path):
    source = _write_dataset(
        tmp_path / "source.json",
        [
            _row("2026-11-09T14:31:00Z", 100.0),
            _row("2026-11-09T14:36:00Z", 103.0),
            _row("2026-11-09T14:44:00Z", 99.0),
            _row("2026-11-09T14:46:00Z", 101.0),
        ],
    )
    symbol, observations = load_dataset(source)

    bars, coverage = aggregate_spot_bars(symbol, observations, interval_minutes=15)

    assert len(bars) == 2
    assert coverage[datetime.fromisoformat("2026-11-09").date()] == 2
    assert (bars[0].open, bars[0].high, bars[0].low, bars[0].close) == (
        100.0,
        103.0,
        99.0,
        99.0,
    )
    assert bars[1].open == bars[1].close == 101.0


@pytest.mark.parametrize(
    "rows",
    [
        [_row("2026-11-09T14:31:00", 100.0)],
        [
            _row("2026-11-09T14:31:00Z", 100.0),
            _row("2026-11-09T14:31:00Z", 101.0),
        ],
    ],
)
def test_load_dataset_rejects_naive_or_duplicate_timestamps(tmp_path, rows):
    source = _write_dataset(tmp_path / "source.json", rows)

    with pytest.raises(ValueError):
        load_dataset(source)
