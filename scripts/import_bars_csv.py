"""Import historical OHLC bars from a CSV export into DuckDB ``market_bars``.

The strategy backtest and the live signals need real ES/NQ history; this
script loads exports from ATAS, NinjaTrader, Sierra Chart, Databento, etc.

Expected columns (case-insensitive, common aliases accepted):
    timestamp | datetime | date+time, open, high, low, close [, volume]

Examples (dry run first, then --apply):
    python scripts/import_bars_csv.py data/imports/nq_1m.csv --symbol NQ --tz America/New_York
    python scripts/import_bars_csv.py data/imports/nq_1m.csv --symbol NQ --tz America/New_York --apply

Bars are resampled to 15 minutes by default (the strategy interval). Each
input bar's timestamp is taken as its OPEN time; pass --timestamp-is-close
if your platform stamps bars at the close. Rows that already exist
(symbol, bar_timestamp, interval) are left untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.storage import db  # noqa: E402

ALIASES = {
    "timestamp": ("timestamp", "datetime", "date_time", "time_utc", "ts"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "last"),
}


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={column: column.strip().lower() for column in frame.columns})
    if "timestamp" not in frame.columns:
        for alias in ALIASES["timestamp"]:
            if alias in frame.columns:
                frame = frame.rename(columns={alias: "timestamp"})
                break
        else:
            if {"date", "time"} <= set(frame.columns):
                frame["timestamp"] = frame["date"].astype(str) + " " + frame["time"].astype(str)
    for target in ("open", "high", "low", "close"):
        if target not in frame.columns:
            for alias in ALIASES[target]:
                if alias in frame.columns:
                    frame = frame.rename(columns={alias: target})
                    break
    missing = {"timestamp", "open", "high", "low", "close"} - set(frame.columns)
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(sorted(missing))}")
    return frame


def load_bars(
    path: Path,
    *,
    timezone_name: str,
    source_interval_seconds: int | None,
    target_interval_seconds: int,
    timestamp_is_close: bool,
) -> pd.DataFrame:
    frame = _normalize_columns(pd.read_csv(path, sep=None, engine="python"))
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            timezone_name, ambiguous="NaT", nonexistent="NaT"
        )
    frame["timestamp"] = timestamps.dt.tz_convert("UTC")
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    if timestamp_is_close:
        step = source_interval_seconds or int(
            frame["timestamp"].diff().dt.total_seconds().median()
        )
        frame["timestamp"] = frame["timestamp"] - pd.Timedelta(seconds=step)

    valid = (
        (frame["high"] >= frame[["open", "close", "low"]].max(axis=1))
        & (frame["low"] <= frame[["open", "close"]].min(axis=1))
        & (frame[["open", "high", "low", "close"]] > 0).all(axis=1)
    )
    rejected = int((~valid).sum())
    if rejected:
        print(f"Rejected {rejected} rows with inconsistent OHLC.")
    frame = frame[valid].set_index("timestamp")

    rule = f"{target_interval_seconds}s"
    resampled = frame.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return resampled.dropna().reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--symbol", required=True, help="ES, NQ, ...")
    parser.add_argument("--tz", default="UTC", help="Timezone of naive timestamps (e.g. America/New_York)")
    parser.add_argument("--interval-seconds", type=int, default=900, help="Target bar size (default 900)")
    parser.add_argument("--source-interval-seconds", type=int, default=None)
    parser.add_argument("--timestamp-is-close", action="store_true")
    parser.add_argument("--duckdb", type=Path, default=db.DUCKDB_PATH)
    parser.add_argument("--apply", action="store_true", help="Write to DuckDB (default: dry run)")
    args = parser.parse_args(argv)

    bars = load_bars(
        args.csv,
        timezone_name=args.tz,
        source_interval_seconds=args.source_interval_seconds,
        target_interval_seconds=args.interval_seconds,
        timestamp_is_close=args.timestamp_is_close,
    )
    if bars.empty:
        print("No valid bars found.")
        return 1
    symbol = args.symbol.strip().upper()
    print(
        f"{len(bars)} bars of {args.interval_seconds}s for {symbol}: "
        f"{bars['timestamp'].min()} -> {bars['timestamp'].max()} (UTC)"
    )
    if not args.apply:
        print("Dry run: pass --apply to write into", args.duckdb)
        return 0

    db.init_duckdb_storage(args.duckdb)
    rows = [
        (
            symbol,
            row.timestamp.tz_convert("UTC").tz_localize(None).to_pydatetime(),
            args.interval_seconds,
            float(row.open),
            float(row.high),
            float(row.low),
            float(row.close),
        )
        for row in bars.itertuples(index=False)
    ]
    with duckdb.connect(str(args.duckdb)) as connection:
        before = connection.execute("SELECT COUNT(*) FROM market_bars").fetchone()[0]
        connection.executemany(
            """
            INSERT INTO market_bars
                (symbol, bar_timestamp, bar_interval_seconds, open, high, low, close)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            rows,
        )
        after = connection.execute("SELECT COUNT(*) FROM market_bars").fetchone()[0]
    print(f"Inserted {after - before} new bars into {args.duckdb}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
