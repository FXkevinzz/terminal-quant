"""Import gex-backtest-v1 JSON and run a point-in-time backtest."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.quant.backtest_engine import (
    PointInTimeBacktester,
    ScenarioForecastRecord,
    ScenarioLabel,
)
from app.storage import db


DEFAULT_INPUT = Path("data/raw/gex-observations-NQ-2026-11-09.json")
NEW_YORK = ZoneInfo("America/New_York")
SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)
REGULAR_SESSION_SECONDS = 6 * 60 * 60 + 30 * 60
REGIME_MAP = {
    "negative": "negative",
    "negative gex": "negative",
    "neutral": "neutral",
    "neutral gex": "neutral",
    "positive": "positive",
    "positive gex": "positive",
}


@dataclass(frozen=True)
class GexObservation:
    timestamp: datetime
    spot: float
    call_wall: float
    put_wall: float
    gamma_flip: float | None
    regime: str
    raw_payload: str


@dataclass(frozen=True)
class SyntheticBar:
    symbol: str
    timestamp: datetime
    interval_seconds: int
    open: float
    high: float
    low: float
    close: float


def _positive_number(
    value: Any, field: str, *, optional: bool = False
) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a numeric value.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be a finite positive number.")
    return number


def _required_positive_number(value: Any, field: str) -> float:
    number = _positive_number(value, field)
    if number is None:
        raise ValueError(f"{field} is required.")
    return number


def _parse_utc_timestamp(value: Any, row_number: int) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"Row {row_number}: datetime_utc must be a string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: invalid datetime_utc.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Row {row_number}: datetime_utc must include a UTC offset.")
    return parsed.astimezone(timezone.utc)


def load_dataset(path: Path) -> tuple[str, list[GexObservation]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON input {path}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("schema") != "gex-backtest-v1":
        raise ValueError("Input must be an object with schema 'gex-backtest-v1'.")
    symbol = payload.get("symbol")
    rows = payload.get("rows")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("The dataset must declare a non-empty top-level symbol.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The dataset must contain a non-empty rows array.")
    if payload.get("count") != len(rows):
        raise ValueError(
            f"Declared count {payload.get('count')} does not match {len(rows)} rows."
        )

    observations: list[GexObservation] = []
    seen_timestamps: set[datetime] = set()
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {row_number} must be a JSON object.")
        timestamp = _parse_utc_timestamp(row.get("datetime_utc"), row_number)
        if timestamp in seen_timestamps:
            raise ValueError(f"Duplicate observation timestamp at row {row_number}.")
        seen_timestamps.add(timestamp)

        raw_regime = row.get("regime")
        if not isinstance(raw_regime, str) or raw_regime.strip().lower() not in REGIME_MAP:
            raise ValueError(f"Row {row_number}: unsupported GEX regime {raw_regime!r}.")

        gamma_flip = _positive_number(
            row.get("gamma_flip"), "gamma_flip", optional=True
        )
        observations.append(
            GexObservation(
                timestamp=timestamp,
                spot=_required_positive_number(row.get("spot"), "spot"),
                call_wall=_required_positive_number(
                    row.get("call_wall"), "call_wall"
                ),
                put_wall=_required_positive_number(
                    row.get("put_wall"), "put_wall"
                ),
                gamma_flip=gamma_flip,
                regime=REGIME_MAP[raw_regime.strip().lower()],
                raw_payload=json.dumps(
                    row, sort_keys=True, separators=(",", ":"), allow_nan=False
                ),
            )
        )

    observations.sort(key=lambda observation: observation.timestamp)
    return symbol.strip().upper(), observations


def aggregate_spot_bars(
    symbol: str,
    observations: list[GexObservation],
    interval_minutes: int,
) -> tuple[list[SyntheticBar], dict[date, int]]:
    interval_seconds = interval_minutes * 60
    if interval_seconds <= 0 or REGULAR_SESSION_SECONDS % interval_seconds:
        raise ValueError(
            "The bar interval must divide the 6.5-hour regular session evenly."
        )

    buckets: dict[tuple[date, int], list[GexObservation]] = defaultdict(list)
    for observation in observations:
        local_time = observation.timestamp.astimezone(NEW_YORK)
        session_date = local_time.date()
        session_start = datetime.combine(session_date, SESSION_OPEN, tzinfo=NEW_YORK)
        session_end = datetime.combine(session_date, SESSION_CLOSE, tzinfo=NEW_YORK)
        if not session_start <= local_time < session_end:
            continue
        bucket_index = int(
            (local_time - session_start).total_seconds() // interval_seconds
        )
        buckets[(session_date, bucket_index)].append(observation)

    expected_bars = REGULAR_SESSION_SECONDS // interval_seconds
    bars: list[SyntheticBar] = []
    coverage: dict[date, int] = defaultdict(int)
    for (session_date, bucket_index), points in sorted(buckets.items()):
        points.sort(key=lambda point: point.timestamp)
        session_start = datetime.combine(session_date, SESSION_OPEN, tzinfo=NEW_YORK)
        bar_time = session_start + timedelta(seconds=bucket_index * interval_seconds)
        prices = [point.spot for point in points]
        bars.append(
            SyntheticBar(
                symbol=symbol,
                timestamp=bar_time.astimezone(timezone.utc).replace(tzinfo=None),
                interval_seconds=interval_seconds,
                open=prices[0],
                high=max(prices),
                low=min(prices),
                close=prices[-1],
            )
        )
        coverage[session_date] += 1

    return bars, dict(coverage)


def _store_dataset(
    duckdb_path: Path,
    symbol: str,
    observations: list[GexObservation],
    bars: list[SyntheticBar],
) -> tuple[int, int]:
    db.init_duckdb_storage(duckdb_path)
    connection = duckdb.connect(str(duckdb_path))
    try:
        before_snapshots = connection.execute(
            "SELECT COUNT(*) FROM gex_snapshots"
        ).fetchone()[0]
        before_bars = connection.execute(
            "SELECT COUNT(*) FROM market_bars"
        ).fetchone()[0]
        connection.execute("BEGIN TRANSACTION")

        for observation in observations:
            timestamp = observation.timestamp.replace(tzinfo=None)
            raw_payload = json.dumps(
                {
                    "source_schema": "gex-backtest-v1",
                    "received_at_policy": "datetime_utc_assumed_as_received",
                    "record": json.loads(observation.raw_payload),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            connection.execute(
                """
                INSERT INTO gex_snapshots (
                    received_at, unit, version, timestamp, spot, call_wall,
                    put_wall, regime, raw_payload, gamma_flip
                )
                SELECT ?, ?, 1, ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM gex_snapshots
                    WHERE UPPER(unit) = ? AND timestamp = ?
                )
                """,
                [
                    timestamp,
                    symbol,
                    timestamp,
                    observation.spot,
                    observation.call_wall,
                    observation.put_wall,
                    observation.regime,
                    raw_payload,
                    observation.gamma_flip,
                    symbol,
                    timestamp,
                ],
            )

        for bar in bars:
            connection.execute(
                """
                INSERT INTO market_bars (
                    symbol, bar_timestamp, bar_interval_seconds,
                    open, high, low, close
                )
                SELECT ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM market_bars
                    WHERE UPPER(symbol) = UPPER(?)
                      AND bar_timestamp = ?
                      AND bar_interval_seconds = ?
                )
                """,
                [
                    bar.symbol,
                    bar.timestamp,
                    bar.interval_seconds,
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.symbol,
                    bar.timestamp,
                    bar.interval_seconds,
                ],
            )
        connection.execute("COMMIT")
        after_snapshots = connection.execute(
            "SELECT COUNT(*) FROM gex_snapshots"
        ).fetchone()[0]
        after_bars = connection.execute(
            "SELECT COUNT(*) FROM market_bars"
        ).fetchone()[0]
        return after_snapshots - before_snapshots, after_bars - before_bars
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _hit_rate(forecasts: list[ScenarioForecastRecord]) -> float | None:
    if not forecasts:
        return None
    hits = 0
    for forecast in forecasts:
        predicted: ScenarioLabel = max(
            ("A", "B", "C"),
            key=forecast.probabilities.for_scenario,
        )
        hits += predicted == forecast.actual_scenario
    return hits / len(forecasts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--duckdb", type=Path, default=db.DUCKDB_PATH)
    parser.add_argument(
        "--bar-interval-minutes",
        type=int,
        choices=(10, 15),
        default=15,
        help="Synthetic OHLC grouping interval (default: 15 minutes).",
    )
    parser.add_argument(
        "--assume-event-time-as-received",
        action="store_true",
        help=(
            "Explicitly assume datetime_utc is also when the snapshot became "
            "available; this dataset does not include received_at."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write validated snapshots and synthetic bars to DuckDB, then backtest.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if not args.assume_event_time_as_received:
        raise SystemExit(
            "This file has no received_at field. Re-run with "
            "--assume-event-time-as-received to confirm the documented assumption."
        )

    symbol, observations = load_dataset(args.input)
    bars, coverage = aggregate_spot_bars(
        symbol, observations, args.bar_interval_minutes
    )
    expected_bars = REGULAR_SESSION_SECONDS // (args.bar_interval_minutes * 60)
    session_dates = sorted(coverage)
    if not session_dates:
        raise ValueError("No observations fall within an NY regular session.")

    print(f"JSON validated: {len(observations)} snapshots for {symbol}.")
    print("Point-in-time assumption: received_at = datetime_utc (zero latency).")
    print(
        f"Synthetic bars: {len(bars)} at {args.bar_interval_minutes} minutes; "
        f"{expected_bars} expected per session."
    )
    for session_date in session_dates:
        count = coverage[session_date]
        print(
            f"{session_date}: {count}/{expected_bars} bars "
            f"({'complete' if count == expected_bars else 'incomplete; backtester will exclude'})"
        )

    if not args.apply:
        print("Dry run only. Re-run with --apply to write and execute the backtest.")
        return

    inserted_snapshots, inserted_bars = _store_dataset(
        args.duckdb, symbol, observations, bars
    )
    print(
        f"Inserted {inserted_snapshots} new snapshots and "
        f"{inserted_bars} new synthetic bars into {args.duckdb}."
    )
    backtester = PointInTimeBacktester(
        duckdb_path=args.duckdb,
        holdout_ratio=0.20,
        bar_interval_seconds=args.bar_interval_minutes * 60,
    )
    result = backtester.run(session_dates[0], session_dates[-1])
    hit_rate = _hit_rate(result.forecasts)
    print(
        f"Point-in-time: {result.loaded_sessions} loaded, "
        f"{result.excluded_sessions} excluded, "
        f"{result.training_sessions} training, "
        f"{result.holdout_sessions} holdout forecasts."
    )
    print(f"OOS Brier Score: {result.oos_brier_score:.4f}")
    print(
        f"OOS hit rate: {hit_rate:.1%}"
        if hit_rate is not None
        else "OOS hit rate: N/A (no holdout forecasts)"
    )
    print(f"Evaluated trades: {len(result.forecasts)} scenario forecasts (not executions).")
    skill = result.skill
    if skill is not None:
        def _fmt(value):
            return "N/A" if value is None else f"{value:+.3f}"

        print(
            f"Brier refs: uniform {skill.uniform_brier:.4f}, "
            f"climatology {skill.climatology_brier:.4f}"
        )
        print(
            f"Skill vs uniform {_fmt(skill.skill_vs_uniform)}, "
            f"vs climatology {_fmt(skill.skill_vs_climatology)}"
        )
        low, high = skill.improvement_vs_climatology_ci_95
        print(f"Improvement vs climatology, 95% bootstrap CI: [{low:+.4f}, {high:+.4f}]")
        if not skill.sufficient_sample:
            print(
                f"WARNING: {len(result.forecasts)} holdout forecasts < "
                f"{skill.min_holdout_for_inference}; no statistical conclusion is possible."
            )


if __name__ == "__main__":
    main()
