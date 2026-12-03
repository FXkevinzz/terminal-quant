"""Seed temporary historical data and run the point-in-time backtester."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import gc
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from zoneinfo import ZoneInfo

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.briefing.schemas import BriefingContext, GammaRegime
from app.quant.backtest_engine import PointInTimeBacktester
from app.storage import db
from app.briefing.reference_context import get_golden_briefing_context_20261106


NEW_YORK = ZoneInfo("America/New_York")
BAR_INTERVAL_SECONDS = 11_700
SAMPLE_OUTCOMES = ("A", "A", "B", "C", "B")


def _session_dates(count: int) -> list[date]:
    dates: list[date] = []
    current = date(2026, 11, 2)
    while len(dates) < count:
        if current.weekday() < 5:
            dates.append(current)
        current += timedelta(days=1)
    return dates


def _build_contexts() -> list[BriefingContext]:
    template = get_golden_briefing_context_20261106()
    contexts: list[BriefingContext] = []

    for index, session_date in enumerate(_session_dates(len(SAMPLE_OUTCOMES))):
        generated_at = datetime.combine(
            session_date, time(8, 45), tzinfo=NEW_YORK
        )
        spx_levels = template.instruments["SPX"].model_copy(
            update={
                "spot": 100.0,
                "spot_ts": generated_at,
                "put_wall_major": 99.0,
                "call_wall_major": 101.0,
            }
        )
        context = template.model_copy(
            update={
                "report_id": f"DEMO-{session_date:%Y%m%d}",
                "generated_at": generated_at,
                "regime": template.regime.model_copy(
                    update={"gamma_regime": GammaRegime.NEGATIVE}
                ),
                "instruments": {
                    **template.instruments,
                    "SPX": spx_levels,
                },
            }
        )
        contexts.append(BriefingContext.model_validate(context.model_dump()))

    return contexts


def _utc_naive(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _bar_values(outcome: str) -> tuple[float, float, float, float]:
    if outcome == "A":
        return 100.0, 101.5, 99.5, 101.0
    if outcome == "B":
        return 100.0, 100.5, 98.5, 99.0
    return 100.0, 100.5, 99.5, 100.0


def _seed_database(duckdb_path: Path, contexts: list[BriefingContext]) -> None:
    interval = timedelta(seconds=BAR_INTERVAL_SECONDS)
    with duckdb.connect(str(duckdb_path)) as connection:
        for context, outcome in zip(contexts, SAMPLE_OUTCOMES, strict=True):
            session_date = context.generated_at.date()
            levels = context.instruments["SPX"]
            snapshot_time = _utc_naive(context.generated_at)
            received_at = _utc_naive(context.generated_at + timedelta(minutes=5))

            connection.execute(
                """
                INSERT INTO gex_snapshots (
                    received_at, unit, version, timestamp, spot, call_wall,
                    put_wall, regime
                ) VALUES (?, 'SPX', 1, ?, ?, ?, ?, ?)
                """,
                [
                    received_at,
                    snapshot_time,
                    levels.spot,
                    levels.call_wall_major,
                    levels.put_wall_major,
                    context.regime.gamma_regime.value,
                ],
            )

            session_open = datetime.combine(
                session_date, time(9, 30), tzinfo=NEW_YORK
            )
            first_bar = _bar_values(outcome)
            quiet_bar = (100.0, 100.5, 99.5, 100.0)
            rows = [
                (
                    "SPX",
                    _utc_naive(session_open + index * interval),
                    BAR_INTERVAL_SECONDS,
                    *bar,
                )
                for index, bar in enumerate((first_bar, quiet_bar))
            ]
            connection.executemany(
                """
                INSERT INTO market_bars (
                    symbol, bar_timestamp, bar_interval_seconds,
                    open, high, low, close
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )


def main() -> None:
    contexts = _build_contexts()
    with tempfile.TemporaryDirectory(prefix="seed_historical_data_") as temp_dir:
        temp_path = Path(temp_dir)
        duckdb_path = temp_path / "clean" / "historical.duckdb"
        with patch.multiple(
            db,
            RAW_DIR=temp_path / "raw",
            CLEAN_DIR=temp_path / "clean",
            SQLITE_DB_PATH=temp_path / "app.db",
            DUCKDB_PATH=duckdb_path,
        ):
            db.init_storage()
            _seed_database(duckdb_path, contexts)

            backtester = PointInTimeBacktester(
                duckdb_path=duckdb_path,
                holdout_ratio=0.20,
                bar_interval_seconds=BAR_INTERVAL_SECONDS,
            )
            result = backtester.run(
                contexts[0].generated_at.date(),
                contexts[-1].generated_at.date(),
            )
            gc.collect()

    print(f"BriefingContext generados: {len(contexts)}")
    print(f"Barras OHLC generadas: {len(contexts) * 2}")
    print(
        "Sesiones: "
        f"{result.loaded_sessions} cargadas, "
        f"{result.training_sessions} entrenamiento, "
        f"{result.holdout_sessions} holdout"
    )
    print(f"Brier Score OOS: {result.oos_brier_score:.4f}")
    for forecast in result.forecasts:
        probabilities = forecast.probabilities
        print(
            f"{forecast.as_of:%Y-%m-%d}: real={forecast.actual_scenario}, "
            f"P(A/B/C)=({probabilities.a:.3f}, {probabilities.b:.3f}, "
            f"{probabilities.c:.3f}), "
            f"Brier={forecast.brier_score:.4f}"
        )


if __name__ == "__main__":
    main()
