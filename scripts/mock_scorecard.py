"""Persist mock trades and print the Brier score for the stored history."""

import gc
import sys
sys.path.insert(0, ".")

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from unittest.mock import patch

from app.quant.journal import Scorecard, TradeRecord
from app.storage import db


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mock_scorecard_") as temp_dir:
        temp_path = Path(temp_dir)
        with patch.multiple(
            db,
            RAW_DIR=temp_path / "raw",
            CLEAN_DIR=temp_path / "clean",
            SQLITE_DB_PATH=temp_path / "app.db",
            DUCKDB_PATH=temp_path / "clean" / "historical.duckdb",
        ):
            db.init_storage()

            now = datetime.now(timezone.utc)
            mock_trades = [
                TradeRecord(
                    entry_time=now + timedelta(minutes=index),
                    instrument=instrument,
                    scenario=scenario,
                    probability=probability,
                    result=result,
                    pnl=pnl,
                )
                for index, (instrument, scenario, probability, result, pnl) in enumerate([
                    ("MNQ", "A", 0.8, "winner", 120.0),
                    ("MES", "B", 0.6, "loser", -60.0),
                    ("MNQ", "C", 0.5, "winner", 80.0),
                    ("MES", "A", 0.9, "winner", 150.0),
                    ("MNQ", "B", 0.4, "loser", -40.0),
                ])
            ]

            for trade in mock_trades:
                db.save_trade_record(trade)

            trades = db.get_trade_records()
            brier_score = Scorecard(trades).brier_score()

            print(f"Trades in database: {len(trades)}")
            print(
                f"Brier Score: {brier_score:.4f}"
                if brier_score is not None
                else "Brier Score: N/A"
            )
            gc.collect()


if __name__ == "__main__":
    main()
