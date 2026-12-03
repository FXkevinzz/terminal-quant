"""
Storage layer:
1. Raw inmutable storage (data/raw/)
2. Columnar OLAP with DuckDB (data/clean/historical.duckdb)
3. Relational operational state with SQLite (data/app.db)
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import List, Optional
import duckdb

from app.quant.journal import TradeRecord


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    """Resolve a storage path from the environment, relative to the project root.

    Relative values resolve against the project root rather than the current
    working directory, so scripts and the API use the same files wherever
    they are launched from.
    """
    raw_value = os.getenv(name, "").strip()
    path = Path(raw_value) if raw_value else default
    return path if path.is_absolute() else PROJECT_ROOT / path


RAW_DIR = _env_path("DATA_RAW_DIR", Path("data/raw"))
CLEAN_DIR = _env_path("DATA_CLEAN_DIR", Path("data/clean"))
SQLITE_DB_PATH = _env_path("SQLITE_DB_PATH", Path("data/app.db"))
DUCKDB_PATH = _env_path("DUCKDB_PATH", CLEAN_DIR / "historical.duckdb")
# Order-flow ticks/DOM written by the ATAS UDP listener live in a separate file.
ORDER_FLOW_DUCKDB_PATH = _env_path(
    "ORDER_FLOW_DUCKDB_PATH", Path("data/historical.duckdb")
)


SIGNAL_JOURNAL_SCHEMA = """
    CREATE TABLE IF NOT EXISTS signal_journal (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        recorded_at     TEXT NOT NULL,
        strategy        TEXT NOT NULL,
        symbol          TEXT NOT NULL,
        direction       TEXT NOT NULL CHECK (direction IN ('long', 'short')),
        signal_bar_time TEXT NOT NULL,
        confirmed       INTEGER NOT NULL CHECK (confirmed IN (0, 1)),
        message         TEXT NOT NULL,
        metrics_json    TEXT,
        UNIQUE (strategy, symbol, direction, signal_bar_time)
    )
"""


def init_storage():
    """
    Ensures directories exist and initializes SQLite and DuckDB schemas.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # Init SQLite tables
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS briefings (
                report_id TEXT PRIMARY KEY,
                generated_at TEXT NOT NULL,
                session TEXT NOT NULL,
                status TEXT NOT NULL, -- draft, reviewed, approved, sent, failed_validation
                bias_label TEXT NOT NULL,
                bias_score INTEGER NOT NULL,
                confidence INTEGER NOT NULL,
                context_json TEXT NOT NULL,
                rendered_markdown TEXT,
                rendered_compact TEXT,
                reviewed_by TEXT,
                approved_at TEXT,
                sent_at TEXT,
                validation_errors TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                report_id TEXT,
                user TEXT,
                details TEXT
            )
            """
        )
        # --- Phase 5 tables ---
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_outcomes (
                report_id          TEXT PRIMARY KEY,
                session_date       TEXT NOT NULL,
                session_type       TEXT NOT NULL,
                spx_open           REAL,
                spx_close          REAL,
                actual_change_pct  REAL,
                scenario_triggered TEXT,
                targets_hit        TEXT,
                implied_move_actual REAL,
                bias_direction_correct INTEGER,
                r_multiple_achieved REAL,
                created_at         TEXT DEFAULT (datetime('now'))
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scorecard_metrics (
                as_of_date         TEXT PRIMARY KEY,
                hit_rate_7d        REAL,
                hit_rate_30d       REAL,
                hit_rate_all       REAL,
                brier_score_7d     REAL,
                brier_score_30d    REAL,
                expected_value_r   REAL,
                wilson_ci_low_30d  REAL,
                wilson_ci_high_30d REAL,
                n_7d               INTEGER,
                n_30d              INTEGER,
                n_all              INTEGER,
                created_at         TEXT DEFAULT (datetime('now'))
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_records (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_time         TEXT NOT NULL,
                instrument         TEXT NOT NULL CHECK (length(instrument) > 0),
                scenario           TEXT NOT NULL CHECK (scenario IN ('A', 'B', 'C')),
                probability       REAL NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
                result             TEXT NOT NULL CHECK (result IN ('winner', 'loser')),
                pnl                REAL NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analog_library (
                query_hash         TEXT NOT NULL,
                tier               TEXT NOT NULL,
                criteria           TEXT NOT NULL,
                sample_size        INTEGER,
                effective_n        REAL,
                base_rate          REAL,
                ci_low             REAL,
                ci_high            REAL,
                horizon            TEXT,
                as_of_date         TEXT NOT NULL,
                created_at         TEXT DEFAULT (datetime('now')),
                PRIMARY KEY (query_hash, as_of_date)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS peer_comparisons (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                session_date       TEXT NOT NULL,
                report_id          TEXT,
                senior_trader_name TEXT,
                senior_analysis_text TEXT,
                senior_bias        TEXT,
                confluence_score   REAL,
                shared_levels      TEXT,
                divergences        TEXT,
                created_at         TEXT DEFAULT (datetime('now'))
            )
        """)
        cursor.execute(SIGNAL_JOURNAL_SCHEMA)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS active_context (
                id                 INTEGER PRIMARY KEY CHECK (id = 1),
                saved_at           TEXT NOT NULL,
                context_json       TEXT NOT NULL
            )
        """)
        conn.commit()

    init_duckdb_storage()


def save_active_context(context_json: str) -> None:
    """Persist the API's working BriefingContext so it survives restarts."""
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO active_context (id, saved_at, context_json)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                saved_at = excluded.saved_at,
                context_json = excluded.context_json
            """,
            (datetime.now(timezone.utc).isoformat(), context_json),
        )


def load_active_context() -> Optional[str]:
    """Return the saved working BriefingContext JSON, if any."""
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        row = conn.execute(
            "SELECT context_json FROM active_context WHERE id = 1"
        ).fetchone()
    return row[0] if row else None


def init_duckdb_storage(database_path: Optional[Path] = None) -> None:
    """Create or migrate the DuckDB tables used by historical analytics."""
    target_path = database_path or DUCKDB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    duck_conn = duckdb.connect(str(target_path))
    try:
        duck_conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gex_snapshots (
                received_at TIMESTAMP,
                unit VARCHAR,
                version INTEGER,
                timestamp TIMESTAMP,
                spot DOUBLE,
                call_wall DOUBLE,
                put_wall DOUBLE,
                zero_dex DOUBLE,
                regime VARCHAR,
                expected_move_sigma DOUBLE,
                iv_percentile DOUBLE,
                net_gamma DOUBLE,
                raw_payload VARCHAR,
                gamma_flip DOUBLE
            )
            """
        )
        snapshot_columns = {
            row[1]
            for row in duck_conn.execute(
                "PRAGMA table_info('gex_snapshots')"
            ).fetchall()
        }
        if "gamma_flip" not in snapshot_columns:
            duck_conn.execute(
                "ALTER TABLE gex_snapshots ADD COLUMN gamma_flip DOUBLE"
            )

        duck_conn.execute(
            """
            CREATE TABLE IF NOT EXISTS market_bars (
                symbol          VARCHAR NOT NULL,
                bar_timestamp   TIMESTAMP NOT NULL,
                bar_interval_seconds INTEGER NOT NULL CHECK (bar_interval_seconds > 0),
                open            DOUBLE NOT NULL,
                high            DOUBLE NOT NULL,
                low             DOUBLE NOT NULL,
                close           DOUBLE NOT NULL,
                CHECK (high >= low AND high >= open AND high >= close
                       AND low <= open AND low <= close),
                PRIMARY KEY (symbol, bar_timestamp, bar_interval_seconds)
            )
            """
        )
        bar_columns = {
            row[1]
            for row in duck_conn.execute("PRAGMA table_info('market_bars')").fetchall()
        }
        if "bar_interval_seconds" not in bar_columns:
            duck_conn.execute(
                "ALTER TABLE market_bars ADD COLUMN bar_interval_seconds INTEGER"
            )
    finally:
        duck_conn.close()


def save_trade_record(trade: TradeRecord) -> None:
    """Persist a validated trade record in the SQLite operational database."""
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO trade_records (
                entry_time, instrument, scenario, probability, result, pnl
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                trade.entry_time.isoformat(),
                trade.instrument,
                trade.scenario,
                trade.probability,
                trade.result,
                trade.pnl,
            ),
        )


def get_trade_records() -> List[TradeRecord]:
    """Load all persisted trade records in insertion order."""
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT entry_time, instrument, scenario, probability, result, pnl
            FROM trade_records
            ORDER BY id
            """
        ).fetchall()

    return [
        TradeRecord(
            entry_time=datetime.fromisoformat(entry_time),
            instrument=instrument,
            scenario=scenario,
            probability=probability,
            result=result,
            pnl=pnl,
        )
        for entry_time, instrument, scenario, probability, result, pnl in rows
    ]


def save_raw_snapshot(source: str, identifier: str, payload: str) -> Path:
    """
    Saves an inmutable raw snapshot to disk with UTC timestamp.
    Path: data/raw/{source}/{YYYY-MM-DD}/{timestamp}_{identifier}.raw
    """
    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    ts_str = now.strftime("%Y%m%dT%H%M%SZ")

    target_dir = RAW_DIR / source / date_str
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in identifier)
    file_path = target_dir / f"{ts_str}_{safe_id}.raw"

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(payload)

    return file_path
