"""Consistent, verified, rotated backups of every project database.

* DuckDB files are copied with ``ATTACH ... (READ_ONLY)`` + ``COPY FROM
  DATABASE`` into a fresh file, so a backup never captures a half-written
  page (a raw file copy of an open database can).
* SQLite uses its online backup API.
* Every backup is verified by reopening it and comparing row counts table by
  table with the source; a backup that fails verification is reported.
* Backups live outside OneDrive by default (``BACKUP_DIR``, default
  ``%USERPROFILE%/TradingQuantBackups``) and the newest ``keep`` are kept.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import duckdb

from app.storage import db


def default_backup_dir() -> Path:
    raw = os.getenv("BACKUP_DIR", "").strip()
    return Path(raw) if raw else Path.home() / "TradingQuantBackups"


def database_files() -> list[Path]:
    """Every database the platform writes (only the ones that exist)."""
    from app.quant.atas_live import live_db_path

    candidates = [db.SQLITE_DB_PATH, db.DUCKDB_PATH, db.ORDER_FLOW_DUCKDB_PATH, live_db_path()]
    seen, out = set(), []
    for path in candidates:
        resolved = Path(path).resolve()
        if resolved.exists() and resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


@dataclass
class FileBackup:
    source: str
    destination: str
    kind: str
    tables: int
    rows: int
    verified: bool
    seconds: float
    error: Optional[str] = None


@dataclass
class BackupReport:
    directory: str
    created_at: str
    files: list[FileBackup] = field(default_factory=list)
    removed_old: list[str] = field(default_factory=list)
    rotation_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.files) and all(item.verified for item in self.files)


def _duckdb_counts(connection: duckdb.DuckDBPyConnection, catalog: str) -> dict[str, int]:
    tables = connection.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() WHERE database_name = ?", [catalog]
    ).fetchall()
    return {
        f"{schema}.{table}": connection.execute(f'SELECT COUNT(*) FROM "{catalog}"."{schema}"."{table}"').fetchall()[0][0]
        for schema, table in tables
    }


def _backup_duckdb(source: Path, destination: Path, attempts: int = 5) -> FileBackup:
    started = time.perf_counter()
    last_error = None
    for attempt in range(attempts):
        try:
            if destination.exists():
                destination.unlink()
            with duckdb.connect(str(destination)) as connection:
                connection.execute(f"ATTACH '{source.as_posix()}' AS src (READ_ONLY)")
                connection.execute(f"COPY FROM DATABASE src TO \"{destination.stem}\"")
                source_counts = _duckdb_counts(connection, "src")
                copy_counts = _duckdb_counts(connection, destination.stem)
                connection.execute("DETACH src")
            verified = source_counts == copy_counts
            return FileBackup(str(source), str(destination), "duckdb", len(source_counts),
                              sum(source_counts.values()), verified, time.perf_counter() - started,
                              None if verified else "el número de filas no coincide")
        except duckdb.Error as exc:  # e.g. the file is locked by a writer: retry
            last_error = str(exc)
            time.sleep(1 + attempt)
    return FileBackup(str(source), str(destination), "duckdb", 0, 0, False, time.perf_counter() - started, last_error)


def _sqlite_counts(connection: sqlite3.Connection) -> dict[str, int]:
    tables = [row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    return {table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] for table in tables}


def _backup_sqlite(source: Path, destination: Path) -> FileBackup:
    started = time.perf_counter()
    try:
        # sqlite3's context manager only commits; close explicitly so Windows
        # releases the files (otherwise old backups cannot be rotated away).
        src, dst = sqlite3.connect(source), sqlite3.connect(destination)
        try:
            src.backup(dst)
            source_counts, copy_counts = _sqlite_counts(src), _sqlite_counts(dst)
        finally:
            src.close()
            dst.close()
        verified = source_counts == copy_counts
        return FileBackup(str(source), str(destination), "sqlite", len(source_counts), sum(source_counts.values()),
                          verified, time.perf_counter() - started, None if verified else "el número de filas no coincide")
    except sqlite3.Error as exc:
        return FileBackup(str(source), str(destination), "sqlite", 0, 0, False, time.perf_counter() - started, str(exc))


def run_backup(target_root: Optional[Path] = None, *, keep: int = 14, files: Optional[list[Path]] = None) -> BackupReport:
    root = target_root or default_backup_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = root / stamp
    directory.mkdir(parents=True, exist_ok=True)
    report = BackupReport(str(directory), datetime.now(timezone.utc).isoformat())
    used_names: set[str] = set()
    for source in files if files is not None else database_files():
        name = source.name if source.name not in used_names else f"{source.parent.name}_{source.name}"
        used_names.add(name)
        destination = directory / name
        if source.suffix == ".duckdb":
            report.files.append(_backup_duckdb(source, destination))
        else:
            report.files.append(_backup_sqlite(source, destination))
    # Rotation: keep the newest ``keep`` backup folders.
    folders = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name)
    for old in folders[:-keep] if keep > 0 else []:
        try:
            shutil.rmtree(old)
            report.removed_old.append(old.name)
        except OSError as exc:  # report instead of silently keeping old backups
            report.rotation_errors.append(f"{old.name}: {exc}")
    return report


def restore_check(backup_folder: Path) -> dict[str, bool]:
    """Open every file of a backup folder read-only and run a query: can we restore from it?"""
    results = {}
    for path in sorted(backup_folder.iterdir()):
        try:
            if path.suffix == ".duckdb":
                with duckdb.connect(str(path), read_only=True) as connection:
                    connection.execute("SELECT COUNT(*) FROM duckdb_tables()").fetchall()
            else:
                connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
                try:
                    connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
                finally:
                    connection.close()
            results[path.name] = True
        except (duckdb.Error, sqlite3.Error):
            results[path.name] = False
    return results
