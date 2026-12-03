import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ops.backup import restore_check, run_backup
from app.ops.data_quality import (
    check_backups,
    check_bars,
    is_trading_minute,
    run_quality_checks,
    trading_minutes_between,
)
from scripts import daily_maintenance
from scripts.import_atas_history import ATAS_BARS_SCHEMA


def _make_databases(tmp_path: Path) -> list[Path]:
    duck = tmp_path / "a.duckdb"
    with duckdb.connect(str(duck)) as connection:
        connection.execute("CREATE TABLE t (x INTEGER)")
        connection.execute("INSERT INTO t SELECT * FROM range(1000)")
    lite = tmp_path / "b.db"
    with sqlite3.connect(lite) as connection:
        connection.execute("CREATE TABLE u (y INTEGER)")
        connection.executemany("INSERT INTO u VALUES (?)", [(i,) for i in range(50)])
    return [duck, lite]


def test_backup_is_verified_rotated_and_restorable(tmp_path):
    files = _make_databases(tmp_path)
    root = tmp_path / "backups"
    import time as _time

    for _ in range(3):
        report = run_backup(root, keep=2, files=files)
        assert report.ok
        assert report.rotation_errors == []
        assert {item.rows for item in report.files} == {1000, 50}
        _time.sleep(1.1)  # folder names have one-second resolution
    folders = sorted(path for path in root.iterdir() if path.is_dir())
    assert len(folders) == 2
    assert all(restore_check(folders[-1]).values())


def test_backup_reports_a_broken_source(tmp_path):
    broken = tmp_path / "broken.duckdb"
    broken.write_bytes(b"not a database")
    report = run_backup(tmp_path / "backups", keep=3, files=[broken])
    assert not report.ok and report.files[0].error


def test_cme_trading_calendar():
    ny = lambda *args: datetime(*args).replace(tzinfo=timezone(timedelta(hours=-5)))  # EST
    assert is_trading_minute(ny(2026, 12, 1, 10, 0))  # Tuesday
    assert not is_trading_minute(ny(2026, 12, 1, 17, 30))  # daily break
    assert not is_trading_minute(ny(2026, 12, 5, 12, 0))  # Saturday
    assert not is_trading_minute(ny(2026, 12, 4, 17, 30))  # Friday after the close
    assert is_trading_minute(ny(2026, 12, 6, 18, 30))  # Sunday open
    # Friday 17:00 -> Sunday 18:00: no trading minutes are missing.
    assert trading_minutes_between(ny(2026, 12, 4, 17, 0), ny(2026, 12, 6, 18, 0)) == 0
    assert trading_minutes_between(ny(2026, 12, 1, 10, 0), ny(2026, 12, 1, 11, 0)) == 59


def _bars_db(tmp_path, last: datetime, bad: bool = False):
    path = tmp_path / "h.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        rows = []
        for i in range(300):
            moment = (last - timedelta(minutes=299 - i)).replace(tzinfo=None)
            high, low = (99.0, 101.0) if bad and i == 10 else (101.0, 99.0)
            rows.append(("ES", moment, 60, 100.0, high, low, 100.0 + (i % 2) * 0.25, 10, 5, 5, 0, 0, 0, 1, "ESZ6"))
        connection.executemany("INSERT INTO atas_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return duckdb.connect(str(path), read_only=True)


def test_check_bars_freshness_and_coherence(tmp_path):
    now = datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc)  # Wednesday 11:00 NY
    connection = _bars_db(tmp_path, now - timedelta(minutes=5))
    checks = {c.name.split("· ")[1]: c for c in check_bars(connection, "ES", 60, now, stale_after_minutes=60)}
    assert checks["actualidad"].status == "ok"
    assert checks["OHLC coherente"].status == "ok"
    connection.close()

    stale = _bars_db(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, now - timedelta(days=2), bad=True)
    checks = {c.name.split("· ")[1]: c for c in check_bars(stale, "ES", 60, now, stale_after_minutes=60)}
    assert checks["actualidad"].status == "error"
    assert checks["OHLC coherente"].status == "error"
    stale.close()


def test_backup_freshness_check(tmp_path):
    now = datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc)
    assert check_backups(now, tmp_path / "none").status == "error"
    (tmp_path / "b" / "20261202T120000Z").mkdir(parents=True)
    assert check_backups(now, tmp_path / "b").status == "ok"
    assert check_backups(now + timedelta(days=10), tmp_path / "b").status == "error"


def test_daily_maintenance_without_atas_writes_report(tmp_path):
    log = tmp_path / "logs" / "maintenance.log"
    code = daily_maintenance.main(["--skip-atas", "--log", str(log)])
    assert "Copia de seguridad" in log.read_text(encoding="utf-8")
    report_dir = Path(os.environ["QUALITY_REPORT_DIR"])
    latest = json.loads((report_dir / "latest.json").read_text(encoding="utf-8"))
    # --skip-atas keeps the steps that do not need ATAS: public daily context (no network in tests) and backup
    assert [step["name"] for step in latest["steps"]] == ["Contexto diario público (VIX, GEX SPX)", "Copia de seguridad"]
    assert latest["steps"][1]["ok"] is True
    assert code in (0, 1)  # 1 if a step or a quality check fails (no market data nor network in tests)
    data = TestClient(api_main.app).get("/api/health/data").json()
    assert data["maintenance"]["steps"][-1]["name"] == "Copia de seguridad"
    assert {check["name"] for check in data["checks"]} >= {"Copias de seguridad", "Diario de operaciones"}


def test_quality_report_runs_on_empty_environment():
    report = run_quality_checks()
    assert report.status in ("warning", "error")
    assert report.checks


def test_live_checks_survive_a_locked_recorder_db(monkeypatch):
    from app.ops import data_quality
    from app.quant.atas_live import init_live_storage

    init_live_storage()

    def locked(query):
        raise duckdb.IOException("El proceso no tiene acceso al archivo")

    monkeypatch.setattr(data_quality, "_read_live_db", locked)
    now = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
    for check in (data_quality.check_live_recorder(now), data_quality.check_gex_history(now)):
        assert check.status == "warning" and "en uso por la web" in check.message
