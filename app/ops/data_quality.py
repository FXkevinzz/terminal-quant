"""Daily data-quality checks for every dataset the platform depends on.

Each check returns a status (ok / warning / error), a human message in
Spanish and the numbers behind it. Freshness is measured in *trading
minutes* of the CME equity-index calendar (Sunday 18:00 to Friday 17:00 New
York, with the 17:00-18:00 daily break), so a weekend is never flagged as
missing data. Exchange holidays are not modelled: a holiday can raise a
warning, never an error on its own.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")


@dataclass
class Check:
    name: str
    status: str  # ok | warning | error
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class QualityReport:
    generated_at: str
    status: str
    checks: list[Check]

    def summary_lines(self) -> list[str]:
        icon = {"ok": "OK", "warning": "AVISO", "error": "ERROR"}
        return [f"[{icon[check.status]}] {check.name}: {check.message}" for check in self.checks]


def is_trading_minute(moment: datetime) -> bool:
    local = moment.astimezone(NEW_YORK)
    weekday, hour = local.weekday(), local.hour
    if weekday == 5:
        return False  # Saturday
    if weekday == 6:
        return hour >= 18  # Sunday evening open
    if weekday == 4 and hour >= 17:
        return False  # Friday close
    return hour != 17  # daily maintenance break


def trading_minutes_between(start: datetime, end: datetime, step_minutes: int = 1) -> int:
    if end <= start:
        return 0
    count, moment = 0, start + timedelta(minutes=step_minutes)
    while moment < end:
        if is_trading_minute(moment):
            count += step_minutes
        moment += timedelta(minutes=step_minutes)
    return count


def _worst(statuses: list[str]) -> str:
    return "error" if "error" in statuses else "warning" if "warning" in statuses else "ok"


def check_bars(connection: duckdb.DuckDBPyConnection, symbol: str, interval: int, now: datetime,
               stale_after_minutes: int) -> list[Check]:
    label = f"Velas {interval // 60} min {symbol}"
    rows = connection.execute(
        "SELECT epoch(bar_timestamp), open, high, low, close, volume FROM atas_bars "
        "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp", [symbol, interval]).fetchall()
    if not rows:
        return [Check(label, "error", "no hay datos importados")]
    data = np.array(rows, dtype=float)
    times, o, h, l, c, v = data.T
    checks = []

    last = datetime.fromtimestamp(times[-1], timezone.utc)
    missed = trading_minutes_between(last + timedelta(seconds=interval), now, step_minutes=1 if interval == 60 else 15)
    status = "ok" if missed <= stale_after_minutes else "warning" if missed <= 3 * stale_after_minutes else "error"
    checks.append(Check(f"{label} · actualidad", status,
                        f"última vela {last:%Y-%m-%d %H:%M} UTC; {missed} min de mercado sin importar",
                        {"last_bar": last.isoformat(), "trading_minutes_missing": missed}))

    bad = int(np.sum((h < l) | (c > h + 1e-9) | (c < l - 1e-9) | (o > h + 1e-9) | (o < l - 1e-9) | (c <= 0) | (v < 0)))
    checks.append(Check(f"{label} · OHLC coherente", "ok" if bad == 0 else "error",
                        "sin velas incoherentes" if bad == 0 else f"{bad} velas incoherentes", {"bad_bars": bad}))

    returns = np.diff(np.log(c))
    gaps = np.diff(times)
    intraday = gaps == interval  # consecutive bars, excludes session opens and weekends
    if intraday.sum() > 100:
        scale = np.median(np.abs(returns[intraday])) * 1.4826 or 1e-12
        outliers = int(np.sum(np.abs(returns[intraday]) > 15 * scale))
        share = outliers / intraday.sum()
        # News moves (CPI, FOMC...) are genuine: only an unusual share of jumps is suspicious.
        checks.append(Check(f"{label} · saltos anómalos", "ok" if share < 0.002 else "warning",
                            f"{outliers} saltos > 15 desviaciones robustas ({share:.2%} de las velas; normal en días de noticias)",
                            {"outliers": outliers, "share": share}))

    # Completeness over the last 5 trading days present in the data.
    recent_start = times[-1] - 7 * 86400
    recent = times[times >= recent_start]
    if len(recent) > 1:
        expected = trading_minutes_between(datetime.fromtimestamp(recent[0], timezone.utc),
                                           datetime.fromtimestamp(recent[-1], timezone.utc),
                                           step_minutes=interval // 60) // (interval // 60)
        coverage = len(recent) / max(expected + 1, 1)
        status = "ok" if coverage >= 0.95 else "warning" if coverage >= 0.85 else "error"
        checks.append(Check(f"{label} · cobertura últimos 7 días", status,
                            f"{coverage:.1%} de las velas esperadas ({len(recent)} de ~{expected + 1}); festivos cuentan como huecos",
                            {"coverage": coverage}))
    return checks


def check_market_bars_consistency(connection: duckdb.DuckDBPyConnection) -> Check:
    row = connection.execute(
        """
        SELECT COUNT(*), MAX(ABS(m.close - a.close))
        FROM market_bars m JOIN atas_bars a
          ON a.symbol = m.symbol AND a.bar_timestamp = m.bar_timestamp
         AND a.bar_interval_seconds = m.bar_interval_seconds
        WHERE m.bar_interval_seconds = 900
        """
    ).fetchall()[0]
    count, max_diff = row[0], row[1] or 0.0
    status = "ok" if max_diff < 1e-6 else "warning"
    return Check("market_bars = atas_bars (15 min)", status,
                 f"{count} velas comparadas, diferencia máxima {max_diff:.4f}", {"compared": count, "max_diff": max_diff})


def check_rolls(connection: duckdb.DuckDBPyConnection) -> Check:
    try:
        rows = connection.execute("SELECT symbol, switch_at, observed_gap, carry, residual FROM futures_rolls").fetchall()
    except duckdb.Error:
        return Check("Rolls de la serie continua", "warning", "no hay registro de rolls (importa la serie continua)")
    large = [(s, str(t)[:10], round(r, 2)) for s, t, _, carry, r in rows if carry and abs(r) > 3 * abs(carry)]
    return Check("Rolls de la serie continua", "ok" if not large else "warning",
                 f"{len(rows)} rolls auditados" + ("" if not large else f"; residuos grandes a revisar: {large}"),
                 {"rolls": len(rows)})


def _read_live_db(query: str):
    """Read the live recorder DB; the web may hold it for a moment while it writes."""
    import time as _time

    from app.quant.atas_live import live_db_path

    last_error: Exception | None = None
    for attempt in range(5):
        try:
            with duckdb.connect(str(live_db_path()), read_only=True) as connection:
                return connection.execute(query).fetchall()
        except duckdb.IOException as exc:  # locked by the running API (Windows)
            last_error = exc
            _time.sleep(1 + attempt)
    raise last_error  # type: ignore[misc]


def check_live_recorder(now: datetime) -> Check:
    from app.quant.atas_live import live_db_path

    path = live_db_path()
    if not path.exists():
        return Check("Grabador ATAS en vivo", "warning", "todavía no ha grabado nada (necesita mercado abierto y la web en marcha)")
    try:
        last = _read_live_db("SELECT MAX(market_time) FROM atas_flow")[0][0]
    except duckdb.Error:
        return Check("Grabador ATAS en vivo", "warning", "la base del grabador está en uso por la web: no se pudo leer ahora")
    if last is None:
        return Check("Grabador ATAS en vivo", "warning", "sin lecturas grabadas")
    last = last.replace(tzinfo=timezone.utc)
    missed = trading_minutes_between(last, now)
    status = "ok" if missed <= 30 else "warning" if missed <= 600 else "error"
    return Check("Grabador ATAS en vivo", status, f"última lectura {last:%Y-%m-%d %H:%M} UTC; {missed} min de mercado sin grabar",
                 {"last_record": last.isoformat(), "trading_minutes_missing": missed})


def check_gex_history(now: datetime) -> Check:
    """Raw option-chain archive: the only way to validate GEX later."""
    from app.quant.atas_live import live_db_path

    name = "Historial GEX (cadena de opciones)"
    path = live_db_path()
    if not path.exists():
        return Check(name, "warning", "sin cadenas grabadas: abre el ES Options Board en ATAS antes del mantenimiento")
    try:
        tables = {row[0] for row in _read_live_db("SHOW TABLES")}
        if "atas_option_chain" not in tables:
            return Check(name, "warning", "sin cadenas grabadas todavía")
        days, last = _read_live_db(
            "SELECT COUNT(DISTINCT CAST(market_time AS DATE)), MAX(market_time) FROM atas_option_chain"
        )[0]
    except duckdb.Error:
        return Check(name, "warning", "la base del grabador está en uso por la web: no se pudo leer ahora")
    if not last:
        return Check(name, "warning", "sin cadenas grabadas todavía")
    age = now - last.replace(tzinfo=timezone.utc)
    status = "ok" if age <= timedelta(days=4) else "warning"
    return Check(name, status, f"{days} días con cadena; última {last:%Y-%m-%d %H:%M} UTC (H6 necesita ≥60)",
                 {"days": days, "last": last.isoformat()})


def check_journal(now: datetime) -> Check:
    try:
        with sqlite3.connect(db.SQLITE_DB_PATH) as connection:
            row = connection.execute("SELECT COUNT(*), MAX(imported_at), MAX(close_time) FROM atas_journal_trades").fetchone()
    except sqlite3.Error:
        return Check("Diario de operaciones", "warning", "no se ha importado nunca (scripts/import_atas_journal)")
    count, imported, last_trade = row
    if not imported:
        return Check("Diario de operaciones", "warning", "sin operaciones importadas")
    age = now - datetime.fromisoformat(imported)
    status = "ok" if age <= timedelta(days=3) else "warning"
    return Check("Diario de operaciones", status,
                 f"{count} operaciones; última importación hace {age.days} d {age.seconds // 3600} h; última operación {str(last_trade)[:16]}",
                 {"trades": count, "last_import": imported})


def check_backups(now: datetime, backup_dir: Optional[Path] = None) -> Check:
    from app.ops.backup import default_backup_dir

    root = backup_dir or default_backup_dir()
    folders = sorted(path for path in root.glob("*") if path.is_dir()) if root.exists() else []
    if not folders:
        return Check("Copias de seguridad", "error", f"no hay copias en {root}")
    latest = folders[-1]
    try:
        created = datetime.strptime(latest.name, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return Check("Copias de seguridad", "warning", f"carpeta inesperada {latest.name}")
    age = now - created
    status = "ok" if age <= timedelta(hours=36) else "warning" if age <= timedelta(days=4) else "error"
    return Check("Copias de seguridad", status,
                 f"{len(folders)} copias en {root}; la última hace {age.days} d {age.seconds // 3600} h",
                 {"latest": latest.name, "count": len(folders)})


def check_onedrive() -> Check:
    inside = "onedrive" in str(db.PROJECT_ROOT).lower()
    return Check("Ubicación de los datos", "warning" if inside else "ok",
                 "el proyecto está dentro de OneDrive: excluye data/ de la sincronización para no corromper las bases de datos"
                 if inside else "fuera de OneDrive")


def run_quality_checks(now: Optional[datetime] = None, backup_dir: Optional[Path] = None) -> QualityReport:
    now = now or datetime.now(timezone.utc)
    checks: list[Check] = []
    path = db.DUCKDB_PATH
    if Path(path).exists():
        with duckdb.connect(str(path), read_only=True) as connection:
            tables = {row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
            if "atas_bars" in tables:
                for symbol in ("ES", "NQ"):
                    checks += check_bars(connection, symbol, 60, now, stale_after_minutes=24 * 60)
                    checks += check_bars(connection, symbol, 900, now, stale_after_minutes=24 * 60)
                checks.append(check_market_bars_consistency(connection))
                checks.append(check_rolls(connection))
            else:
                checks.append(Check("Velas de ATAS", "error", "no existe la tabla atas_bars"))
    else:
        checks.append(Check("Base de datos analítica", "error", f"no existe {path}"))
    checks += [check_live_recorder(now), check_gex_history(now), check_journal(now), check_backups(now, backup_dir), check_onedrive()]
    return QualityReport(now.isoformat(), _worst([check.status for check in checks]), checks)


def quality_report_dir() -> Path:
    raw = os.getenv("QUALITY_REPORT_DIR", "").strip()
    return Path(raw) if raw else db.CLEAN_DIR / "quality"
