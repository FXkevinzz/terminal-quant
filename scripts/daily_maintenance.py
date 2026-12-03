"""Daily maintenance: import ATAS data, back up, check quality, alert.

Steps (each runs even if a previous one failed):
  1. ATAS 1-minute bars of ES and NQ (last 5 days, from a temporary chart that is closed afterwards)
  2. ATAS 15-minute continuous series (~600 days, back-adjusted at rolls)
  3. ATAS trade journal
  3b. End-of-day GEX snapshot (levels + raw option chain) from the open ES and NQ Options Boards
  4. Verified, rotated backup of every database (outside OneDrive by default)
  5. Data-quality checks, saved as JSON (data/clean/quality/)
  6. Telegram alert when something needs attention (--notify; only if configured)

    python -m scripts.daily_maintenance            # run everything, print the summary
    python -m scripts.daily_maintenance --notify   # also send a Telegram alert on problems
    python -m scripts.daily_maintenance --skip-atas  # only backup + quality (ATAS closed)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ops.backup import run_backup  # noqa: E402
from app.ops.data_quality import quality_report_dir, run_quality_checks  # noqa: E402
from app.storage import db  # noqa: E402


@dataclass
class StepResult:
    name: str
    ok: bool
    seconds: float
    message: str


def _run(name: str, action: Callable[[], str]) -> StepResult:
    started = time.perf_counter()
    try:
        return StepResult(name, True, time.perf_counter() - started, action())
    except Exception as exc:  # each step is independent: report and continue
        detail = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        return StepResult(name, False, time.perf_counter() - started, detail[:500])


def step_minute_bars() -> str:
    from scripts.import_atas_history import fetch_history, store

    parts = []
    for symbol in ("ES", "NQ"):
        bars, contract = asyncio.run(fetch_history(symbol, open_chart=True, days=5, close_after=True))
        new, buckets = store(symbol, bars, contract, db.DUCKDB_PATH)
        parts.append(f"{symbol}: {len(bars)} velas leídas, {new} nuevas")
    return "; ".join(parts)


def step_continuous() -> str:
    from scripts.import_atas_history import fetch_continuous, store_continuous

    parts, empty = [], []
    for symbol in ("ES", "NQ"):
        bars, contract = asyncio.run(fetch_continuous(symbol, 15, 600))
        if not bars:  # ATAS answered with nothing (chart not loaded): an error, not an OK with 0 bars
            empty.append(symbol)
            continue
        stored, rolls = store_continuous(symbol, 15, bars, contract, db.DUCKDB_PATH)
        parts.append(f"{symbol}: {stored} velas de 15 min, {len(rolls)} rolls")
    if empty:
        raise RuntimeError(f"ATAS devolvió la serie continua de {', '.join(empty)} vacía; "
                           f"se reintentará en la próxima ejecución ({'; '.join(parts) or 'nada guardado'})")
    return "; ".join(parts)


def step_gex_snapshot() -> str:
    from app.quant.atas_live import record_daily_snapshot

    parts, missing = [], []
    for symbol in ("ES", "NQ"):
        result = asyncio.run(record_daily_snapshot(symbol))
        if not result["options"] or not result["recorded"]:
            missing.append(symbol)
            continue
        parts.append(
            f"{symbol}: {result['options']} opciones · flip {result['gamma_flip'] or '—'} · "
            f"régimen {result['regime']} ({result['regime_confidence']})"
        )
    if missing:
        raise RuntimeError(
            f"sin cadena de {', '.join(missing)}: abre su Options Board en ATAS "
            f"(grabado: {'; '.join(parts) or 'nada'})"
        )
    return "; ".join(parts)


def step_signal_ledger() -> str:
    """Close the day's pending signals with the imported 1-min bars."""
    import duckdb as _duckdb

    from app.quant.auction import group_rth  # noqa: F401 - same session rules
    from app.quant.live_signals import evaluate_ledger, ledger_path, minute_bars

    if not ledger_path().exists():
        return "sin señales registradas"
    bars = {}
    with _duckdb.connect(str(db.DUCKDB_PATH), read_only=True) as connection:
        for symbol in ("ES", "NQ"):
            rows = connection.execute(
                "SELECT epoch(bar_timestamp), open, high, low, close, volume FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = 60 AND bar_timestamp >= now() - INTERVAL 10 DAY "
                "ORDER BY bar_timestamp",
                [symbol],
            ).fetchall()
            bars[symbol] = minute_bars([
                {"time": t, "open": o, "high": h, "low": low, "close": c, "volume": v} for t, o, h, low, c, v in rows
            ])
    closed = evaluate_ledger(bars)
    return f"{closed} señales cerradas con velas de 1 min"


def step_session_review() -> str:
    """Build today's session review with the data just imported and save it for the 18:00 sender."""
    from scripts.send_review import save_review

    saved = save_review()
    return saved


def step_journal() -> str:
    from app.quant.trade_journal import save_trades
    from scripts.import_atas_journal import fetch_journal

    items = asyncio.run(fetch_journal())
    inserted = save_trades(items)
    return f"{len(items)} operaciones leídas, {inserted} nuevas"


def step_daily_context() -> str:
    from app.ingest.daily_context import import_context

    counts = import_context()
    return ", ".join(f"{name} {n} días" for name, n in counts.items())


def step_backup(keep: int) -> str:
    report = run_backup(keep=keep)
    if not report.ok:
        failed = [Path(item.source).name + f" ({item.error})" for item in report.files if not item.verified]
        raise RuntimeError(f"copia no verificada: {failed}")
    rows = sum(item.rows for item in report.files)
    return f"{len(report.files)} bases de datos, {rows} filas verificadas en {report.directory}"


def notify(lines: list[str]) -> str:
    from app.notifications.telegram_service import (
        TelegramConfigurationError,
        send_telegram_message,
    )

    try:
        send_telegram_message("\n".join(lines))
        return "alerta enviada por Telegram"
    except TelegramConfigurationError:
        return "Telegram no configurado: alerta no enviada"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-atas", action="store_true", help="Skip the ATAS import steps")
    parser.add_argument("--notify", action="store_true", help="Send a Telegram alert if something needs attention")
    parser.add_argument("--notify-always", action="store_true", help="Send the Telegram summary every day")
    parser.add_argument("--keep", type=int, default=14, help="Backups to keep")
    parser.add_argument("--log", type=Path, default=None, help="Append the summary to this UTF-8 log file")
    args = parser.parse_args(argv)

    started_at = datetime.now(timezone.utc)
    steps: list[StepResult] = []
    if not args.skip_atas:
        steps.append(_run("ATAS velas 1 min", step_minute_bars))
        steps.append(_run("ATAS serie continua 15 min", step_continuous))
        steps.append(_run("ATAS diario de operaciones", step_journal))
        steps.append(_run("ATAS instantánea GEX", step_gex_snapshot))
        steps.append(_run("Diario de señales (resultados)", step_signal_ledger))
        steps.append(_run("Revisión de la sesión (guardada)", step_session_review))
    steps.append(_run("Contexto diario público (VIX, GEX SPX)", step_daily_context))
    steps.append(_run("Copia de seguridad", lambda: step_backup(args.keep)))
    quality = run_quality_checks()

    summary = {
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "steps": [asdict(step) for step in steps],
        "quality_status": quality.status,
        "quality": [asdict(check) for check in quality.checks],
    }
    out_dir = quality_report_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, indent=1, ensure_ascii=False, default=str)
    (out_dir / f"{started_at:%Y-%m-%d}.json").write_text(payload, encoding="utf-8")
    (out_dir / "latest.json").write_text(payload, encoding="utf-8")

    failed = [step for step in steps if not step.ok]
    lines = [f"Terminal Quant · mantenimiento {started_at:%Y-%m-%d %H:%M} UTC"]
    lines += [f"{'OK' if step.ok else 'FALLO'} {step.name}: {step.message}" for step in steps]
    lines += [f"Calidad de datos: {quality.status.upper()}"]
    lines += [line for line in quality.summary_lines() if not line.startswith("[OK]")]
    needs_attention = bool(failed) or quality.status == "error"
    if args.notify_always or (args.notify and needs_attention):
        lines.append(notify(lines))
    print("\n".join(lines))

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")
    return 1 if needs_attention else 0


if __name__ == "__main__":
    raise SystemExit(main())
