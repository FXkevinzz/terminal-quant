"""Record the GEX levels of ES and NQ during the New York session, without the web app.

The X-Ray indicators draw their levels themselves and expose no values, so
the walls, flip, regime and expected move are the ones this project computes
from the ATAS option chain (the open ES and NQ Options Boards). The web app
records them only while it runs; this script does the same on its own, from
the open until shortly after the close, so every session is kept for the
level-reaction study.

Each minute it also builds the live setups from the same dashboard, records
them in the signal ledger and sends the new *operable* ones to Telegram
(app.quant.signal_alerts), so alerts and the forward test work without the web.

    python -m scripts.record_session                 # record until 16:05 NY (weekdays, from 09:15 NY)
    python -m scripts.record_session --once          # one snapshot of each symbol and exit
    python -m scripts.record_session --log data\\clean\\quality\\recorder.log
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NEW_YORK = ZoneInfo("America/New_York")
WINDOW_START = time(9, 15)
WINDOW_END = time(16, 5)
SYMBOLS = ("ES", "NQ")
INTERVAL_SECONDS = 60


def in_window(now: datetime) -> bool:
    """True on weekdays between 09:15 and 16:05 New York."""
    local = now.astimezone(NEW_YORK)
    return local.weekday() < 5 and WINDOW_START <= local.time() < WINDOW_END


async def record_once(service, symbols: tuple[str, ...] = SYMBOLS, alerter=None,
                      alerts: Optional[list[str]] = None) -> dict[str, str]:
    """One forced snapshot per symbol; each failure is reported, not raised."""
    outcome = {}
    for symbol in symbols:
        try:
            dashboard = await service.get(symbol, force=True)
            exposure = dashboard.get("exposure") or {}
            if exposure:
                outcome[symbol] = f"flip {exposure.get('gamma_flip')} · régimen {exposure.get('regime')}"
            else:
                outcome[symbol] = "sin cadena de opciones (¿Options Board abierto?)"
        except Exception as exc:  # ATAS closed or busy: keep going with the next symbol / cycle
            outcome[symbol] = f"error: {type(exc).__name__}: {exc}"[:200]
            continue
        if alerter is not None:
            try:
                sent = await asyncio.to_thread(alerter.process, symbol, dashboard)
                if alerts is not None:
                    alerts.extend(sent)
            except Exception as exc:  # an alert failure never stops the recording
                if alerts is not None:
                    alerts.append(f"error de alerta {symbol}: {type(exc).__name__}: {exc}"[:200])
    return outcome


def guard_watcher():
    """The session guard's Telegram watcher (PARAR and the pause after a loss), if enabled."""
    from app.quant.session_guard import alerts_enabled, default_watcher

    return default_watcher() if alerts_enabled() else None


async def run(once: bool, interval: float, now_fn=lambda: datetime.now(timezone.utc),
              alerts: Optional[list[str]] = None, with_alerts: bool = True) -> tuple[int, dict[str, int]]:
    from app.quant.atas_live import AtasLiveService
    from app.quant.signal_alerts import SignalAlerter

    service = AtasLiveService(record=True)
    alerter = SignalAlerter() if with_alerts else None
    guard = guard_watcher() if with_alerts else None
    cycles, errors = 0, {symbol: 0 for symbol in SYMBOLS}
    while once or in_window(now_fn()):
        outcome = await record_once(service, alerter=alerter, alerts=alerts)
        if guard is not None:
            try:  # pause after a loss / PARAR, also when the web app is closed
                sent = await guard.check_once()
                if alerts is not None:
                    alerts.extend(sent)
            except Exception as exc:
                if alerts is not None:
                    alerts.append(f"error de alerta guardián: {type(exc).__name__}: {exc}"[:200])
        cycles += 1
        for symbol, text in outcome.items():
            if not text.startswith("flip"):
                errors[symbol] += 1
        if once:
            print("; ".join(f"{s}: {t}" for s, t in outcome.items()))
            break
        await asyncio.sleep(interval)
    return cycles, errors


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="One snapshot of each symbol, even outside the session")
    parser.add_argument("--interval", type=float, default=INTERVAL_SECONDS, help="Seconds between snapshots")
    parser.add_argument("--log", type=Path, default=None, help="Append the outcome to this UTF-8 log")
    parser.add_argument("--no-alerts", action="store_true", help="Record only, without signal alerts")
    args = parser.parse_args(argv)

    started = datetime.now(timezone.utc)
    if not args.once and not in_window(started):
        outcome, code = "fuera de la sesión de Nueva York: no se graba", 0
    else:
        alerts: list[str] = []
        cycles, errors = asyncio.run(run(args.once, args.interval, alerts=alerts, with_alerts=not args.no_alerts))
        failed = {s: n for s, n in errors.items() if n}
        sent = sum(1 for a in alerts if a.startswith("⚡"))
        pauses = sum(1 for a in alerts if a.startswith(("⏸", "🧯")))
        alert_errors = [a for a in alerts if a.startswith("error de alerta")]
        outcome = f"{cycles} ciclos grabados · {sent} alerta(s) de señal · {pauses} aviso(s) del guardián" + (
            f"; sin datos en {', '.join(f'{s} ({n})' for s, n in failed.items())}" if failed else ""
        ) + (f"; {len(alert_errors)} error(es) de alerta, último: {alert_errors[-1]}" if alert_errors else "")
        code = 1 if cycles and all(n == cycles for n in errors.values()) else 0
    stamp = f"{started:%Y-%m-%d %H:%M} UTC → {datetime.now(timezone.utc):%H:%M} UTC"
    print(f"{stamp} · {outcome}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} · {outcome}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
