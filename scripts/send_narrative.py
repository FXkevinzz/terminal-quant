"""Send the narrative of the New York session so far (30-minute blocks) to Telegram.

    python -m scripts.send_narrative                    # build it now and send it
    python -m scripts.send_narrative --dry-run          # print only
    python -m scripts.send_narrative --at-local 12:30   # scheduled: send from 12:30 to 13:30
                                                        # (this computer's clock), once per weekday

ATAS must be open (live 1-minute bars); the GEX regime comes from the session
recorder (scripts.record_session).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ops.data_quality import quality_report_dir  # noqa: E402

SEND_WINDOW_MINUTES = 60


def sent_marker() -> Path:
    return quality_report_dir() / "narrative_last_sent.txt"


def should_send(now_local: datetime, at_local: time, last_sent: Optional[str]) -> tuple[bool, str]:
    """Weekdays, from ``at_local`` to ``at_local`` + 60 min of this computer's clock, once a day."""
    if now_local.weekday() >= 5:
        return False, "fin de semana"
    minutes = now_local.hour * 60 + now_local.minute - (at_local.hour * 60 + at_local.minute)
    if not 0 <= minutes <= SEND_WINDOW_MINUTES:
        return False, f"son las {now_local:%H:%M}, fuera de la ventana {at_local:%H:%M} + {SEND_WINDOW_MINUTES} min"
    if last_sent == now_local.date().isoformat():
        return False, "ya se envió hoy"
    return True, "hora programada"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print without sending")
    parser.add_argument("--at-local", type=time.fromisoformat, default=None,
                        help="Only send from this local time (HH:MM) for an hour, once a day")
    parser.add_argument("--log", type=Path, default=None, help="Append the outcome to this UTF-8 log file")
    args = parser.parse_args(argv)

    now_local = datetime.now().astimezone()
    stamp = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"
    if args.at_local is not None:
        marker = sent_marker()
        last = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
        ok, reason = should_send(now_local, args.at_local, last)
        if not ok:
            _finish([f"{stamp} · no se envía: {reason}"], args.log)
            return 0

    from app.quant.day_narrative import collect_narrative

    text = asyncio.run(collect_narrative())
    lines = [text]
    code = 0
    if not args.dry_run:
        from app.notifications.telegram_service import send_telegram_message

        try:
            parts = send_telegram_message(text)
            lines.append(f"{stamp} · enviada a Telegram ({parts} mensaje/s).")
            if args.at_local is not None:
                marker = sent_marker()
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(now_local.date().isoformat(), encoding="utf-8")
        except Exception as exc:  # Telegram unreachable: non-zero exit so the task can retry
            lines.append(f"{stamp} · error al enviar: {type(exc).__name__}: {exc}")
            code = 1
    _finish(lines, args.log)
    return code


def _finish(lines: list[str], log: Optional[Path]) -> None:
    print("\n".join(lines))
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    raise SystemExit(main())
