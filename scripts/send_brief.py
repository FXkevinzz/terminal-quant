"""Send the pre-market brief to Telegram.

    python -m scripts.send_brief                     # send the simple pre-market now
    python -m scripts.send_brief --dry-run           # print only
    python -m scripts.send_brief --full              # the long brief (GEX nodes, HAR detail, guard)
    python -m scripts.send_brief --at-ny 09:15       # scheduled: send between 09:15 and
                                                     # 10:00 New York, once per day

``--at-ny`` exists because Windows triggers use local time and New York
changes to daylight saving time: the task fires at both candidate local
hours and only the run that falls in the New York hour sends.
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

from app.ops.data_quality import quality_report_dir  # noqa: E402

NEW_YORK = ZoneInfo("America/New_York")
SEND_WINDOW_MINUTES = 45  # a late catch-up run still sends near the open, not at noon


def sent_marker() -> Path:
    return quality_report_dir() / "brief_last_sent.txt"


def should_send(now: datetime, at_ny: time, last_sent: Optional[str]) -> tuple[bool, str]:
    """Send on weekdays from ``at_ny`` to ``at_ny`` + 45 min (New York) if nothing was sent today."""
    local = now.astimezone(NEW_YORK)
    if local.weekday() >= 5:
        return False, "fin de semana en Nueva York"
    minutes = local.hour * 60 + local.minute - (at_ny.hour * 60 + at_ny.minute)
    if not 0 <= minutes <= SEND_WINDOW_MINUTES:
        return False, (f"en Nueva York son las {local:%H:%M}, fuera de la ventana "
                       f"{at_ny:%H:%M} + {SEND_WINDOW_MINUTES} min")
    if last_sent == local.date().isoformat():
        return False, "ya se envió hoy"
    return True, "hora programada"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print the brief without sending it")
    parser.add_argument("--full", action="store_true", help="Send the long brief instead of the simple pre-market")
    parser.add_argument("--at-ny", type=time.fromisoformat, default=None, help="Only send during this New York hour (HH:MM), once a day")
    parser.add_argument("--log", type=Path, default=None, help="Append the outcome to this UTF-8 log file")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    outcome = []
    if args.at_ny is not None:
        marker = sent_marker()
        last = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
        ok, reason = should_send(now, args.at_ny, last)
        if not ok:
            outcome.append(f"{now:%Y-%m-%d %H:%M} UTC · no se envía: {reason}")
            _finish(outcome, args.log)
            return 0

    if args.full:
        from app.quant.market_brief import collect_brief

        text = asyncio.run(collect_brief())
    else:
        from app.quant.premarket import collect_premarket

        text = asyncio.run(collect_premarket())
    outcome.append(text)
    if not args.dry_run:
        from app.notifications.telegram_service import send_telegram_message

        parts = send_telegram_message(text)
        outcome.append(f"Enviado a Telegram ({parts} mensaje/s).")
        if args.at_ny is not None:
            marker = sent_marker()
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(now.astimezone(NEW_YORK).date().isoformat(), encoding="utf-8")
    _finish(outcome, args.log)
    return 0


def _finish(lines: list[str], log: Optional[Path]) -> None:
    print("\n".join(lines))
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    raise SystemExit(main())
