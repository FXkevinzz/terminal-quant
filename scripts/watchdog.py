"""Check the automation and tell Telegram what fails (and what recovers).

    python -m scripts.watchdog                # check, send changes, keep the state
    python -m scripts.watchdog --dry-run      # print the open problems only

Run every 15 minutes by "TradingQuant - Vigilante" (scripts/install_watchdog_task.ps1).
See app.ops.watchdog for the checks.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv: Optional[list[str]] = None) -> int:
    from app.ops import watchdog

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print the open problems without sending")
    parser.add_argument("--log", type=Path, default=None, help="Append the outcome to this UTF-8 log")
    args = parser.parse_args(argv)

    stamp = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"
    code = 0
    if args.dry_run:
        problems = watchdog.check()
        text = "\n".join(f"• {m}" for m in problems.values()) or "Todo en orden."
    else:
        try:
            message, problems = watchdog.run()
            text = (f"enviado: {message}" if message else "sin cambios") + f" · {len(problems)} problema(s) abierto(s)"
        except Exception as exc:  # Telegram down: retried on the next run
            text, code = f"error: {type(exc).__name__}: {exc}", 1
    line = f"{stamp} · {text}"
    print(line)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
