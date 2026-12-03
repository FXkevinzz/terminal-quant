"""Session review: build, save and send it to Telegram.

    python -m scripts.send_review                  # build today's review and send it
    python -m scripts.send_review --day 2026-11-23 # a given day
    python -m scripts.send_review --dry-run        # print only
    python -m scripts.send_review --from-saved     # scheduled 18:00 sender: send today's review
                                                   # saved by the maintenance (built while ATAS
                                                   # was connected), once a day, weekdays only

The daily maintenance (16:15 and 17:30) saves the review right after
importing the journal and the bars, so the 18:00 sender needs only internet
for Telegram, not ATAS (useful on networks that block the ATAS connection).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ops.data_quality import quality_report_dir  # noqa: E402

NEW_YORK = ZoneInfo("America/New_York")


def _today() -> str:
    return datetime.now(timezone.utc).astimezone(NEW_YORK).date().isoformat()


def saved_path(day: str) -> Path:
    return quality_report_dir() / f"review_{day}.json"


def sent_marker() -> Path:
    return quality_report_dir() / "review_last_sent.txt"


def build(day: Optional[str]) -> tuple[str, int]:
    """Review text + what the market did; the count is trades, or 1 when only the market recap exists."""
    from app.api.main import build_market_recap, build_session_review
    from app.quant.market_recap import recap_text
    from app.quant.session_review import review_text

    review = build_session_review(day)
    recaps = build_market_recap(review.day)
    parts = []
    if review.trades:
        parts.append(review_text(review))
        lines = subtraction_lines(review.day)
        if lines:
            parts.append("\n".join(lines))
    if recaps:
        parts.append("QUÉ HIZO EL MERCADO\n" + recap_text(recaps))
    if not parts:
        return review_text(review), 0
    return "\n\n".join(parts), max(len(review.trades), 1 if recaps else 0)


def subtraction_lines(day: str) -> list[str]:
    """H13: the day's entries in conditions where the trader historically loses (empty if it fails)."""
    try:
        from app.quant.subtraction import build_decisions, evaluate, review_lines

        decisions, cut = build_decisions()
        return review_lines(date.fromisoformat(day), decisions, evaluate(decisions, cut), cut)
    except Exception:
        return []


def save_review(day: Optional[str] = None) -> str:
    """Build the review of ``day`` (default today, New York) and save it for later sending."""
    day = day or _today()
    text, trades = build(day)
    path = saved_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"day": day, "trades": trades, "text": text,
                                "built_at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False),
                    encoding="utf-8")
    return f"revisión del {day} guardada ({trades} entradas)"


SESSION_END = time(16, 0)
LOOKBACK_DAYS = 6


def finished_days(now: datetime) -> list[date]:
    """Weekdays of the last few days whose regular session is over (today only after 16:00 NY)."""
    local = now.astimezone(NEW_YORK)
    out = []
    for k in range(LOOKBACK_DAYS, -1, -1):
        day = local.date() - timedelta(days=k)
        if day.weekday() >= 5:
            continue
        if day == local.date() and local.time() < SESSION_END:
            continue
        out.append(day)
    return out


def load_or_build(day: date) -> tuple[str, int]:
    """The saved review if it was built after that session ended, else a fresh one."""
    path = saved_path(day.isoformat())
    session_end = datetime.combine(day, SESSION_END, tzinfo=NEW_YORK)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        built = saved.get("built_at")
        if built and datetime.fromisoformat(built) >= session_end:
            return saved["text"], saved["trades"]
    save_review(day.isoformat())
    saved = json.loads(path.read_text(encoding="utf-8"))
    return saved["text"], saved["trades"]


def send_saved(now: Optional[datetime] = None) -> str:
    """Send every finished day not sent yet (oldest first), e.g. after the laptop was off."""
    now = now or datetime.now(timezone.utc)
    marker = sent_marker()
    last = None
    if marker.exists():
        try:
            last = date.fromisoformat(marker.read_text(encoding="utf-8").strip())
        except ValueError:
            last = None
    pending = [d for d in finished_days(now) if last is None or d > last]
    if not pending:
        return "nada pendiente"
    from app.notifications.telegram_service import send_telegram_message

    results = []
    for day in pending:
        text, trades = load_or_build(day)
        if trades:
            parts = send_telegram_message(text)
            results.append(f"{day}: revisión enviada ({parts} mensaje/s)")
        else:
            results.append(f"{day}: sin operaciones, no se envía")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(day.isoformat(), encoding="utf-8")  # advance day by day: a failure retries from here
    return "; ".join(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", default=None, help="YYYY-MM-DD (New York)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-saved", action="store_true", help="Send today's saved review once (scheduled use)")
    parser.add_argument("--log", type=Path, default=None, help="Append the outcome to this UTF-8 log")
    args = parser.parse_args(argv)

    code = 0
    if args.from_saved:
        try:
            outcome = send_saved()
        except Exception as exc:  # Telegram unreachable: non-zero exit so the task retries
            outcome, code = f"error al enviar: {type(exc).__name__}: {exc}", 1
    else:
        text, _ = build(args.day)
        outcome = text
        if not args.dry_run:
            from app.notifications.telegram_service import send_telegram_message

            outcome += f"\nEnviado a Telegram ({send_telegram_message(text)} mensaje/s)."
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"{stamp} · {outcome}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} · {outcome}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
