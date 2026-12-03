"""End-of-session review: what you traded, whether you followed your rules,
and what the signals did.

Per trade (context and confluence come from ``entry_framework.tag_journal``):
* R5 no chasing: the 30 minutes before the entry did not move in the trade's
  direction (same definition as the tested rule);
* zone: the entry was in a confluence zone of 2+ level families;
* guard: the session guard did not say PARAR/ESPERAR for that account at the
  entry (rebuilt from the earlier trades of the day);
* trigger marked: you tagged the trigger you saw (needed to measure it).

The review compares the P&L of trades that followed every rule with the rest
and lists the day's signal-ledger results. It describes one day; the
cumulative numbers live in "Mis entradas" and the ledger.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb

from app.quant.auction import NEW_YORK, Bar
from app.quant.entry_framework import TRIGGERS, TaggedTrade, trade_id
from app.quant.session_guard import GuardRules, account_status, group_decisions, trading_day

RULE_NAMES = {"r5": "R5 no perseguir", "zona": "Entrada en zona (2+ familias)", "guardian": "Guardián en OK"}


@dataclass
class Check:
    rule: str
    ok: Optional[bool]  # None = could not be checked
    detail: str


@dataclass
class TradeReview:
    trade_id: str
    time: str
    symbol: str
    side: str
    pnl: float
    lean: Optional[str]
    aligned: Optional[bool]
    confluence_score: int
    confluence: list[str]
    trigger: Optional[str]
    checks: list[Check] = field(default_factory=list)

    @property
    def compliant(self) -> bool:
        return all(c.ok is not False for c in self.checks)


@dataclass
class SessionReview:
    day: str
    trades: list[TradeReview]
    pnl: float
    adherence: Optional[float]
    compliant_pnl: float
    non_compliant_pnl: float
    untagged: int
    rule_breaks: dict[str, int]
    signals: list[dict[str, Any]] = field(default_factory=list)
    lessons: list[str] = field(default_factory=list)
    available_days: list[str] = field(default_factory=list)


def chase_check(trade: Any, minutes: Sequence[Bar]) -> Check:
    entry = trade.open_time.astimezone(NEW_YORK).replace(second=0, microsecond=0)
    window = [b for b in minutes if entry - timedelta(minutes=31) <= b.start < entry]
    if len(window) < 20:
        return Check("r5", None, "sin velas suficientes antes de la entrada")
    move = window[-1].close - window[0].open
    direction = 1 if trade.side == "long" else -1
    if move * direction > 0:
        return Check("r5", False, f"perseguiste: 30 min previos {move:+.2f} pts a favor de tu entrada")
    return Check("r5", True, f"30 min previos {move:+.2f} pts")


def zone_check(tagged: TaggedTrade) -> Check:
    if tagged.confluence_score >= 2:
        return Check("zona", True, f"{tagged.confluence_score} familias: {' · '.join(tagged.confluence[:4])}")
    return Check("zona", False, f"{tagged.confluence_score} familia/s en el precio de entrada")


def guard_check(trade: Any, day_trades: Sequence[Any], rules: GuardRules) -> Check:
    earlier = [t for t in day_trades if t.account_id == trade.account_id and t.close_time <= trade.open_time]
    if not earlier:
        return Check("guardian", True, "primera decisión del día")
    status = account_status(group_decisions(earlier), rules, trade.open_time)
    if status.status in ("PARAR", "ESPERAR"):
        return Check("guardian", False, f"el guardián decía {status.status}: {'; '.join(status.reasons)}")
    return Check("guardian", True, f"guardián {status.status}")


def ledger_for_day(day: date, path: Optional[Path]) -> list[dict[str, Any]]:
    if path is None or not Path(path).exists():
        return []
    try:
        with duckdb.connect(str(path), read_only=True) as connection:
            tables = {r[0] for r in connection.execute("SHOW TABLES").fetchall()}
            if "signal_ledger" not in tables:
                return []
            rows = connection.execute(
                "SELECT symbol, setup, direction, signal_bar, entry, stop, target, exit_reason, net_points "
                "FROM signal_ledger WHERE day = ? ORDER BY signal_bar", [day],
            ).fetchall()
    except duckdb.Error:
        return []
    from app.quant.live_signals import ALL_LABELS

    return [
        {"symbol": s, "setup": ALL_LABELS.get(setup, setup), "direction": "largo" if d > 0 else "corto",
         "time": bar.replace(tzinfo=timezone.utc).astimezone(NEW_YORK).strftime("%H:%M"),
         "entry": entry, "stop": stop, "target": target, "result": reason or "abierta", "net_points": net}
        for s, setup, d, bar, entry, stop, target, reason, net in rows
    ]


def build_review(
    day: date,
    trades: Sequence[Any],
    tagged: Sequence[TaggedTrade],
    minutes: Mapping[str, Sequence[Bar]],
    rules: GuardRules,
    ledger_path: Optional[Path] = None,
) -> SessionReview:
    by_id = {t.trade_id: t for t in tagged}
    day_trades = sorted((t for t in trades if trading_day(t.open_time) == day and t.root in ("ES", "NQ")),
                        key=lambda t: t.open_time)
    reviews: list[TradeReview] = []
    for trade in day_trades:
        tag = by_id.get(trade_id(trade))
        if tag is None:
            continue
        review = TradeReview(
            trade_id=tag.trade_id, time=trade.open_time.astimezone(NEW_YORK).strftime("%H:%M"),
            symbol=tag.symbol, side=tag.side, pnl=round(trade.pnl, 2), lean=tag.lean, aligned=tag.aligned,
            confluence_score=tag.confluence_score, confluence=tag.confluence, trigger=tag.trigger,
            checks=[chase_check(trade, minutes.get(tag.symbol, [])), zone_check(tag), guard_check(trade, day_trades, rules)],
        )
        reviews.append(review)
    checks = [c for r in reviews for c in r.checks if c.ok is not None]
    breaks: dict[str, int] = {}
    for c in checks:
        if c.ok is False:
            breaks[RULE_NAMES[c.rule]] = breaks.get(RULE_NAMES[c.rule], 0) + 1
    compliant = [r for r in reviews if r.compliant]
    others = [r for r in reviews if not r.compliant]
    review = SessionReview(
        day=day.isoformat(),
        trades=reviews,
        pnl=round(sum(r.pnl for r in reviews), 2),
        adherence=round(sum(c.ok for c in checks) / len(checks), 3) if checks else None,
        compliant_pnl=round(sum(r.pnl for r in compliant), 2),
        non_compliant_pnl=round(sum(r.pnl for r in others), 2),
        untagged=sum(1 for r in reviews if not r.trigger),
        rule_breaks=breaks,
        signals=ledger_for_day(day, ledger_path),
    )
    review.lessons = lessons(review)
    return review


def lessons(review: SessionReview) -> list[str]:
    out: list[str] = []
    if not review.trades:
        return ["Sin operaciones este día."]
    for rule in RULE_NAMES.values():
        broken = [t for t in review.trades if any(RULE_NAMES[c.rule] == rule and c.ok is False for c in t.checks)]
        if broken:
            out.append(f"{rule}: incumplida en {len(broken)} entrada/s ({sum(t.pnl for t in broken):+.2f} $).")
    compliant = [t for t in review.trades if t.compliant]
    if compliant and len(compliant) < len(review.trades):
        out.append(f"Entradas que cumplieron todas las reglas: {len(compliant)} ({review.compliant_pnl:+.2f} $) "
                   f"frente a {len(review.trades) - len(compliant)} que no ({review.non_compliant_pnl:+.2f} $).")
    elif compliant:
        out.append(f"Todas las entradas cumplieron tus reglas ({review.compliant_pnl:+.2f} $).")
    if review.untagged:
        out.append(f"Te faltan {review.untagged} gatillo/s por marcar en «Mis entradas»: sin eso no se puede medir tu lectura.")
    closed = [s for s in review.signals if s["net_points"] is not None]
    if closed:
        out.append(f"Diario de señales: {len(closed)} cerradas, {sum(s['net_points'] for s in closed):+.2f} pts netos.")
    return out


def review_text(review: SessionReview) -> str:
    lines = [f"📝 REVISIÓN DE LA SESIÓN · {review.day}",
             f"{len(review.trades)} entradas · P&L {review.pnl:+.2f} $"
             + (f" · reglas cumplidas {review.adherence * 100:.0f} %" if review.adherence is not None else ""), ""]
    for t in review.trades:
        marks = " ".join(("✅" if c.ok else "⛔" if c.ok is False else "·") for c in t.checks)
        trig = TRIGGERS.get(t.trigger, "gatillo sin marcar") if t.trigger else "gatillo sin marcar"
        lines.append(f"{t.time} {t.symbol} {'L' if t.side == 'long' else 'C'} {t.pnl:+.2f} $ · R5/zona/guardián {marks} · {trig}")
    lines.append("")
    lines += [f"→ {lesson}" for lesson in review.lessons]
    return "\n".join(lines)


def to_dict(review: SessionReview) -> dict[str, Any]:
    payload = asdict(review)
    for trade, original in zip(payload["trades"], review.trades):
        trade["compliant"] = original.compliant
    payload["text"] = review_text(review)
    return payload


def default_day(trades: Sequence[Any], now: Optional[datetime] = None) -> date:
    """Today (New York) if there are trades, else the last day with trades."""
    today = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK).date()
    days = sorted({trading_day(t.open_time) for t in trades if t.root in ("ES", "NQ")})
    if not days or today in days:
        return today
    return days[-1]
