"""Session guard: daily discipline rules for a funded account.

The research so far found no mechanical edge; what decides whether a funded
account survives is how losing days are handled. The guard applies four
rules per account and New York trading day:

* daily loss limit (default 25 % of the account drawdown),
* consecutive losing decisions (default 2),
* cooldown after a losing decision (default 15 min),
* maximum decisions per day (default 4).

A *decision* groups fills opened within ``GROUP_SECONDS`` of each other in
the same direction (adding a second contract one second later is the same
idea, not a second chance).

It also measures, on your own history, what those situations cost (trades
taken right after a loss, after a losing streak, late in the day) and replays
the history with the guard to see how the P&L and the funded-account odds
would have changed. Those rules were chosen with prop-firm defaults, not
fitted to this journal, but the journal is short: treat the history as
descriptive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from app.quant.risk_metrics import prop_monte_carlo
from app.quant.trade_journal import JournalTrade

NEW_YORK = ZoneInfo("America/New_York")
GROUP_SECONDS = 10
MAX_DAYS = 60  # trading days simulated per funded-account path


@dataclass(frozen=True)
class GuardRules:
    daily_loss_limit: float = 500.0
    max_consecutive_losses: int = 2
    cooldown_minutes: int = 15
    max_decisions: int = 4


@dataclass
class Decision:
    account_id: str
    day: date
    open_time: datetime
    close_time: datetime
    side: str
    fills: int
    pnl: float


def trading_day(moment: datetime) -> date:
    """New York calendar day (the guard is a day-trading tool: RTH days)."""
    return moment.astimezone(NEW_YORK).date()


def group_decisions(trades: Sequence[JournalTrade]) -> list[Decision]:
    decisions: list[Decision] = []
    for trade in sorted(trades, key=lambda t: (t.account_id, t.open_time)):
        last = decisions[-1] if decisions else None
        if (
            last is not None
            and last.account_id == trade.account_id
            and last.side == trade.side
            and (trade.open_time - last.open_time).total_seconds() <= GROUP_SECONDS
        ):
            last.fills += 1
            last.pnl += trade.pnl
            last.close_time = max(last.close_time, trade.close_time)
            continue
        decisions.append(Decision(trade.account_id, trading_day(trade.open_time), trade.open_time,
                                  trade.close_time, trade.side, 1, trade.pnl))
    return sorted(decisions, key=lambda d: d.open_time)


# --------------------------------------------------------------------------
# Live status
# --------------------------------------------------------------------------

@dataclass
class AccountStatus:
    account_id: str
    status: str  # OK | PRECAUCIÓN | ESPERAR | PARAR
    reasons: list[str]
    day_pnl: float
    decisions: int
    consecutive_losses: int
    loss_budget_left: float
    resume_at: Optional[str] = None  # end of cooldown (ISO, UTC)


@dataclass
class GuardStatus:
    day: str
    rules: GuardRules
    accounts: list[AccountStatus]
    overall: str
    refreshed_from_atas: Optional[bool] = None
    telegram_alerts: Optional[str] = None
    notes: list[str] = field(default_factory=list)


_SEVERITY = {"OK": 0, "PRECAUCIÓN": 1, "ESPERAR": 2, "PARAR": 3}


def account_status(decisions: Sequence[Decision], rules: GuardRules, now: datetime) -> AccountStatus:
    """Status of one account from today's decisions (sorted by time)."""
    pnl = sum(d.pnl for d in decisions)
    streak = 0
    for decision in reversed(decisions):
        if decision.pnl < 0:
            streak += 1
        else:
            break
    reasons: list[str] = []
    status = "OK"
    if pnl <= -rules.daily_loss_limit:
        status, reasons = "PARAR", reasons + [f"pérdida del día {pnl:.2f} $ ≥ límite {rules.daily_loss_limit:.0f} $"]
    if streak >= rules.max_consecutive_losses:
        status = "PARAR"
        reasons.append(f"{streak} decisiones perdedoras seguidas (límite {rules.max_consecutive_losses})")
    if len(decisions) >= rules.max_decisions:
        status = "PARAR"
        reasons.append(f"{len(decisions)} decisiones hoy (máximo {rules.max_decisions})")
    resume_at = None
    if status != "PARAR" and decisions and decisions[-1].pnl < 0:
        until = decisions[-1].close_time + timedelta(minutes=rules.cooldown_minutes)
        if now < until:
            status = "ESPERAR"
            resume_at = until.astimezone(timezone.utc).isoformat()
            reasons.append(f"enfriamiento tras pérdida hasta las {until.astimezone(NEW_YORK):%H:%M} NY")
    if status == "OK":
        if pnl <= -rules.daily_loss_limit / 2:
            status = "PRECAUCIÓN"
            reasons.append("más de la mitad del límite diario consumido")
        elif streak == rules.max_consecutive_losses - 1 and streak > 0:
            status = "PRECAUCIÓN"
            reasons.append("una pérdida más y se para el día")
        elif len(decisions) == rules.max_decisions - 1:
            status = "PRECAUCIÓN"
            reasons.append("queda una decisión para el máximo diario")
    return AccountStatus(
        account_id=decisions[0].account_id if decisions else "",
        status=status,
        reasons=reasons,
        day_pnl=round(pnl, 2),
        decisions=len(decisions),
        consecutive_losses=streak,
        loss_budget_left=round(rules.daily_loss_limit + pnl, 2),
        resume_at=resume_at,
    )


def guard_status(trades: Sequence[JournalTrade], rules: GuardRules, now: Optional[datetime] = None) -> GuardStatus:
    now = now or datetime.now(timezone.utc)
    today = trading_day(now)
    todays = [d for d in group_decisions(trades) if d.day == today]
    accounts = []
    for account in sorted({d.account_id for d in todays}):
        accounts.append(account_status([d for d in todays if d.account_id == account], rules, now))
    overall = max((a.status for a in accounts), key=_SEVERITY.get, default="OK")
    status = GuardStatus(day=today.isoformat(), rules=rules, accounts=accounts, overall=overall)
    if not accounts:
        status.notes.append("Sin operaciones hoy en el diario importado.")
    return status


# --------------------------------------------------------------------------
# History: what the guarded situations cost, and a replay with the guard
# --------------------------------------------------------------------------

@dataclass
class SituationStats:
    situation: str
    decisions: int
    total_pnl: float
    mean_pnl: Optional[float]
    hit_rate: Optional[float]


@dataclass
class ReplayResult:
    actual_total: float
    guarded_total: float
    decisions_taken: int
    decisions_skipped: int
    worst_day_actual: float
    worst_day_guarded: float
    prop_pass_actual: Optional[float]
    prop_fail_actual: Optional[float]
    prop_pass_guarded: Optional[float]
    prop_fail_guarded: Optional[float]


@dataclass
class GuardHistory:
    rules: GuardRules
    decisions: int
    days: int
    situations: list[SituationStats]
    replay: Optional[ReplayResult]
    daily: list[dict]
    notes: list[str] = field(default_factory=list)


def _situation(name: str, items: Sequence[Decision]) -> SituationStats:
    values = [d.pnl for d in items]
    return SituationStats(
        situation=name,
        decisions=len(values),
        total_pnl=round(float(sum(values)), 2),
        mean_pnl=round(float(np.mean(values)), 2) if values else None,
        hit_rate=float(np.mean([v > 0 for v in values])) if values else None,
    )


def label_situations(decisions: Sequence[Decision], rules: GuardRules) -> dict[str, list[Decision]]:
    groups: dict[str, list[Decision]] = {
        "primera decisión del día": [],
        f"≤ {rules.cooldown_minutes} min después de una pérdida": [],
        f"tras {rules.max_consecutive_losses}+ pérdidas seguidas": [],
        f"decisión nº {rules.max_decisions + 1} o posterior del día": [],
        f"con el día ya en −{rules.daily_loss_limit:.0f} $ o peor": [],
        "resto": [],
    }
    by_day: dict[tuple[str, date], list[Decision]] = {}
    for decision in decisions:
        by_day.setdefault((decision.account_id, decision.day), []).append(decision)
    names = list(groups)
    for day_decisions in by_day.values():
        pnl, streak = 0.0, 0
        for index, decision in enumerate(day_decisions):
            previous = day_decisions[index - 1] if index else None
            tags = []
            if index == 0:
                tags.append(names[0])
            if previous and previous.pnl < 0 and (decision.open_time - previous.close_time) <= timedelta(minutes=rules.cooldown_minutes):
                tags.append(names[1])
            if streak >= rules.max_consecutive_losses:
                tags.append(names[2])
            if index >= rules.max_decisions:
                tags.append(names[3])
            if pnl <= -rules.daily_loss_limit:
                tags.append(names[4])
            for tag in tags or [names[5]]:
                groups[tag].append(decision)
            pnl += decision.pnl
            streak = streak + 1 if decision.pnl < 0 else 0
    return groups


def replay(decisions: Sequence[Decision], rules: GuardRules) -> tuple[list[Decision], list[Decision]]:
    """(taken, skipped): the history as if the guard had been followed."""
    taken: list[Decision] = []
    skipped: list[Decision] = []
    by_day: dict[tuple[str, date], list[Decision]] = {}
    for decision in decisions:
        by_day.setdefault((decision.account_id, decision.day), []).append(decision)
    for day_decisions in by_day.values():
        done: list[Decision] = []
        for decision in day_decisions:
            status = account_status(done, rules, decision.open_time) if done else None
            if status and status.status in ("PARAR", "ESPERAR"):
                skipped.append(decision)
                continue
            done.append(decision)
            taken.append(decision)
    return sorted(taken, key=lambda d: d.open_time), skipped


def _daily_totals(decisions: Sequence[Decision]) -> dict[date, float]:
    totals: dict[date, float] = {}
    for decision in decisions:
        totals[decision.day] = totals.get(decision.day, 0.0) + decision.pnl
    return totals


def guard_history(trades: Sequence[JournalTrade], rules: GuardRules, *, drawdown_limit: float = 2000,
                  profit_target: float = 3000) -> GuardHistory:
    decisions = group_decisions(trades)
    groups = label_situations(decisions, rules)
    history = GuardHistory(
        rules=rules,
        decisions=len(decisions),
        days=len({(d.account_id, d.day) for d in decisions}),
        situations=[_situation(name, items) for name, items in groups.items()],
        replay=None,
        daily=[],
    )
    if not decisions:
        history.notes.append("No hay operaciones importadas del diario de ATAS.")
        return history
    taken, skipped = replay(decisions, rules)
    actual_days, guarded_days = _daily_totals(decisions), _daily_totals(taken)
    actual_values = [d.pnl for d in decisions]
    guarded_values = [d.pnl for d in taken]
    # Resample whole days (not single decisions): losses cluster in bad days, and
    # the guard acts on days, so an i.i.d. decision bootstrap would hide its effect.
    days = sorted(actual_days)
    mc_actual = prop_monte_carlo([actual_days[d] for d in days], drawdown_limit=drawdown_limit,
                                 profit_target=profit_target, max_trades=MAX_DAYS)
    mc_guarded = prop_monte_carlo([guarded_days.get(d, 0.0) for d in days], drawdown_limit=drawdown_limit,
                                  profit_target=profit_target, max_trades=MAX_DAYS)
    history.replay = ReplayResult(
        actual_total=round(sum(actual_values), 2),
        guarded_total=round(sum(guarded_values), 2),
        decisions_taken=len(taken),
        decisions_skipped=len(skipped),
        worst_day_actual=round(min(actual_days.values()), 2),
        worst_day_guarded=round(min(guarded_days.values()), 2) if guarded_days else 0.0,
        prop_pass_actual=mc_actual.pass_probability,
        prop_fail_actual=mc_actual.fail_probability,
        prop_pass_guarded=mc_guarded.pass_probability,
        prop_fail_guarded=mc_guarded.fail_probability,
    )
    history.daily = [
        {"day": day.isoformat(), "actual": round(actual_days[day], 2), "guarded": round(guarded_days.get(day, 0.0), 2)}
        for day in sorted(actual_days)
    ]
    if len(decisions) < 30:
        history.notes.append(
            f"Solo {len(decisions)} decisiones: las cifras describen tu historial, no prueban nada estadísticamente."
        )
    history.notes.append(
        f"El Monte Carlo remuestrea días completos de tu historial ({len(days)} días distintos, hasta {MAX_DAYS} días "
        "por cuenta simulada) y mide el drawdown al cierre de cada día."
    )
    return history


# --------------------------------------------------------------------------
# Persisted rules (shared by the web panel and the live tab)
# --------------------------------------------------------------------------

def rules_path():
    from pathlib import Path

    from app.storage import db

    return db._env_path("GUARD_RULES_PATH", Path("data/clean/guard_rules.json"))


def load_rules() -> GuardRules:
    import json

    path = rules_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return GuardRules(**{key: data[key] for key in GuardRules.__dataclass_fields__ if key in data})
    except (OSError, ValueError, TypeError):
        return GuardRules()


def save_rules(rules: GuardRules) -> None:
    import json
    from dataclasses import asdict

    path = rules_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(rules), indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# Telegram alert when an account reaches PARAR (approved by the trader)
# --------------------------------------------------------------------------

WATCH_SECONDS = 60
WATCH_HOURS_NY = (8, 17)  # weekdays, New York time


def alerts_enabled() -> bool:
    import os

    return os.getenv("GUARD_TELEGRAM", "1").strip().lower() not in ("0", "false", "no", "")


def telegram_alert_state() -> str:
    """'activas' | 'sin configurar' | 'desactivadas' (shown in the panel)."""
    if not alerts_enabled():
        return "desactivadas"
    from app.notifications.telegram_service import TelegramConfigurationError, _get_telegram_credentials

    try:
        _get_telegram_credentials()
    except TelegramConfigurationError:
        return "sin configurar"
    return "activas"


def _alert_state_path():
    return rules_path().with_name("guard_alerts.json")


def _load_alerted() -> dict[str, list[str]]:
    import json

    try:
        return json.loads(_alert_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_alerted(state: dict[str, list[str]]) -> None:
    import json

    path = _alert_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the last week only.
    recent = dict(sorted(state.items())[-7:])
    path.write_text(json.dumps(recent), encoding="utf-8")


def stop_message(account: AccountStatus, rules: GuardRules) -> str:
    return "\n".join([
        f"🧯 GUARDIÁN: PARAR · cuenta …{account.account_id[-6:]}",
        f"Día {account.day_pnl:+.2f} $ · {account.decisions} decisiones · "
        f"{account.consecutive_losses} pérdidas seguidas",
        "Motivo: " + "; ".join(account.reasons),
        f"Reglas: pérdida máx. {rules.daily_loss_limit:.0f} $, {rules.max_consecutive_losses} pérdidas seguidas, "
        f"{rules.max_decisions} decisiones/día.",
        "No abras más operaciones hoy en esta cuenta.",
    ])


def pause_message(accounts: Sequence[AccountStatus], rules: GuardRules) -> str:
    """ESPERAR after a loss: the cooldown and why (H13 R-H, the trader's own journal)."""
    resume = datetime.fromisoformat(accounts[0].resume_at).astimezone(NEW_YORK)
    names = ", ".join(f"…{a.account_id[-6:]}" for a in accounts)
    day = sum(a.day_pnl for a in accounts)
    return "\n".join([
        f"⏸ PAUSA hasta las {resume:%H:%M} NY · {names}",
        f"Acabas de cerrar en pérdida. Día {day:+.2f} $ · {accounts[0].consecutive_losses} pérdida(s) seguida(s).",
        "Entrar con ganas de recuperar suele empeorar el día: mira en la web (H13, R-H) cuánto te cuesta.",
        f"No abras nada en {rules.cooldown_minutes} min. Levántate, mira el contexto, vuelve con un nivel.",
    ])


def pending_pause_alerts(status: GuardStatus, alerted: dict[str, list[str]]) -> dict[str, list[AccountStatus]]:
    """Accounts in ESPERAR not yet warned, grouped by the minute the pause ends (copier = one message)."""
    already = set(alerted.get(status.day, []))
    groups: dict[str, list[AccountStatus]] = {}
    for account in status.accounts:
        if account.status == "ESPERAR" and account.resume_at:
            key = f"pausa:{account.resume_at[:16]}"
            if key not in already:
                groups.setdefault(key, []).append(account)
    return groups


def pending_stop_alerts(status: GuardStatus, alerted: dict[str, list[str]]) -> list[AccountStatus]:
    already = set(alerted.get(status.day, []))
    return [a for a in status.accounts if a.status == "PARAR" and a.account_id not in already]


class GuardWatcher:
    """Polls the journal during the trading day; Telegram once per account and day on PARAR, and once per
    loss on ESPERAR (the cooldown after a losing decision, H13 R-H)."""

    def __init__(self, sender=None, fetcher=None, interval: float = WATCH_SECONDS) -> None:
        self.sender = sender
        self.fetcher = fetcher
        self.interval = interval
        self.last_error: Optional[str] = None

    async def check_once(self, now: Optional[datetime] = None) -> list[str]:
        import asyncio

        from app.quant.trade_journal import load_saved_items, normalize, save_trades

        now = now or datetime.now(timezone.utc)
        if self.fetcher is not None:
            try:
                items = await asyncio.wait_for(self.fetcher(), timeout=20)
                await asyncio.to_thread(save_trades, items)
            except Exception as exc:  # ATAS closed: evaluate the journal already imported
                self.last_error = f"diario de ATAS no disponible: {type(exc).__name__}"
        rules = load_rules()
        status = guard_status(normalize(load_saved_items()), rules, now)
        alerted = _load_alerted()
        sent = []
        for account in pending_stop_alerts(status, alerted):
            message = stop_message(account, rules)
            if self.sender is not None:
                await asyncio.to_thread(self.sender, message)
            alerted.setdefault(status.day, []).append(account.account_id)
            _save_alerted(alerted)
            sent.append(message)
        for key, accounts in pending_pause_alerts(status, alerted).items():
            message = pause_message(accounts, rules)
            if self.sender is not None:
                await asyncio.to_thread(self.sender, message)
            alerted.setdefault(status.day, []).append(key)
            _save_alerted(alerted)
            sent.append(message)
        return sent

    async def run(self) -> None:
        import asyncio
        import logging

        from app.notifications.telegram_service import TelegramConfigurationError

        logger = logging.getLogger(__name__)
        warned_config = False
        while True:
            now = datetime.now(timezone.utc)
            local = now.astimezone(NEW_YORK)
            if local.weekday() < 5 and WATCH_HOURS_NY[0] <= local.hour < WATCH_HOURS_NY[1]:
                try:
                    await self.check_once(now)
                    self.last_error = None
                except asyncio.CancelledError:
                    raise
                except TelegramConfigurationError as exc:  # say it once, keep checking
                    self.last_error = str(exc)
                    if not warned_config:
                        logger.warning("Guardián: Telegram sin configurar, no se envían avisos (%s).", exc)
                        warned_config = True
                except Exception as exc:  # Telegram down: retry next cycle
                    self.last_error = str(exc)
                    logger.warning("Guardián: no se pudo avisar por Telegram (%s).", exc)
            await asyncio.sleep(self.interval)


def default_watcher() -> GuardWatcher:
    from app.notifications.telegram_service import send_telegram_message
    from scripts.import_atas_journal import fetch_journal

    return GuardWatcher(sender=send_telegram_message, fetcher=fetch_journal)
