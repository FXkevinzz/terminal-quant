"""Counterfactual trade management on the trader's own trades (preregistered H5).

Each closed trade is replayed minute by minute with ATAS 1-minute bars, from
the minute after the entry to the minute before the real exit. A rule can only
close the trade earlier (it never extends it): if no rule fires, the real exit
and P&L are kept. Within one minute the order of the high and the low is
unknown, so every rule is evaluated twice:

* pessimistic: the adverse move happens first;
* optimistic: the favorable move happens first.

The true result lies between both. A random-entry control applies the same
rules to random entries: management rules reshape outcomes but cannot create
an edge from entries without information (the control should stay at ~0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from app.quant.risk_metrics import prop_monte_carlo
from app.quant.stats import bootstrap_ci, one_sample_t_test
from app.quant.trade_journal import TICK_SIZE, TICK_VALUES, JournalTrade
from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")
SLIPPAGE_TICKS = 1


@dataclass(frozen=True)
class Rule:
    code: str
    description: str
    breakeven_trigger: Optional[float] = None  # points in favor before moving the stop to entry
    stop: Optional[float] = None  # fixed stop distance in points
    no_chase: bool = False


RULES = (
    Rule("R1", "Break-even tras +6 pts", breakeven_trigger=6.0),
    Rule("R2", "Stop fijo de 10 pts", stop=10.0),
    Rule("R3", "Break-even +6 y stop 10", breakeven_trigger=6.0, stop=10.0),
    Rule("R4", "Break-even tras +4 pts", breakeven_trigger=4.0),
    Rule("R5", "No perseguir (sin cortos tras 30 min bajistas ni largos tras 30 min alcistas)", no_chase=True),
)


@dataclass(frozen=True)
class Bar:
    minute: datetime
    open: float
    high: float
    low: float
    close: float


def manage_path(direction: int, entry: float, path: Sequence[Bar], rule: Rule, optimistic: bool) -> Optional[float]:
    """Exit price if a rule fires along ``path`` (None: keep the real exit)."""
    slip = SLIPPAGE_TICKS * TICK_SIZE
    stop_distance = rule.stop  # distance below (long) / above (short) entry; None = no stop
    breakeven = False
    for bar in path:
        favorable = (bar.high - entry) if direction > 0 else (entry - bar.low)
        adverse = (entry - bar.low) if direction > 0 else (bar.high - entry)
        triggers = (rule.breakeven_trigger is not None and not breakeven
                    and favorable >= rule.breakeven_trigger)
        current_stop = 0.0 if breakeven else stop_distance
        hits_current = current_stop is not None and adverse >= current_stop
        if triggers:
            if optimistic:
                # Best case: the trigger came first, then (if the bar fell back) the break-even stop.
                if hits_current and adverse >= 0:
                    return entry - direction * slip
                breakeven = True
                continue
            # Worst case: the adverse move came first.
            if hits_current:
                return entry - direction * (current_stop + slip)
            breakeven = True
            if adverse >= 0 and bar_retraced_to_entry(direction, entry, bar):
                return entry - direction * slip
            continue
        if hits_current:
            return entry - direction * (current_stop + slip)
    return None


def bar_retraced_to_entry(direction: int, entry: float, bar: Bar) -> bool:
    return bar.low <= entry if direction > 0 else bar.high >= entry


def load_minutes(start: datetime, end: datetime, symbol: str = "ES", duckdb_path: Optional[Path] = None) -> list[Bar]:
    path = duckdb_path or db.DUCKDB_PATH
    with duckdb.connect(str(path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT bar_timestamp, open, high, low, close FROM atas_bars WHERE symbol = ? AND "
            "bar_interval_seconds = 60 AND bar_timestamp >= ? AND bar_timestamp <= ? ORDER BY bar_timestamp",
            [symbol, start.astimezone(timezone.utc).replace(tzinfo=None), end.astimezone(timezone.utc).replace(tzinfo=None)],
        ).fetchall()
    return [Bar(ts.replace(tzinfo=timezone.utc), o, h, l, c) for ts, o, h, l, c in rows]


def _points_to_dollars(points: float, trade: JournalTrade) -> float:
    return points / TICK_SIZE * TICK_VALUES[trade.instrument] * trade.quantity


@dataclass
class RuleOutcome:
    rule: str
    description: str
    trades: int
    taken: int
    changed: int
    actual_total: float
    pessimistic_total: float
    optimistic_total: float
    mean_change_pessimistic: float
    change_ci_95: tuple[float, float]
    change_p_value: float
    prop_pass_pessimistic: Optional[float] = None
    prop_fail_pessimistic: Optional[float] = None
    control_mean_change_points: Optional[float] = None
    pessimistic_pnl: list[float] = field(default_factory=list)


def simulate_rule(trades: Sequence[JournalTrade], rule: Rule, minutes: dict[str, list[Bar]]) -> tuple[list[float], list[float], int, int]:
    """Pessimistic and optimistic P&L per trade under ``rule``."""
    pessimistic, optimistic = [], []
    changed = taken = 0
    for trade in trades:
        direction = 1 if trade.side == "long" else -1
        series = minutes.get(trade.root, [])
        entry_minute = trade.open_time.replace(second=0, microsecond=0)
        exit_minute = trade.close_time.replace(second=0, microsecond=0)
        if rule.no_chase:
            prior = [bar for bar in series if entry_minute - timedelta(minutes=31) <= bar.minute < entry_minute]
            if len(prior) >= 20:
                move = prior[-1].close - prior[0].open
                if move * direction > 0:  # chasing: entering in the direction of the move that already happened
                    pessimistic.append(0.0)
                    optimistic.append(0.0)
                    changed += 1
                    continue
            taken += 1
            pessimistic.append(trade.pnl)
            optimistic.append(trade.pnl)
            continue
        taken += 1
        path = [bar for bar in series if entry_minute < bar.minute < exit_minute]
        results = []
        for optimistic_mode in (False, True):
            exit_price = manage_path(direction, trade.open_price, path, rule, optimistic_mode)
            if exit_price is None:
                results.append(trade.pnl)
            else:
                results.append(_points_to_dollars(direction * (exit_price - trade.open_price), trade))
        if abs(results[0] - trade.pnl) > 1e-9 or abs(results[1] - trade.pnl) > 1e-9:
            changed += 1
        # Which intrabar order is worse depends on the trade (for a loser, an early
        # break-even helps): the bounds are the min and max of both orderings.
        pessimistic.append(min(results))
        optimistic.append(max(results))
    return pessimistic, optimistic, changed, taken


def random_entry_control(bars: Sequence[Bar], rule: Rule, holding_minutes: Sequence[int], *,
                         samples: int = 3000, seed: int = 5) -> Optional[float]:
    """Mean change in points that ``rule`` produces on random entries (pessimistic)."""
    if rule.no_chase or len(bars) < 500:
        return None
    rng = np.random.default_rng(seed)
    rth = [i for i, bar in enumerate(bars)
           if 9 * 60 + 30 <= bar.minute.astimezone(NEW_YORK).hour * 60 + bar.minute.astimezone(NEW_YORK).minute < 11 * 60 + 30]
    changes = []
    for _ in range(samples):
        i = int(rng.choice(rth[:-60]))
        hold = int(rng.choice(holding_minutes))
        direction = int(rng.choice((-1, 1)))
        entry = bars[i].close
        path = list(bars[i + 1:i + hold])
        if len(path) < 1 or (path[-1].minute - bars[i].minute) > timedelta(minutes=hold * 2):
            continue
        baseline = direction * (bars[min(i + hold, len(bars) - 1)].close - entry)
        outcomes = []
        for optimistic_mode in (False, True):
            exit_price = manage_path(direction, entry, path, rule, optimistic=optimistic_mode)
            outcomes.append(baseline if exit_price is None else direction * (exit_price - entry))
        changes.append(min(outcomes) - baseline)
    return float(np.mean(changes)) if changes else None


@dataclass
class ExecutionReport:
    trades: int
    actual_total: float
    outcomes: list[RuleOutcome]
    warnings: list[str]


def evaluate_rules(trades: Sequence[JournalTrade], *, drawdown_limit: float = 2000, profit_target: float = 3000,
                   duckdb_path: Optional[Path] = None, rules: Sequence[Rule] = RULES) -> ExecutionReport:
    es_trades = sorted([trade for trade in trades if trade.root == "ES"], key=lambda trade: trade.open_time)
    warnings = ["Reglas derivadas de este mismo diario: resultado orientativo; la validación es con operaciones nuevas."]
    if not es_trades:
        return ExecutionReport(0, 0.0, [], ["No hay operaciones de ES/MES importadas."])
    start = es_trades[0].open_time - timedelta(hours=1)
    end = es_trades[-1].close_time + timedelta(minutes=1)
    minutes = {"ES": load_minutes(start, end, "ES", duckdb_path)}
    control_bars = load_minutes(end - timedelta(days=60), end, "ES", duckdb_path)
    holding = [max(1, int(trade.duration_seconds // 60)) for trade in es_trades]
    actual = [trade.pnl for trade in es_trades]
    outcomes = []
    for rule in rules:
        pessimistic, optimistic, changed, taken = simulate_rule(es_trades, rule, minutes)
        diffs = np.array(pessimistic) - np.array(actual)
        _, p = one_sample_t_test(diffs)
        simulation = prop_monte_carlo(pessimistic, drawdown_limit=drawdown_limit, profit_target=profit_target, max_trades=300)
        outcomes.append(RuleOutcome(
            rule=rule.code, description=rule.description, trades=len(es_trades), taken=taken, changed=changed,
            actual_total=float(sum(actual)), pessimistic_total=float(sum(pessimistic)),
            optimistic_total=float(sum(optimistic)), mean_change_pessimistic=float(diffs.mean()),
            change_ci_95=bootstrap_ci(diffs), change_p_value=p,
            prop_pass_pessimistic=simulation.pass_probability, prop_fail_pessimistic=simulation.fail_probability,
            control_mean_change_points=random_entry_control(control_bars, rule, holding),
            pessimistic_pnl=[float(value) for value in pessimistic],
        ))
    if len(es_trades) < 30:
        warnings.append(f"Solo {len(es_trades)} operaciones de ES/MES: ninguna diferencia es estadísticamente concluyente.")
    return ExecutionReport(len(es_trades), float(sum(actual)), outcomes, warnings)


FORWARD_START = datetime(2026, 11, 30, tzinfo=timezone.utc)
FORWARD_MIN_TRADES = 30


@dataclass
class ForwardCheck:
    rule: str
    since: str
    trades: int
    min_trades: int
    status: str  # "recogiendo" | "confirmada" | "rechazada"
    actual_total: float
    with_rule_pessimistic: Optional[float]
    with_rule_optimistic: Optional[float]
    skipped: int
    p_value_one_sided: Optional[float]
    note: str


def forward_check(trades: Sequence[JournalTrade], *, duckdb_path: Optional[Path] = None,
                  since: datetime = FORWARD_START, rule_code: str = "R5") -> ForwardCheck:
    """Preregistered forward test of a rule on trades opened after ``since`` (H5)."""
    rule = next(item for item in RULES if item.code == rule_code)
    new = [trade for trade in trades if trade.root == "ES" and trade.open_time >= since]
    base = dict(rule=rule.code, since=since.date().isoformat(), trades=len(new), min_trades=FORWARD_MIN_TRADES)
    if not new:
        return ForwardCheck(**base, status="recogiendo", actual_total=0.0, with_rule_pessimistic=None,
                            with_rule_optimistic=None, skipped=0, p_value_one_sided=None,
                            note="Aún no hay operaciones de ES/MES nuevas: el test empieza con tu próxima operación.")
    report = evaluate_rules(new, duckdb_path=duckdb_path, rules=[rule])
    outcome = report.outcomes[0]
    mean = outcome.mean_change_pessimistic
    p = outcome.change_p_value
    one_sided = (p / 2 if mean > 0 else 1 - p / 2) if p is not None and np.isfinite(p) else None
    if len(new) < FORWARD_MIN_TRADES:
        status = "recogiendo"
        note = f"{len(new)} de {FORWARD_MIN_TRADES} operaciones nuevas: todavía no se evalúa (prerregistro)."
    else:
        status = "confirmada" if one_sided is not None and one_sided < 0.05 else "rechazada"
        note = "Criterio: mejora del P&L por operación (caso pesimista) con p < 0,05 a una cola."
    return ForwardCheck(**base, status=status, actual_total=outcome.actual_total,
                        with_rule_pessimistic=outcome.pessimistic_total,
                        with_rule_optimistic=outcome.optimistic_total,
                        skipped=outcome.trades - outcome.taken, p_value_one_sided=one_sided, note=note)
