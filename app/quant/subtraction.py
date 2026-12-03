"""H13 — edge by subtraction: the conditions in which the trader loses (preregistered).

Instead of new entries, the trader's own journal is split by 12 fixed
conditions known at the entry (docs/research/hypotheses.yaml, H13). For each,
the decisions inside are compared with the ones outside with a one-sided
permutation test; Benjamini-Hochberg across the 12.

Unit = decision: entries of the same instrument and side less than 10 s apart
(another account of the copier, or a second contract) are one decision. Its
result is normalised to one micro contract (points x 5 $ ES, x 2 $ NQ), the
mean of its copies; the real money of every copy is reported apart.

A rule with q < 0.10 is a CANDIDATE: the same journal suggests and tests it,
so it is validated only forward (decisions from ``FORWARD_START``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from app.quant.stats import benjamini_hochberg

NEW_YORK = ZoneInfo("America/New_York")
FORWARD_START = date(2026, 12, 4)
GROUP_SECONDS = 10
MICRO_DOLLARS = {"ES": 5.0, "NQ": 2.0}
MIN_SIDE = 8
PERMUTATIONS = 10_000
SEED = 13
CANDIDATE_Q = 0.10
FORWARD_MIN = 30


@dataclass
class Decision:
    root: str
    side: str
    open_time: datetime  # UTC
    close_time: datetime
    points: float  # mean of the copies, per contract
    micro: float  # points normalised to one micro contract, $
    money: float  # real $ of every copy
    copies: int
    trade: Any  # first JournalTrade (enriched)
    tagged: Any = None  # TaggedTrade of the first copy, if any
    index_in_day: int = 0
    after_loss: bool = False
    prior_gex: Optional[float] = None


@dataclass
class RuleResult:
    code: str
    label: str
    inside: int
    outside: int
    mean_inside: Optional[float]
    mean_outside: Optional[float]
    money_inside: float
    hit_inside: Optional[float]
    p_value: Optional[float] = None
    q_value: Optional[float] = None
    verdict: str = ""
    forward_inside: int = 0
    forward_mean_inside: Optional[float] = None
    forward_mean_outside: Optional[float] = None
    forward_p: Optional[float] = None


@dataclass
class SubtractionReport:
    decisions: int
    trades: int
    money: float
    first_day: Optional[str]
    last_day: Optional[str]
    rules: list[RuleResult]
    saved_by_candidates: float = 0.0
    forward_decisions: int = 0
    notes: list[str] = field(default_factory=list)


def _ny(moment: datetime) -> datetime:
    return moment.astimezone(NEW_YORK)


def group_decisions(trades: Sequence[Any], tagged: Optional[Mapping[str, Any]] = None,
                    key: Optional[Callable[[Any], str]] = None) -> list[Decision]:
    """Merge copies (same instrument and side, entries < 10 s apart) into decisions, in time order."""
    groups: list[list[Any]] = []
    for trade in sorted(trades, key=lambda t: t.open_time):
        last = groups[-1] if groups else None
        if (last and last[0].root == trade.root and last[0].side == trade.side
                and (trade.open_time - last[0].open_time).total_seconds() <= GROUP_SECONDS):
            last.append(trade)
        else:
            groups.append([trade])
    out = []
    for group in groups:
        first = group[0]
        direction = 1 if first.side == "long" else -1
        points = float(np.mean([(t.close_price - t.open_price) * direction for t in group]))
        out.append(Decision(
            root=first.root, side=first.side, open_time=first.open_time,
            close_time=max(t.close_time for t in group), points=points,
            micro=points * MICRO_DOLLARS.get(first.root, 5.0), money=float(sum(t.pnl for t in group)),
            copies=len(group), trade=first,
            tagged=(tagged or {}).get(key(first)) if key and tagged else None,
        ))
    by_day: dict[date, list[Decision]] = {}
    for decision in out:
        by_day.setdefault(_ny(decision.open_time).date(), []).append(decision)
    for decisions in by_day.values():
        for index, decision in enumerate(decisions, start=1):
            decision.index_in_day = index
            if index > 1:
                previous = decisions[index - 2]
                decision.after_loss = (previous.micro < 0
                                       and decision.open_time - previous.close_time <= timedelta(minutes=10))
    return out


def _rth(d: Decision) -> bool:
    ny = _ny(d.open_time)
    return ny.weekday() < 5 and time(9, 30) <= ny.time() < time(16, 0)


def _field(d: Decision, name: str) -> Any:
    return getattr(d.trade, name, None)


def rules(low_gex_cut: Optional[float]) -> list[tuple[str, str, Callable[[Decision], Optional[bool]]]]:
    """(code, label, flag) — the flag is None when the condition cannot be known for that decision."""
    def chasing(d):
        trend = _field(d, "trend_30m")
        return None if trend is None else trend == ("alcista" if d.side == "long" else "bajista")

    def against_delta(d):
        flow = _field(d, "with_flow")
        return None if flow is None else not flow

    def against_vwap(d):
        side = _field(d, "vs_vwap")
        return None if side is None else (side == "bajo VWAP") == (d.side == "long")

    def against_context(d):
        aligned = getattr(d.tagged, "aligned", None) if d.tagged else None
        return None if aligned is None else not aligned

    def no_confluence(d):
        return None if d.tagged is None else d.tagged.confluence_score == 0

    def gamma_negative(d):
        gamma = getattr(d.tagged, "gamma", None) if d.tagged else None
        return None if gamma is None else gamma == "negative"

    def low_gex(d):
        return None if d.prior_gex is None or low_gex_cut is None else d.prior_gex <= low_gex_cut

    return [
        ("R-A", "Fuera de la sesión regular (antes de 09:30 o después de 16:00 NY)", lambda d: not _rth(d)),
        ("R-B", "Primeros 15 minutos (09:30-09:45)",
         lambda d: _rth(d) and _ny(d.open_time).time() < time(9, 45)),
        ("R-C", "Persiguiendo: misma dirección que los últimos 30 min (R5)", chasing),
        ("R-D", "Contra el delta de los últimos 15 min", against_delta),
        ("R-E", "Contra el VWAP (largo bajo VWAP / corto sobre VWAP)", against_vwap),
        ("R-F", "Contra el contexto (inclinación opuesta)", against_context),
        ("R-G", "Sin confluencia en el precio (0 familias)", no_confluence),
        ("R-H", "Menos de 10 min después de una pérdida", lambda d: d.after_loss),
        ("R-I", "Tercera decisión o más del día", lambda d: d.index_in_day >= 3),
        ("R-J", "NQ", lambda d: d.root == "NQ"),
        ("R-K", "Gamma negativa (GEX grabado)", gamma_negative),
        ("R-L", "Día de GEX SPX bajo (tercio bajo, H12)", low_gex),
    ]


def permutation_p(values: np.ndarray, flags: np.ndarray, permutations: int = PERMUTATIONS, seed: int = SEED) -> float:
    """One-sided: is mean(inside) - mean(outside) more negative than with random labels?"""
    observed = values[flags].mean() - values[~flags].mean()
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(permutations):
        shuffled = rng.permutation(flags)
        if values[shuffled].mean() - values[~shuffled].mean() <= observed:
            count += 1
    return (count + 1) / (permutations + 1)


def _split(decisions: Sequence[Decision], flag: Callable[[Decision], Optional[bool]]):
    known = [(d, flag(d)) for d in decisions]
    known = [(d, f) for d, f in known if f is not None]
    inside = [d for d, f in known if f]
    outside = [d for d, f in known if not f]
    return known, inside, outside


def evaluate(decisions: Sequence[Decision], low_gex_cut: Optional[float] = None) -> SubtractionReport:
    past = [d for d in decisions if _ny(d.open_time).date() < FORWARD_START]
    future = [d for d in decisions if _ny(d.open_time).date() >= FORWARD_START]
    results: list[RuleResult] = []
    for code, label, flag in rules(low_gex_cut):
        known, inside, outside = _split(past, flag)
        result = RuleResult(
            code, label, len(inside), len(outside),
            float(np.mean([d.micro for d in inside])) if inside else None,
            float(np.mean([d.micro for d in outside])) if outside else None,
            round(float(sum(d.money for d in inside)), 2),
            float(np.mean([d.micro > 0 for d in inside])) if inside else None,
        )
        if len(inside) >= MIN_SIDE and len(outside) >= MIN_SIDE:
            values = np.array([d.micro for d, _ in known])
            flags = np.array([f for _, f in known], dtype=bool)
            result.p_value = permutation_p(values, flags)
        _, f_in, f_out = _split(future, flag)
        result.forward_inside = len(f_in)
        if f_in:
            result.forward_mean_inside = float(np.mean([d.micro for d in f_in]))
        if f_out:
            result.forward_mean_outside = float(np.mean([d.micro for d in f_out]))
        if len(f_in) >= FORWARD_MIN and len(f_out) >= MIN_SIDE:
            known_f = [(d, True) for d in f_in] + [(d, False) for d in f_out]
            result.forward_p = permutation_p(np.array([d.micro for d, _ in known_f]),
                                             np.array([f for _, f in known_f], dtype=bool))
        results.append(result)
    tested = [r for r in results if r.p_value is not None]
    for result, q in zip(tested, benjamini_hochberg([r.p_value for r in tested]) if tested else []):
        result.q_value = q
    for result in results:
        if result.p_value is None:
            result.verdict = f"muestra insuficiente ({result.inside} dentro / {result.outside} fuera; mínimo {MIN_SIDE})"
        elif result.forward_p is not None and result.forward_p < 0.05 and (result.q_value or 1) < CANDIDATE_Q:
            result.verdict = "VALIDADA hacia delante: no operes en esta condición"
        elif result.q_value is not None and result.q_value < CANDIDATE_Q:
            result.verdict = f"CANDIDATA: se valida con {FORWARD_MIN} decisiones nuevas dentro (llevas {result.forward_inside})"
        elif (result.mean_inside or 0) < (result.mean_outside or 0) and result.money_inside < 0:
            result.verdict = "observación: aquí pierdes más, pero puede ser azar"
        else:
            result.verdict = "no resta: aquí no pierdes más que en el resto"
    candidates = [r for r in results if r.verdict.startswith(("CANDIDATA", "VALIDADA"))]
    flags = {code: flag for code, _, flag in rules(low_gex_cut)}
    avoided = [d for d in past if any(flags[r.code](d) for r in candidates)]
    days = [_ny(d.open_time).date() for d in decisions]
    report = SubtractionReport(
        decisions=len(past), trades=sum(d.copies for d in past), money=round(float(sum(d.money for d in past)), 2),
        first_day=min(days).isoformat() if days else None, last_day=max(days).isoformat() if days else None,
        rules=results, saved_by_candidates=round(-float(sum(d.money for d in avoided)), 2),
        forward_decisions=len(future),
    )
    if len(past) < 60:
        report.notes.append(f"Sólo {len(past)} decisiones: con tan pocas, casi nada sale significativo. "
                            "Cada semana que marques tus operaciones el análisis gana fuerza.")
    return report


def build_decisions(db_path: Any = None, live_path: Any = None) -> tuple[list[Decision], Optional[float]]:
    """Journal -> enriched trades -> tagged -> decisions (+ the H12 low-GEX cut)."""
    import bisect

    from app.ingest.daily_context import load_context
    from app.quant.atas_live import live_db_path
    from app.quant.entry_framework import tag_journal, trade_id
    from app.quant.trade_journal import enrich, load_saved_items, normalize

    trades = [t for t in normalize(load_saved_items()) if t.root in ("ES", "NQ")]
    trades = enrich(trades, db_path)
    try:
        tagged = {t.trade_id: t for t in tag_journal(trades, db_path, live_path or live_db_path())}
    except Exception:
        tagged = {}
    decisions = group_decisions(trades, tagged, trade_id)
    cut = None
    try:
        context = load_context()
        known = sorted(context)
        gex_values = [context[d]["gex"] for d in known if context[d].get("gex") is not None
                      and date(2024, 8, 12) <= d < date(2026, 6, 1)]
        if gex_values:
            cut = float(np.quantile(gex_values, 1 / 3))  # the H12 development lower-tercile cut
        for decision in decisions:
            position = bisect.bisect_left(known, _ny(decision.open_time).date()) - 1
            if position >= 0:
                decision.prior_gex = context[known[position]].get("gex")
    except Exception:
        cut = None
    return decisions, cut


def collect(db_path: Any = None, live_path: Any = None) -> SubtractionReport:
    decisions, cut = build_decisions(db_path, live_path)
    return evaluate(decisions, cut)


def review_lines(day: date, decisions: Sequence[Decision], report: SubtractionReport,
                 low_gex_cut: Optional[float] = None) -> list[str]:
    """For the session review: the day's decisions that fell in a CANDIDATE/VALIDATED losing condition."""
    active = [r for r in report.rules if r.verdict.startswith(("CANDIDATA", "VALIDADA"))]
    if not active:
        return []
    flags = {code: flag for code, _, flag in rules(low_gex_cut)}
    lines = []
    for decision in decisions:
        if _ny(decision.open_time).date() != day:
            continue
        hit = [r for r in active if flags[r.code](decision)]
        if hit:
            names = ", ".join(f"{r.code} {r.label.lower()}" for r in hit)
            lines.append(f"{_ny(decision.open_time):%H:%M} {decision.root} "
                         f"{'L' if decision.side == 'long' else 'C'} {decision.money:+.2f} $ → {names}")
    if not lines:
        return [f"✅ Ventaja por resta (H13): hoy no entraste en tus condiciones perdedoras "
                f"({', '.join(r.code for r in active)})."]
    return ["✂️ VENTAJA POR RESTA (H13): entradas en condiciones donde históricamente pierdes"] + lines


def to_dict(report: SubtractionReport) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(report)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
