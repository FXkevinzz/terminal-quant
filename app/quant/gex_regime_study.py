"""H6: does the closing gamma regime add information to the HAR-RV forecast?

Preregistered in docs/research/hypotheses.yaml (2026-11-28). Forward only:
each row is a daily end-of-day snapshot recorded by the maintenance task
(``atas_gex_levels.snapshot_kind = 'daily'``). For the snapshot of session D
the target is session D+1:

    surprise = log(RV_{D+1} / HAR-RV forecast_{D+1})

A positive mean surprise means the session was more volatile than HAR
expected. H6 says the surprise is larger after a negative-gamma close than
after a positive one (Welch, one-sided, alpha 0.05). Nothing is evaluated
until the preregistered minimum sample exists, so the result cannot be peeked
at and re-specified along the way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timezone
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import numpy as np
from scipy import stats

from app.quant.volatility_forecast import Session, evaluate, load_sessions, session_day

MIN_SESSIONS = 60
MIN_PER_REGIME = 15
ALPHA = 0.05


@dataclass(frozen=True)
class Snapshot:
    day: date  # session D the snapshot closes
    regime: str
    confidence: Optional[str]
    expected_move_session: Optional[float]


@dataclass
class GroupStats:
    n: int
    mean_surprise: Optional[float]
    mean_range_em: Optional[float]


@dataclass
class H6Report:
    status: str  # "insuficiente" | "evaluada"
    snapshots: int
    paired_sessions: int
    min_sessions: int = MIN_SESSIONS
    min_per_regime: int = MIN_PER_REGIME
    groups: dict[str, GroupStats] = field(default_factory=dict)
    primary_t: Optional[float] = None
    primary_p: Optional[float] = None
    secondary_range_p: Optional[float] = None
    secondary_robust_p: Optional[float] = None
    passed: Optional[bool] = None
    notes: list[str] = field(default_factory=list)


def load_daily_snapshots(path: Path, symbol: str = "ES") -> list[Snapshot]:
    if not path.exists():
        return []
    with duckdb.connect(str(path), read_only=True) as connection:
        columns = {row[0] for row in connection.execute("DESCRIBE atas_gex_levels").fetchall()}
        if "snapshot_kind" not in columns:
            return []
        rows = connection.execute(
            "SELECT market_time, regime, regime_confidence, expected_move_session FROM atas_gex_levels "
            "WHERE symbol = ? AND snapshot_kind = 'daily' ORDER BY market_time",
            [symbol],
        ).fetchall()
    by_day: dict[date, Snapshot] = {}
    for market_time, regime, confidence, em in rows:
        day = session_day(market_time.replace(tzinfo=timezone.utc))
        by_day[day] = Snapshot(day, regime, confidence, em)  # last snapshot of the day wins
    return [by_day[day] for day in sorted(by_day)]


def _one_sided_welch(a: Sequence[float], b: Sequence[float]) -> tuple[Optional[float], Optional[float]]:
    """t and p for mean(a) > mean(b)."""
    if len(a) < 2 or len(b) < 2:
        return None, None
    result = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    return float(result.statistic), float(result.pvalue)


def evaluate_h6(snapshots: Sequence[Snapshot], sessions: Sequence[Session]) -> H6Report:
    report = H6Report(status="insuficiente", snapshots=len(snapshots), paired_sessions=0)
    if not snapshots or not sessions:
        report.notes.append("Sin instantáneas diarias o sin sesiones de 15 min.")
        return report
    forecasts, realized, days = evaluate(sessions)
    har = {day: (float(f), float(r)) for day, f, r in zip(days, forecasts["HAR-RV"], realized)}
    order = [session.day for session in sessions]
    index = {day: i for i, day in enumerate(order)}
    rows = []  # (regime, robust, surprise, range_em)
    for snap in snapshots:
        i = index.get(snap.day)
        if i is None or i + 1 >= len(sessions) or snap.regime not in ("positive", "negative"):
            continue
        target = sessions[i + 1]
        if target.day not in har:
            continue
        forecast, rv = har[target.day]
        surprise = math.log(max(rv, 1e-12) / max(forecast, 1e-12))
        range_em = (target.high - target.low) / snap.expected_move_session if snap.expected_move_session else None
        rows.append((snap.regime, snap.confidence == "robust", surprise, range_em))
    report.paired_sessions = len(rows)

    def group(regime: str, robust_only: bool = False) -> list[tuple]:
        return [row for row in rows if row[0] == regime and (row[1] or not robust_only)]

    for regime in ("negative", "positive"):
        members = group(regime)
        ranges = [row[3] for row in members if row[3] is not None]
        report.groups[regime] = GroupStats(
            n=len(members),
            mean_surprise=float(np.mean([row[2] for row in members])) if members else None,
            mean_range_em=float(np.mean(ranges)) if ranges else None,
        )
    negative, positive = group("negative"), group("positive")
    if len(rows) < MIN_SESSIONS or min(len(negative), len(positive)) < MIN_PER_REGIME:
        report.notes.append(
            f"Muestra insuficiente: {len(rows)} sesiones emparejadas "
            f"({len(negative)} negativas, {len(positive)} positivas); se necesitan "
            f"{MIN_SESSIONS} y {MIN_PER_REGIME} por régimen. No se evalúa antes (prerregistro)."
        )
        return report

    report.status = "evaluada"
    report.primary_t, report.primary_p = _one_sided_welch([r[2] for r in negative], [r[2] for r in positive])
    _, report.secondary_range_p = _one_sided_welch(
        [r[3] for r in negative if r[3] is not None], [r[3] for r in positive if r[3] is not None]
    )
    _, report.secondary_robust_p = _one_sided_welch(
        [r[2] for r in group("negative", True)], [r[2] for r in group("positive", True)]
    )

    def same_sign(values_a: list, values_b: list) -> bool:
        return bool(values_a and values_b and np.mean(values_a) > np.mean(values_b))

    secondary_ok = same_sign(
        [r[3] for r in negative if r[3] is not None], [r[3] for r in positive if r[3] is not None]
    ) and same_sign([r[2] for r in group("negative", True)], [r[2] for r in group("positive", True)])
    report.passed = bool(report.primary_p is not None and report.primary_p < ALPHA and secondary_ok)
    return report


def run_h6(live_path: Path, duckdb_path: Optional[Path] = None, symbol: str = "ES") -> H6Report:
    try:
        sessions = load_sessions(symbol, duckdb_path)
    except duckdb.Error:  # no bars imported yet
        sessions = []
    return evaluate_h6(load_daily_snapshots(live_path, symbol), sessions)
