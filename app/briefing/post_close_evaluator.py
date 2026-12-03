"""
Post-close evaluator: compares actual session outcome against predicted scenarios
in a BriefingContext. Produces a SessionOutcome dict suitable for INSERT into
the session_outcomes SQLite table.

Design constraints:
- Zero look-ahead bias: only consumes data passed in by caller.
- No LLM calls.
- R-multiple calculation: (actual_move - entry) / (entry - stop) for long;
  reversed for short. Returns None when entry/stop unavailable.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from typing import Optional

from app.briefing.schemas import BriefingContext, Scenario

logger = logging.getLogger(__name__)


@dataclass
class SessionOutcome:
    report_id: str
    session_date: str          # YYYY-MM-DD
    session_type: str
    spx_open: Optional[float]
    spx_close: Optional[float]
    actual_change_pct: Optional[float]
    scenario_triggered: str    # 'A' | 'B' | 'C' | 'NONE'
    targets_hit: list[float]   # prices actually reached
    implied_move_actual: Optional[float]  # abs(close - open)
    bias_direction_correct: Optional[bool]
    r_multiple_achieved: Optional[float]

    def to_db_dict(self) -> dict:
        d = asdict(self)
        d["targets_hit"] = json.dumps(d["targets_hit"])
        d["bias_direction_correct"] = (
            int(d["bias_direction_correct"])
            if d["bias_direction_correct"] is not None
            else None
        )
        return d


def _scenario_triggered(
    scenarios: list[Scenario],
    spx_open: float,
    spx_close: float,
    spx_low: float,
    spx_high: float,
) -> tuple[str, list[float], Optional[float]]:
    """
    Determine which scenario (A/B/C) was triggered and which targets were hit.

    A scenario is "triggered" when at least one of its trigger prices was
    touched during the session (using high/low range).

    Among triggered scenarios, pick the one whose first trigger is closest to
    actual direction of price action.

    Returns (scenario_id, targets_hit, r_multiple).
    """
    triggered: list[tuple[str, Scenario]] = []

    for sc in scenarios:
        # Check if any trigger level was touched
        for trig in sc.trigger:
            price = trig.price if hasattr(trig, "price") else None
            if price is None:
                continue
            if spx_low <= price <= spx_high:
                triggered.append((sc.id, sc))
                break

    if not triggered:
        return "NONE", [], None

    # Pick the scenario whose direction matches actual move
    actual_move = spx_close - spx_open
    best_id = "NONE"
    best_sc = None
    best_score = float("inf")

    for sc_id, sc in triggered:
        name_lower = sc.name.lower()
        expected_sign = 0
        if any(w in name_lower for w in ["alcista", "bull", "gap up", "rebote"]):
            expected_sign = 1
        elif any(w in name_lower for w in ["bajista", "bear", "caída", "gap down"]):
            expected_sign = -1

        sign_match = (expected_sign * actual_move >= 0) if expected_sign != 0 else True
        score = 0 if sign_match else 1
        if score < best_score:
            best_score = score
            best_id = sc_id
            best_sc = sc

    # Collect targets hit
    targets_hit: list[float] = []
    if best_sc and best_sc.targets:
        for tgt in best_sc.targets:
            price = tgt.price if hasattr(tgt, "price") else None
            if price is not None and spx_low <= price <= spx_high:
                targets_hit.append(price)

    # R-multiple
    r_multiple: Optional[float] = None
    if best_sc and best_sc.entry is not None and best_sc.stop is not None:
        entry = best_sc.entry
        stop = best_sc.stop
        risk = abs(entry - stop)
        if risk > 0:
            if entry > stop:
                # Long
                r_multiple = (spx_close - entry) / risk
            else:
                # Short
                r_multiple = (entry - spx_close) / risk

    return best_id, targets_hit, r_multiple


def evaluate_session(
    ctx: BriefingContext,
    spx_open: float,
    spx_close: float,
    spx_low: float,
    spx_high: float,
    session_date: str,
) -> SessionOutcome:
    """
    Main entry point. Caller provides actual OHLC for SPX on the session date.
    Returns a SessionOutcome ready to be persisted.
    """
    actual_change_pct: Optional[float] = None
    if spx_open and spx_open != 0:
        actual_change_pct = (spx_close - spx_open) / spx_open * 100.0

    implied_move_actual: Optional[float] = abs(spx_close - spx_open) if spx_open else None

    # Bias direction check
    bias_correct: Optional[bool] = None
    if ctx.bias and ctx.bias.score is not None and actual_change_pct is not None:
        bias_bullish = ctx.bias.score > 0
        actual_up = actual_change_pct > 0
        bias_correct = bias_bullish == actual_up

    # Scenario matching
    scenario_triggered = "NONE"
    targets_hit: list[float] = []
    r_multiple: Optional[float] = None

    if ctx.scenarios:
        scenario_triggered, targets_hit, r_multiple = _scenario_triggered(
            ctx.scenarios, spx_open, spx_close, spx_low, spx_high
        )

    return SessionOutcome(
        report_id=ctx.report_id,
        session_date=session_date,
        session_type=ctx.session,
        spx_open=spx_open,
        spx_close=spx_close,
        actual_change_pct=actual_change_pct,
        scenario_triggered=scenario_triggered,
        targets_hit=targets_hit,
        implied_move_actual=implied_move_actual,
        bias_direction_correct=bias_correct,
        r_multiple_achieved=r_multiple,
    )
