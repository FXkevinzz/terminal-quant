"""
Scorecard engine: rolling hit-rate, Brier score, R-multiple equity curve,
and Wilson CI. All calculations are deterministic (no LLM).

Sources of truth:
- session_outcomes table in SQLite (via caller-supplied list of dicts).
- Probabilities come from BriefingContext.bias.brier_score (nullable).

Wilson CI formula (95%):
    p_hat = k / n
    z = 1.96
    center = (p_hat + z²/(2n)) / (1 + z²/n)
    margin = z * sqrt(p_hat*(1-p_hat)/n + z²/(4n²)) / (1 + z²/n)
    ci_low = center - margin,  ci_high = center + margin
    Edge case n=0: return (0.0, 1.0)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
from datetime import date, timedelta


@dataclass
class ScorecardResult:
    as_of_date: str              # YYYY-MM-DD
    # Hit rate (bias direction correct)
    hit_rate_7d: Optional[float]
    hit_rate_30d: Optional[float]
    hit_rate_all: Optional[float]
    n_7d: int
    n_30d: int
    n_all: int
    # Wilson CI on 30-day window
    wilson_ci_low_30d: Optional[float]
    wilson_ci_high_30d: Optional[float]
    # Brier score (requires probability; None when heuristic_v0)
    brier_score_7d: Optional[float]
    brier_score_30d: Optional[float]
    # R-multiple equity curve stats
    expected_value_r: Optional[float]   # mean R across all sessions with r_multiple

    def to_db_dict(self) -> dict:
        return {
            "as_of_date": self.as_of_date,
            "hit_rate_7d": self.hit_rate_7d,
            "hit_rate_30d": self.hit_rate_30d,
            "hit_rate_all": self.hit_rate_all,
            "brier_score_7d": self.brier_score_7d,
            "brier_score_30d": self.brier_score_30d,
            "expected_value_r": self.expected_value_r,
            "wilson_ci_low_30d": self.wilson_ci_low_30d,
            "wilson_ci_high_30d": self.wilson_ci_high_30d,
            "n_7d": self.n_7d,
            "n_30d": self.n_30d,
            "n_all": self.n_all,
        }


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval at 95% confidence. Returns (ci_low, ci_high)."""
    if n == 0:
        return 0.0, 1.0
    z = 1.96
    p_hat = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _hit_rate(outcomes: list[dict]) -> Optional[float]:
    """Fraction where bias_direction_correct == 1. None if no data."""
    valid = [o for o in outcomes if o.get("bias_direction_correct") is not None]
    if not valid:
        return None
    return sum(1 for o in valid if o["bias_direction_correct"] == 1) / len(valid)


def _brier_score(outcomes: list[dict]) -> Optional[float]:
    """
    Brier score = mean( (p_forecast - outcome)^2 ).
    Uses stored brier_probability if available.
    Returns None if no session has probability data.
    """
    pairs = [
        (o["brier_probability"], o["bias_direction_correct"])
        for o in outcomes
        if o.get("brier_probability") is not None
        and o.get("bias_direction_correct") is not None
    ]
    if not pairs:
        return None
    return sum((p - r) ** 2 for p, r in pairs) / len(pairs)


def _filter_window(
    outcomes: list[dict], as_of: date, days: int
) -> list[dict]:
    cutoff = as_of - timedelta(days=days)
    return [
        o for o in outcomes
        if o.get("session_date") and date.fromisoformat(o["session_date"]) >= cutoff
    ]


def compute_scorecard(
    outcomes: list[dict],
    as_of_date: str,
) -> ScorecardResult:
    """
    Compute rolling scorecard from a list of session_outcomes dicts.

    Each dict must have at minimum:
      - session_date (YYYY-MM-DD)
      - bias_direction_correct (0|1|None)
      - r_multiple_achieved (float|None)
      - brier_probability (float|None)   <- optional field, may be absent
    """
    as_of = date.fromisoformat(as_of_date)
    outcomes_7d = _filter_window(outcomes, as_of, 7)
    outcomes_30d = _filter_window(outcomes, as_of, 30)
    outcomes_all = outcomes

    hr_7d = _hit_rate(outcomes_7d)
    hr_30d = _hit_rate(outcomes_30d)
    hr_all = _hit_rate(outcomes_all)

    # Wilson CI on 30d
    valid_30 = [o for o in outcomes_30d if o.get("bias_direction_correct") is not None]
    n_30 = len(valid_30)
    k_30 = sum(1 for o in valid_30 if o["bias_direction_correct"] == 1)
    ci_low_30, ci_high_30 = wilson_ci_95(k_30, n_30)

    # Brier
    bs_7d = _brier_score(outcomes_7d)
    bs_30d = _brier_score(outcomes_30d)

    # R-multiple EV (all history)
    r_vals = [o["r_multiple_achieved"] for o in outcomes_all if o.get("r_multiple_achieved") is not None]
    ev_r = sum(r_vals) / len(r_vals) if r_vals else None

    return ScorecardResult(
        as_of_date=as_of_date,
        hit_rate_7d=hr_7d,
        hit_rate_30d=hr_30d,
        hit_rate_all=hr_all,
        n_7d=len([o for o in outcomes_7d if o.get("bias_direction_correct") is not None]),
        n_30d=n_30,
        n_all=len([o for o in outcomes_all if o.get("bias_direction_correct") is not None]),
        wilson_ci_low_30d=ci_low_30 if n_30 > 0 else None,
        wilson_ci_high_30d=ci_high_30 if n_30 > 0 else None,
        brier_score_7d=bs_7d,
        brier_score_30d=bs_30d,
        expected_value_r=ev_r,
    )
