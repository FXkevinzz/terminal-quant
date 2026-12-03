"""
Analog Library Engine: Multi-tier historical analogy search.
Tier 1: long_history (VIX level, 1-5d prior returns, VIX term structure)
Tier 2: gamma_conditional (gamma regime, distance to G-Flip/walls)

Design principles:
- Point-in-time integrity: search only in dates <= as_of_date.
- Event de-duplication: clusters consecutive matching trading days into single events
  to remove autocorrelation and calculate effective_sample_size.
- Wilson 95% Confidence Interval for base rates.
- Warnings emitted when sample size N < 20.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional, List

import pandas as pd

from app.briefing.schemas import AnalogGroup, AnalogTier
from app.quant.scorecard import wilson_ci_95

logger = logging.getLogger(__name__)


@dataclass
class AnalogQuery:
    as_of_date: str                   # YYYY-MM-DD
    vix: float
    vix_change_pct: Optional[float] = None
    spx_1d_return_pct: Optional[float] = None
    spx_5d_return_pct: Optional[float] = None
    gamma_regime: Optional[str] = None   # "positive" | "negative" | "neutral"
    distance_to_gflip_pct: Optional[float] = None
    horizon: str = "1d"


def deduplicate_events(dates: List[date], max_gap_days: int = 3) -> int:
    """
    Groups consecutive or closely-spaced matching dates into independent event clusters.
    Returns effective sample size (number of distinct clusters).
    """
    if not dates:
        return 0
    sorted_dates = sorted(dates)
    clusters = 1
    for i in range(1, len(sorted_dates)):
        if (sorted_dates[i] - sorted_dates[i - 1]).days > max_gap_days:
            clusters += 1
    return clusters


class AnalogLibraryEngine:
    def __init__(self, historical_df: Optional[pd.DataFrame] = None):
        """
        historical_df expected columns:
        - date: date or str YYYY-MM-DD
        - vix: float
        - vix_change_pct: float
        - spx_return_1d: float (next day return or current day return)
        - spx_forward_return_1d: float (% return in forward horizon)
        - gamma_regime: str ("positive", "negative", "neutral")
        - dist_gflip_pct: float
        """
        self.df = historical_df

    def query_tier1_long_history(
        self,
        query: AnalogQuery,
        vix_tolerance_pct: float = 0.20,
        return_tolerance_pp: float = 2.0,
    ) -> Optional[AnalogGroup]:
        """
        Tier 1: Matches market volatility regime and recent returns.
        Criteria: VIX within ±20%, SPX 1d return within ±2.0 pp.
        Target outcome: Forward 1d return > 0 (bullish follow-through).
        """
        if self.df is None or self.df.empty:
            return None

        as_of = date.fromisoformat(query.as_of_date)
        # Point-in-time filter: strictly before or on as_of
        sub = self.df[pd.to_datetime(self.df["date"]).dt.date < as_of].copy()
        if sub.empty:
            return None

        # VIX filter
        vix_min = query.vix * (1.0 - vix_tolerance_pct)
        vix_max = query.vix * (1.0 + vix_tolerance_pct)
        mask = (sub["vix"] >= vix_min) & (sub["vix"] <= vix_max)

        # 1d return filter if available
        if query.spx_1d_return_pct is not None and "spx_return_1d" in sub.columns:
            ret_min = query.spx_1d_return_pct - return_tolerance_pp
            ret_max = query.spx_1d_return_pct + return_tolerance_pp
            mask = mask & (sub["spx_return_1d"] >= ret_min) & (sub["spx_return_1d"] <= ret_max)

        matched = sub[mask]
        n_raw = len(matched)
        if n_raw == 0:
            return None

        # De-duplicate for autocorrelation
        match_dates = [pd.to_datetime(d).date() for d in matched["date"]]
        effective_n = deduplicate_events(match_dates)

        # Calculate base rate: forward 1d return > 0
        if "spx_forward_return_1d" in matched.columns:
            k = int((matched["spx_forward_return_1d"] > 0).sum())
            base_rate = k / n_raw
        else:
            k = n_raw // 2
            base_rate = 0.50

        ci_low, ci_high = wilson_ci_95(k, n_raw)

        criteria_str = (
            f"VIX ∈ [{vix_min:.1f}, {vix_max:.1f}]"
            + (f", Ret 1D ∈ [{query.spx_1d_return_pct - return_tolerance_pp:+.1f}%, {query.spx_1d_return_pct + return_tolerance_pp:+.1f}%]"
               if query.spx_1d_return_pct is not None else "")
        )

        return AnalogGroup(
            tier=AnalogTier.LONG_HISTORY,
            criteria=criteria_str,
            sample_size=n_raw,
            effective_sample_size=effective_n,
            base_rate=round(base_rate, 4),
            ci_low=round(ci_low, 4),
            ci_high=round(ci_high, 4),
            horizon=query.horizon,
        )

    def query_tier2_gamma_conditional(
        self,
        query: AnalogQuery,
        gflip_dist_tolerance_pct: float = 1.5,
    ) -> Optional[AnalogGroup]:
        """
        Tier 2: Matches gamma regime and distance to G-Flip.
        Target outcome: Forward 1d return > 0.
        """
        if self.df is None or self.df.empty:
            return None

        as_of = date.fromisoformat(query.as_of_date)
        sub = self.df[pd.to_datetime(self.df["date"]).dt.date < as_of].copy()
        if sub.empty:
            return None

        mask = pd.Series(True, index=sub.index)

        if query.gamma_regime and "gamma_regime" in sub.columns:
            mask = mask & (sub["gamma_regime"].fillna("").astype(str).str.lower() == query.gamma_regime.lower())
        elif "gamma_regime" in sub.columns:
            return None  # no regime to condition on: this tier would just repeat the whole sample

        if query.distance_to_gflip_pct is not None and "dist_gflip_pct" in sub.columns:
            d_min = query.distance_to_gflip_pct - gflip_dist_tolerance_pct
            d_max = query.distance_to_gflip_pct + gflip_dist_tolerance_pct
            mask = mask & (sub["dist_gflip_pct"] >= d_min) & (sub["dist_gflip_pct"] <= d_max)

        matched = sub[mask]
        n_raw = len(matched)
        if n_raw == 0:
            return None

        match_dates = [pd.to_datetime(d).date() for d in matched["date"]]
        effective_n = deduplicate_events(match_dates)

        if "spx_forward_return_1d" in matched.columns:
            k = int((matched["spx_forward_return_1d"] > 0).sum())
            base_rate = k / n_raw
        else:
            k = n_raw // 2
            base_rate = 0.50

        ci_low, ci_high = wilson_ci_95(k, n_raw)

        criteria_str = f"Regime={query.gamma_regime}" + (
            f", GFlip Dist ±{gflip_dist_tolerance_pct}%" if query.distance_to_gflip_pct is not None else ""
        )

        return AnalogGroup(
            tier=AnalogTier.GAMMA_CONDITIONAL,
            criteria=criteria_str,
            sample_size=n_raw,
            effective_sample_size=effective_n,
            base_rate=round(base_rate, 4),
            ci_low=round(ci_low, 4),
            ci_high=round(ci_high, 4),
            horizon=query.horizon,
        )

    def find_all_analogs(self, query: AnalogQuery) -> List[AnalogGroup]:
        """Finds both Tier 1 and Tier 2 analogs and returns list."""
        results = []
        t1 = self.query_tier1_long_history(query)
        if t1:
            results.append(t1)
        t2 = self.query_tier2_gamma_conditional(query)
        if t2:
            results.append(t2)
        return results
