"""
Bias Engine (v0 - Heuristic).
Computes deterministic bias score (-100 to +100) and confidence.
All weights are explicitly loaded from YAML configuration and visible in the breakdown.
"""

from typing import Dict, List, Optional
import yaml

from app.briefing.schemas import (
    BiasFactor,
    BiasLabel,
    BiasMethod,
    BiasSummary,
    GammaRegime,
    MarketRegime,
    VixTermStructure,
)
from app.quant.gamma_analytics import GammaPositioning


DEFAULT_WEIGHTS = {
    "gamma_regime": 30.0,
    "distance_to_gflip": 20.0,
    "vix_term_structure": 15.0,
    "vix_percentile_change": 15.0,
    "retail_flow": 10.0,
    "macro_catalyst": 10.0,
}


class BiasEngine:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or DEFAULT_WEIGHTS

    @classmethod
    def from_config(cls, config_path: str = "config/settings.yaml") -> "BiasEngine":
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            weights = cfg.get("bias_weights_v0", DEFAULT_WEIGHTS)
            return cls(weights=weights)
        except Exception:
            return cls(weights=DEFAULT_WEIGHTS)

    def calculate_bias(
        self,
        regime: MarketRegime,
        spx_pos: Optional[GammaPositioning] = None,
        retail_flow_sentiment: str = "neutral",
        macro_sentiment: str = "neutral",
        active_flags: Optional[List[str]] = None,
    ) -> BiasSummary:
        factors: List[BiasFactor] = []

        # 1. Gamma Regime Factor (weight 30)
        w_gamma = self.weights.get("gamma_regime", 30.0)
        if regime.gamma_regime == GammaRegime.POSITIVE:
            gamma_dir = 1.0
        elif regime.gamma_regime == GammaRegime.NEGATIVE:
            gamma_dir = -1.0
        else:
            gamma_dir = 0.0
        factors.append(
            BiasFactor(
                name="gamma_regime",
                value=regime.gamma_regime.value,
                weight=w_gamma,
                contribution=round(gamma_dir * w_gamma, 1),
            )
        )

        # 2. Distance to G-Flip Factor (weight 20)
        w_gf = self.weights.get("distance_to_gflip", 20.0)
        if spx_pos and spx_pos.is_above_gflip is not None:
            if spx_pos.is_above_gflip:
                gf_dir = 1.0 if (spx_pos.distance_to_gflip_pct and spx_pos.distance_to_gflip_pct > 0.5) else 0.5
            else:
                gf_dir = -1.0 if (spx_pos.distance_to_gflip_pct and spx_pos.distance_to_gflip_pct < -0.5) else -0.5
            val_str = f"dist: {spx_pos.distance_to_gflip_pts:+.1f} pts" if spx_pos.distance_to_gflip_pts else "near_flip"
        else:
            gf_dir = 0.0
            val_str = "no_gflip_available"
        factors.append(
            BiasFactor(
                name="distance_to_gflip",
                value=val_str,
                weight=w_gf,
                contribution=round(gf_dir * w_gf, 1),
            )
        )

        # 3. VIX Term Structure Factor (weight 15)
        w_ts = self.weights.get("vix_term_structure", 15.0)
        if regime.vix_term_structure == VixTermStructure.CONTANGO:
            ts_dir = 1.0
        elif regime.vix_term_structure == VixTermStructure.BACKWARDATION:
            ts_dir = -1.0
        else:
            ts_dir = 0.0
        factors.append(
            BiasFactor(
                name="vix_term_structure",
                value=regime.vix_term_structure.value if regime.vix_term_structure else "unknown",
                weight=w_ts,
                contribution=round(ts_dir * w_ts, 1),
            )
        )

        # 4. VIX Change Percentile Factor (weight 15)
        w_vix_chg = self.weights.get("vix_percentile_change", 15.0)
        pct_rank = regime.vix_change_percentile_since_1990
        if pct_rank is not None:
            if pct_rank > 80.0:
                vix_dir = -1.0
            elif pct_rank < 30.0:
                vix_dir = 0.5
            else:
                vix_dir = 0.0
            vix_val_str = f"pct: {pct_rank:.1f}%"
        else:
            vix_dir = 0.0
            vix_val_str = "neutral"
        factors.append(
            BiasFactor(
                name="vix_percentile_change",
                value=vix_val_str,
                weight=w_vix_chg,
                contribution=round(vix_dir * w_vix_chg, 1),
            )
        )

        # 5. Retail Flow Factor (weight 10)
        w_rf = self.weights.get("retail_flow", 10.0)
        # Heavy panic retail selling is often a short-term contrarian bounce signal (+0.5)
        if retail_flow_sentiment == "capitulation_selling":
            rf_dir = 0.5
        elif retail_flow_sentiment == "euphoria_buying":
            rf_dir = -0.5
        else:
            rf_dir = 0.0
        factors.append(
            BiasFactor(
                name="retail_flow",
                value=retail_flow_sentiment,
                weight=w_rf,
                contribution=round(rf_dir * w_rf, 1),
            )
        )

        # 6. Macro Catalyst Factor (weight 10)
        w_cat = self.weights.get("macro_catalyst", 10.0)
        if macro_sentiment == "bullish_catalyst":
            cat_dir = 1.0
        elif macro_sentiment == "bearish_catalyst":
            cat_dir = -1.0
        else:
            cat_dir = 0.0
        factors.append(
            BiasFactor(
                name="macro_catalyst",
                value=macro_sentiment,
                weight=w_cat,
                contribution=round(cat_dir * w_cat, 1),
            )
        )

        # Calculate final total score (-100 to +100)
        total_score = sum(f.contribution for f in factors)
        clamped_score = int(max(-100, min(100, round(total_score))))

        # Classify label
        if clamped_score >= 50:
            label = BiasLabel.MUY_ALCISTA
        elif clamped_score >= 15:
            label = BiasLabel.ALCISTA
        elif clamped_score > -15:
            label = BiasLabel.NEUTRAL
        elif clamped_score > -50:
            label = BiasLabel.BAJISTA
        else:
            label = BiasLabel.MUY_BAJISTA

        # Calculate confidence based on factor consensus
        positive_contributions = sum(f.contribution for f in factors if f.contribution > 0)
        negative_contributions = abs(sum(f.contribution for f in factors if f.contribution < 0))
        max_possible = sum(f.weight for f in factors)

        if max_possible > 0:
            dominant = max(positive_contributions, negative_contributions)
            # If dominant factor is > 70% of total weights, confidence is high; if close to 50/50, confidence drops
            raw_confidence = (dominant / max_possible) * 100.0
            confidence = int(max(40, min(95, round(raw_confidence))))
        else:
            confidence = 50

        return BiasSummary(
            score=clamped_score,
            label=label,
            confidence=confidence,
            method=BiasMethod.HEURISTIC_V0,
            brier_score=None,
            factors=factors,
            flags=active_flags or [],
        )
