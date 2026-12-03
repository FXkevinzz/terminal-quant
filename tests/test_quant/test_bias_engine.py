"""
Tests for Bias Engine:
- Ponderation of factors with weights from config.
- Correct score calculation (-100 to +100).
- Label assignment (muy_alcista, alcista, neutral, bajista, muy_bajista).
- Confidence metric based on factor convergence.
"""

from app.briefing.schemas import (
    BiasLabel,
    GammaRegime,
    MarketRegime,
    VixTermStructure,
)
from app.quant.bias_engine import BiasEngine
from app.quant.gamma_analytics import GammaPositioning


def test_bullish_bias_calculation():
    engine = BiasEngine()
    regime = MarketRegime(
        gamma_regime=GammaRegime.POSITIVE,
        vix=14.0,
        vix_term_structure=VixTermStructure.CONTANGO,
        vix_change_percentile_since_1990=20.0,
    )
    pos = GammaPositioning(
        symbol="SPX",
        spot=7550.0,
        g_flip=7500.0,
        distance_to_gflip_pts=50.0,
        distance_to_gflip_pct=0.66,
        is_above_gflip=True,
        call_wall=7600.0,
        distance_to_call_wall_pts=50.0,
        distance_to_call_wall_pct=0.66,
        put_wall=7450.0,
        distance_to_put_wall_pts=100.0,
        distance_to_put_wall_pct=1.32,
        relative_zone="between_gflip_and_call_wall",
        sweep_zones=[],
    )

    summary = engine.calculate_bias(regime=regime, spx_pos=pos)

    assert summary.score > 30
    assert summary.label in (BiasLabel.ALCISTA, BiasLabel.MUY_ALCISTA)
    assert summary.confidence >= 70
    assert len(summary.factors) == 6
    # Sum of factor weights must be 100
    assert sum(f.weight for f in summary.factors) == 100.0


def test_neutral_bias_conflicting_factors():
    engine = BiasEngine()
    # Negative gamma (-30) and backwardation (-15), but retail panic selling gives contrarian bounce (+5)
    regime = MarketRegime(
        gamma_regime=GammaRegime.NEGATIVE,
        vix=27.0,
        vix_term_structure=VixTermStructure.BACKWARDATION,
        vix_change_percentile_since_1990=99.9,
    )
    summary = engine.calculate_bias(
        regime=regime,
        spx_pos=None,
        retail_flow_sentiment="capitulation_selling",
        macro_sentiment="neutral",
    )

    # Score should be negative or neutral with reduced confidence
    assert -80 <= summary.score <= 0
    assert summary.confidence <= 75
