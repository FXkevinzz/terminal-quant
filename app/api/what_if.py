"""
What-If Simulation Engine.
Computes deterministic sensitivity recalculations:
- What if Spot moves to X? (recalculates distances, relative zone, sweep status).
- What if VIX moves to Y? (recalculates Expected Move bounds, term structure, flags like size_minimo).
- What if Basis changes to Z? (recalculates future equivalents like MNQ/MES).
- Recalculates bias score and active risk flags dynamically.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
from app.briefing.schemas import (
    BriefingContext,
    GammaRegime,
    MarketRegime,
)
from app.quant.bias_engine import BiasEngine
from app.quant.gamma_analytics import analyze_gamma_positioning
from app.quant.volatility import calculate_implied_move, classify_vix_term_structure
from app.risk.evaluator import RiskEvaluator


@dataclass
class WhatIfRequest:
    spot: Optional[float] = None
    vix: Optional[float] = None
    vix3m: Optional[float] = None
    basis: Optional[float] = None
    instrument: str = "SPX"
    gamma_regime: Optional[GammaRegime] = None


@dataclass
class WhatIfResponse:
    simulated_spot: float
    simulated_vix: float
    simulated_basis: Optional[float]
    implied_move: Dict[str, Any]
    term_structure: str
    term_structure_ratio: float
    gamma_position: Dict[str, Any]
    bias_score: int
    bias_label: str
    bias_confidence: int
    active_flags: List[str]
    recommended_size: str
    is_no_trade: bool
    no_trade_reason: str
    future_equivalent_spot: Optional[float]
    summary_impact: str


def simulate_what_if(ctx: BriefingContext, req: WhatIfRequest) -> WhatIfResponse:
    """
    Recalculates market facts under simulated parameters.
    """
    base_instrument = ctx.instruments.get(req.instrument.upper())
    base_spot = (
        req.spot
        if req.spot is not None
        else (base_instrument.spot if base_instrument else 7366.0)
    )
    base_vix = req.vix if req.vix is not None else (ctx.regime.vix if ctx.regime.vix else 27.0)

    # 1. Recalculate Expected Move
    new_move = calculate_implied_move(spot=base_spot, vix=base_vix, k_sigma=1.0)

    # 2. Recalculate Term Structure
    vix3m_val = req.vix3m if req.vix3m is not None else 20.5
    ts_struct, ts_ratio = classify_vix_term_structure(vix=base_vix, vix3m=vix3m_val)

    # 3. Recalculate Gamma Positioning with simulated spot
    temp_inst = base_instrument.model_copy() if base_instrument else None
    if temp_inst:
        temp_inst.spot = base_spot
        new_pos = analyze_gamma_positioning(temp_inst)
    else:
        new_pos = None

    # 4. Construct simulated regime
    sim_regime = MarketRegime(
        gamma_regime=req.gamma_regime or ctx.regime.gamma_regime,
        gamma_window=ctx.regime.gamma_window,
        vix=base_vix,
        vix_term_structure=ts_struct,
        vix_change_percentile_since_1990=ctx.regime.vix_change_percentile_since_1990,
        implied_move=new_move,
    )

    # 5. Evaluate Risk Flags
    risk_eval = RiskEvaluator()
    g_flip = base_instrument.g_flip if base_instrument else None
    active_flags, rec_size, is_no_trade, no_trade_reason = risk_eval.evaluate_flags(
        ref_datetime=ctx.generated_at,
        regime=sim_regime,
        data_health=ctx.data_health,
        spot=base_spot,
        g_flip=g_flip,
        events=ctx.events,
        session=ctx.session.value,
    )

    # 6. Recalculate Bias
    bias_eng = BiasEngine()
    sim_bias = bias_eng.calculate_bias(
        regime=sim_regime,
        spx_pos=new_pos,
        active_flags=active_flags,
    )

    # 7. Future Equivalent
    basis_val = req.basis if req.basis is not None else (ctx.basis_data.get("ES_SPX").basis_value if "ES_SPX" in ctx.basis_data else 25.0)
    future_spot = round(base_spot + basis_val, 2) if basis_val is not None else None

    # Summary narrative
    diff_vix = base_vix - (ctx.regime.vix or base_vix)
    diff_spot = base_spot - (
        base_instrument.spot if base_instrument else base_spot
    )
    summary_parts = []
    if diff_spot != 0:
        summary_parts.append(f"Spot {diff_spot:+.1f} pts (zona: {new_pos.relative_zone if new_pos else 'normal'})")
    if diff_vix != 0:
        summary_parts.append(f"VIX {diff_vix:+.1f} pts ({ts_struct.value})")
    summary_parts.append(f"Sesgo: {sim_bias.label.value} ({sim_bias.score:+d} pts)")
    if "size_minimo" in active_flags:
        summary_parts.append("Flag size_minimo ACTIVO")

    return WhatIfResponse(
        simulated_spot=base_spot,
        simulated_vix=base_vix,
        simulated_basis=basis_val,
        implied_move=new_move.model_dump(),
        term_structure=ts_struct.value,
        term_structure_ratio=ts_ratio,
        gamma_position=asdict(new_pos) if new_pos else {},
        bias_score=sim_bias.score,
        bias_label=sim_bias.label.value,
        bias_confidence=sim_bias.confidence,
        active_flags=active_flags,
        recommended_size=rec_size.value,
        is_no_trade=is_no_trade,
        no_trade_reason=no_trade_reason,
        future_equivalent_spot=future_spot,
        summary_impact=" | ".join(summary_parts),
    )
