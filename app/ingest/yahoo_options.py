"""Options-chain summary structures and a Black-Scholes gamma helper.

The summary is computed from the real ATAS chain
(``app.quant.chain_summary.build_chain_summary``). The former
``YahooOptionsClient`` returned a "calibrated" model with fixed numbers from
screenshots (spot 7,592.40, GEX +3,002 M...) and was removed.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)



def norm_pdf(x: float) -> float:
    """Standard normal probability density function."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def calculate_gamma(spot: float, strike: float, time_to_exp: float, iv: float, r: float = 0.045) -> float:
    """
    Standard Black-Scholes Gamma:
    d1 = (ln(S/K) + (r + 0.5*sigma^2)*T) / (sigma*sqrt(T))
    Gamma = N'(d1) / (S * sigma * sqrt(T))
    """
    if spot <= 0 or strike <= 0 or time_to_exp <= 0 or iv <= 0:
        return 0.0
    sigma_sqrt_t = iv * math.sqrt(time_to_exp)
    if sigma_sqrt_t <= 0:
        return 0.0
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * time_to_exp) / sigma_sqrt_t
    return norm_pdf(d1) / (spot * sigma_sqrt_t)


@dataclass
class StrikeGexNode:
    strike: float
    call_gex: float      # in millions ($M per 1% move)
    put_gex: float       # in millions ($M per 1% move, negative)
    net_gex: float       # call_gex + put_gex
    call_oi: int
    put_oi: int
    call_vol: int
    put_vol: int


@dataclass
class OptionsChainSummary:
    symbol: str
    spot: float
    gex_neto_dia_m: float
    gex_neto_total_m: float
    zero_gamma_dia: float
    zero_gamma_total: float
    iv_atm_dia_pct: float
    expected_move_1s_pts: float
    straddle_atm_pts: float
    pc_ratio_oi_dia: float
    pc_ratio_volume: float
    iv_30d_pct: float
    skew_25d_pts: float
    # Quantitative walls
    wall_gamma_dia: Dict[str, Optional[float]]    # call_wall, put_wall, major_wall, max_pain
    wall_oi_dia: Dict[str, Optional[float]]
    wall_gamma_total: Dict[str, Optional[float]]
    wall_oi_total: Dict[str, Optional[float]]
    # Profile per strike
    strike_profile: List[StrikeGexNode] = field(default_factory=list)
    # Gamma simulation curve points
    gamma_curve_prices: List[float] = field(default_factory=list)
    gamma_curve_dia_m: List[float] = field(default_factory=list)
    gamma_curve_total_m: List[float] = field(default_factory=list)
    # IV by expiration
    iv_expirations: List[str] = field(default_factory=list)
    iv_atm_by_exp: List[float] = field(default_factory=list)
    iv_25d_put_by_exp: List[float] = field(default_factory=list)
    iv_25d_call_by_exp: List[float] = field(default_factory=list)
    as_of: str = ""
