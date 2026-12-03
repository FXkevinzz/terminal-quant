"""CME open-interest report structures and max pain.

The report itself is built from the real ES/NQ option chain read through
ATAS (``app.quant.chain_summary.build_oi_report``). The former ``CmeClient``
returned hand-written open interest copied from screenshots and was removed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List



logger = logging.getLogger(__name__)



@dataclass
class CmeStrikeOiNode:
    strike: float
    call_oi: int
    put_oi: int
    total_oi: int


@dataclass
class CmeExpirationOiSummary:
    expiration: str                   # e.g. "2026-11-11" or "ALL <= 40D"
    call_oi_total: int
    put_oi_total: int
    pc_ratio: float
    call_wall_es: float
    put_wall_es: float
    major_wall_es: float
    max_pain_es: float
    # Converted levels (ES -> SPX -> SPY)
    call_wall_spx: float
    put_wall_spx: float
    major_wall_spx: float
    max_pain_spx: float
    call_wall_spy: float
    put_wall_spy: float
    major_wall_spy: float
    max_pain_spy: float
    strike_profile: List[CmeStrikeOiNode] = field(default_factory=list)


@dataclass
class CmeEsReport:
    trade_date: str                   # YYYY-MM-DD
    contract_month: str               # e.g. "DEC 26"
    settle_price: float               # e.g. 7574.25
    last_price: float                 # e.g. 7577.00
    change_pct: float                 # e.g. +0.43%
    total_futures_oi: int             # e.g. 2,003,789
    basis_es_spx: float               # e.g. +24.3 pts
    front_day_summary: CmeExpirationOiSummary
    total_40d_summary: CmeExpirationOiSummary
    included_expirations: List[str]   # ["11-11", "11-12", "11-13", ...]
    as_of: str                        # ISO UTC


def calculate_max_pain(strikes: List[float], call_ois: List[int], put_ois: List[int]) -> float:
    """Calculates Max Pain strike (strike minimizing total dollar value of calls and puts)."""
    if not strikes:
        return 0.0
    min_loss = float("inf")
    best_strike = strikes[0]
    for s_eval in strikes:
        total_loss = 0.0
        for s, c_oi, p_oi in zip(strikes, call_ois, put_ois):
            # Call loss if price settles at s_eval: max(0, s_eval - s) * c_oi
            if s_eval > s:
                total_loss += (s_eval - s) * c_oi
            # Put loss if price settles at s_eval: max(0, s - s_eval) * p_oi
            if s > s_eval:
                total_loss += (s - s_eval) * p_oi
        if total_loss < min_loss:
            min_loss = total_loss
            best_strike = s_eval
    return best_strike
