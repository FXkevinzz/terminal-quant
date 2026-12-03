"""
Gamma Analytics Engine.
Calculates:
- Spot distance to Call Wall, Put Wall, and G-Flip (points and percentage).
- Market position relative to key option structures.
- Gamma sweep / acceleration zones (strikes with large negative gamma exposure).
"""

from dataclasses import dataclass
from typing import List, Optional
from app.briefing.schemas import InstrumentLevels


@dataclass
class GammaPositioning:
    symbol: str
    spot: float
    g_flip: Optional[float]
    distance_to_gflip_pts: Optional[float]
    distance_to_gflip_pct: Optional[float]
    is_above_gflip: Optional[bool]
    call_wall: Optional[float]
    distance_to_call_wall_pts: Optional[float]
    distance_to_call_wall_pct: Optional[float]
    put_wall: Optional[float]
    distance_to_put_wall_pts: Optional[float]
    distance_to_put_wall_pct: Optional[float]
    relative_zone: str  # above_call_wall, between_gflip_and_call_wall, between_put_wall_and_gflip, below_put_wall
    sweep_zones: List[str]


def analyze_gamma_positioning(inst: InstrumentLevels) -> GammaPositioning:
    spot = inst.spot
    g_flip = inst.g_flip
    cw = inst.call_wall_major
    pw = inst.put_wall_major

    dist_gf_pts = round(spot - g_flip, 2) if g_flip else None
    dist_gf_pct = round((dist_gf_pts / spot) * 100, 2) if (dist_gf_pts and spot > 0) else None
    above_gf = (spot >= g_flip) if g_flip else None

    dist_cw_pts = round(cw - spot, 2) if cw else None
    dist_cw_pct = round((dist_cw_pts / spot) * 100, 2) if (dist_cw_pts and spot > 0) else None

    dist_pw_pts = round(spot - pw, 2) if pw else None
    dist_pw_pct = round((dist_pw_pts / spot) * 100, 2) if (dist_pw_pts and spot > 0) else None

    # Determine relative positioning
    if cw and spot >= cw:
        zone = "above_call_wall"
    elif cw and g_flip and g_flip <= spot < cw:
        zone = "between_gflip_and_call_wall"
    elif pw and g_flip and pw <= spot < g_flip:
        zone = "between_put_wall_and_gflip"
    elif pw and spot < pw:
        zone = "below_put_wall"
    else:
        zone = "neutral_zone"

    # Identify sweep zones (accelerated short gamma areas)
    sweep_zones = []
    if zone == "below_put_wall":
        sweep_zones.append(f"Spot bajo Put Wall ({pw}): aceleración vendedora de dealers activa")
    if g_flip and spot < g_flip:
        sweep_zones.append(f"Régimen de gamma corta: amplificación de movimientos hasta {g_flip}")

    return GammaPositioning(
        symbol=inst.symbol,
        spot=spot,
        g_flip=g_flip,
        distance_to_gflip_pts=dist_gf_pts,
        distance_to_gflip_pct=dist_gf_pct,
        is_above_gflip=above_gf,
        call_wall=cw,
        distance_to_call_wall_pts=dist_cw_pts,
        distance_to_call_wall_pct=dist_cw_pct,
        put_wall=pw,
        distance_to_put_wall_pts=dist_pw_pts,
        distance_to_put_wall_pct=dist_pw_pct,
        relative_zone=zone,
        sweep_zones=sweep_zones,
    )
