"""
Parser for GEX Levels V4 pipe-delimited format.
Example:
SPX|V=4|UNIT=SPX|TS=2026-11-06T01:15:00.087Z|SPOT=7353.73|CW=7700|PW=7000|...|GP=strike:gamma_...
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from app.briefing.schemas import PriceLevel


class GammaNode(BaseModel):
    strike: float
    gamma: float


class GexLevelsV4Snapshot(BaseModel):
    unit: str
    version: int = 4
    timestamp: datetime
    stamp_ms: int
    book: str
    snap_hash: str
    basis: str
    mode: str
    expiry: str
    spot: float
    call_wall: float
    put_wall: float
    zero_dex: Optional[float] = None
    frictions: Dict[str, Tuple[float, str]] = Field(default_factory=dict)
    value_areas: List[float] = Field(default_factory=list)
    channels: Dict[str, Tuple[float, float]] = Field(default_factory=dict)
    put_nodes: List[float] = Field(default_factory=list)
    call_nodes: List[float] = Field(default_factory=list)
    regime: str
    balance_zone: Optional[Tuple[float, float]] = None
    expected_move_sigma: Optional[float] = None
    expected_move_anchor: Optional[float] = None
    expected_move_pct: Optional[float] = None
    volatility_zones: Dict[str, Tuple[float, float]] = Field(default_factory=dict)
    iv_percentile: Optional[float] = None
    net_gamma: Optional[float] = None
    gamma_profile: List[GammaNode] = Field(default_factory=list)
    raw_payload: str

    def calculate_g_flip(self) -> Optional[float]:
        """
        Finds the strike where dealer gamma changes from negative to positive.
        Returns the first positive strike or interpolated zero crossing.
        """
        if not self.gamma_profile:
            return None

        # Profile is sorted by strike
        sorted_profile = sorted(self.gamma_profile, key=lambda n: n.strike)
        for i in range(len(sorted_profile) - 1):
            curr_node = sorted_profile[i]
            next_node = sorted_profile[i + 1]
            if curr_node.gamma < 0 and next_node.gamma >= 0:
                # Gamma flip located between curr_node.strike and next_node.strike
                # Linear interpolation to find zero crossing:
                # y - y1 = m * (x - x1) -> 0 - y1 = m * (x - x1) -> x = x1 - y1 / m
                denom = next_node.gamma - curr_node.gamma
                if denom != 0:
                    fraction = -curr_node.gamma / denom
                    interpolated_strike = curr_node.strike + fraction * (next_node.strike - curr_node.strike)
                    return round(interpolated_strike, 2)
                return next_node.strike

        return None

    def to_price_levels(self) -> List[PriceLevel]:
        """
        Extracts structured PriceLevel objects for resistances and supports.
        """
        levels: List[PriceLevel] = []
        now_ts = self.timestamp

        # Call Wall (Resistance)
        levels.append(
            PriceLevel(
                price=self.call_wall,
                type="call_wall",
                source="gex_levels_v4",
                ts=now_ts,
                strength=5,
                expiry=self.expiry,
                description="Call Wall / Major Resistance",
            )
        )

        # Put Wall (Support)
        levels.append(
            PriceLevel(
                price=self.put_wall,
                type="put_wall",
                source="gex_levels_v4",
                ts=now_ts,
                strength=5,
                expiry=self.expiry,
                description="Put Wall / Major Support",
            )
        )

        # Zero DEX
        if self.zero_dex:
            levels.append(
                PriceLevel(
                    price=self.zero_dex,
                    type="zero_dex",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=4,
                    expiry=self.expiry,
                    description="Zero DEX (Delta Exposure Flip)",
                    greeks=["DEX"],
                )
            )

        # G-Flip
        g_flip = self.calculate_g_flip()
        if g_flip:
            levels.append(
                PriceLevel(
                    price=g_flip,
                    type="g_flip",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=4,
                    expiry=self.expiry,
                    description="G-Flip (Gamma zero crossing)",
                    greeks=["GEX"],
                )
            )

        # Frictions
        for f_name, (f_price, f_impact) in self.frictions.items():
            strength_map = {"Low": 2, "Medium": 3, "High": 4}
            levels.append(
                PriceLevel(
                    price=f_price,
                    type="friction",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=strength_map.get(f_impact, 3),
                    expiry=self.expiry,
                    description=f"{f_name} Friction ({f_impact})",
                )
            )

        # Value Areas
        for va_price in self.value_areas:
            levels.append(
                PriceLevel(
                    price=va_price,
                    type="value_area",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=3,
                    expiry=self.expiry,
                    description="Value Area High Volume/Gamma Node",
                )
            )

        # Put and Call Strike Nodes
        for p_strike in self.put_nodes:
            levels.append(
                PriceLevel(
                    price=p_strike,
                    type="put_node",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=2,
                    expiry=self.expiry,
                    description="Put Gamma Strike Node",
                )
            )

        for c_strike in self.call_nodes:
            levels.append(
                PriceLevel(
                    price=c_strike,
                    type="call_node",
                    source="gex_levels_v4",
                    ts=now_ts,
                    strength=2,
                    expiry=self.expiry,
                    description="Call Gamma Strike Node",
                )
            )

        return levels


def parse_gex_levels_v4_line(line: str) -> GexLevelsV4Snapshot:
    """
    Parses a pipe-delimited GEX Levels V4 record string.
    """
    line = line.strip()
    if not line:
        raise ValueError("Cannot parse empty line")

    parts = line.split("|")
    data_dict: Dict[str, str] = {}
    for part in parts:
        if "=" in part:
            k, v = part.split("=", 1)
            data_dict[k] = v

    # Fallback for symbol if UNIT is not explicitly set
    unit = data_dict.get("UNIT") or parts[0]

    ts_str = data_dict.get("TS", "")
    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")) if ts_str else datetime.now(timezone.utc)

    # Parse frictions F1, F2, F3
    frictions: Dict[str, Tuple[float, str]] = {}
    for k in ("F1", "F2", "F3"):
        if k in data_dict and ":" in data_dict[k]:
            price_str, impact = data_dict[k].split(":", 1)
            frictions[k] = (float(price_str), impact)

    # Parse Value Areas VA1..VA5
    value_areas: List[float] = []
    for k in ("VA1", "VA2", "VA3", "VA4", "VA5"):
        if k in data_dict:
            value_areas.append(float(data_dict[k]))

    # Parse Channels CH1..CH4 (e.g. 6997.5-7002.5)
    channels: Dict[str, Tuple[float, float]] = {}
    for k in ("CH1", "CH2", "CH3", "CH4"):
        if k in data_dict and "-" in data_dict[k]:
            lo, hi = data_dict[k].split("-", 1)
            channels[k] = (float(lo), float(hi))

    # Parse Put Nodes XP1..XP8
    put_nodes: List[float] = []
    for i in range(1, 9):
        k = f"XP{i}"
        if k in data_dict:
            put_nodes.append(float(data_dict[k]))

    # Parse Call Nodes XC1..XC8
    call_nodes: List[float] = []
    for i in range(1, 9):
        k = f"XC{i}"
        if k in data_dict:
            call_nodes.append(float(data_dict[k]))

    # Balance Zone BZ (e.g. 7338.75-7366.25)
    balance_zone = None
    if "BZ" in data_dict and "-" in data_dict["BZ"]:
        bz_parts = data_dict["BZ"].split("-")
        if len(bz_parts) == 2:
            balance_zone = (float(bz_parts[0]), float(bz_parts[1]))

    # Volatility zones VZ1U, VZ1D, etc.
    vol_zones: Dict[str, Tuple[float, float]] = {}
    for k in ("VZ1U", "VZ1D", "VZ2U", "VZ2D", "VZ3U", "VZ3D"):
        if k in data_dict and "-" in data_dict[k]:
            vz_parts = data_dict[k].split("-")
            if len(vz_parts) == 2:
                vol_zones[k] = (float(vz_parts[0]), float(vz_parts[1]))

    # Parse Gamma Profile GP (e.g. 6200:-78644683_6300:-121479348_...)
    gamma_profile: List[GammaNode] = []
    gp_str = data_dict.get("GP", "")
    if gp_str:
        for pair in gp_str.split("_"):
            if ":" in pair:
                s_str, g_str = pair.split(":", 1)
                gamma_profile.append(GammaNode(strike=float(s_str), gamma=float(g_str)))

    return GexLevelsV4Snapshot(
        unit=unit,
        version=int(data_dict.get("V", 4)),
        timestamp=ts,
        stamp_ms=int(data_dict.get("STAMP", int(ts.timestamp() * 1000))),
        book=data_dict.get("BOOK", unit),
        snap_hash=data_dict.get("SNAP", ""),
        basis=data_dict.get("BASIS", ""),
        mode=data_dict.get("MODE", ""),
        expiry=data_dict.get("EXP", ""),
        spot=float(data_dict.get("SPOT", 0.0)),
        call_wall=float(data_dict.get("CW", 0.0)),
        put_wall=float(data_dict.get("PW", 0.0)),
        zero_dex=float(data_dict["ZDEX"]) if "ZDEX" in data_dict else None,
        frictions=frictions,
        value_areas=value_areas,
        channels=channels,
        put_nodes=put_nodes,
        call_nodes=call_nodes,
        regime=data_dict.get("REGIME", "neutral"),
        balance_zone=balance_zone,
        expected_move_sigma=float(data_dict["EMS"]) if "EMS" in data_dict else None,
        expected_move_anchor=float(data_dict["EMA"]) if "EMA" in data_dict else None,
        expected_move_pct=float(data_dict["EMP"]) if "EMP" in data_dict else None,
        volatility_zones=vol_zones,
        iv_percentile=float(data_dict["IVP"]) if "IVP" in data_dict else None,
        net_gamma=float(data_dict["NG"]) if "NG" in data_dict else None,
        gamma_profile=gamma_profile,
        raw_payload=line,
    )
