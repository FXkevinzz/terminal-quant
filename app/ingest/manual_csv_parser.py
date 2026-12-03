"""
Parser and validator for manual CSV uploads and custom text level formats.
Validates according to strict business rules and returns structured PriceLevel objects.
"""

from datetime import date, datetime, timezone
import io
import re
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from app.briefing.schemas import PriceLevel


VALID_INSTRUMENTS = {"SPX", "NDX", "QQQ", "SPY", "ES", "NQ", "MES", "MNQ", "RUT", "IWM"}
VALID_LEVEL_TYPES = {
    "call_wall",
    "put_wall",
    "call_wall_major",
    "put_wall_major",
    "major_wall",
    "g_flip",
    "zero_dex",
    "max_pain",
    "confluence",
    "confluence_maxima",
    "technical",
    "friction",
    "value_area",
    "manual",
}


class ManualCsvRow(BaseModel):
    instrument: str
    level: float = Field(gt=0)
    type: str
    source: str = "manual"
    timestamp: datetime
    strength: int = Field(ge=1, le=5)
    expiry: Optional[date] = None
    notes: Optional[str] = None

    @field_validator("instrument")
    @classmethod
    def validate_instrument(cls, v: str) -> str:
        clean = v.strip().upper()
        if clean not in VALID_INSTRUMENTS:
            raise ValueError(f"Instrument '{clean}' not in whitelist: {VALID_INSTRUMENTS}")
        return clean

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean not in VALID_LEVEL_TYPES:
            # Map common variations
            mapping = {
                "call wall": "call_wall",
                "put wall": "put_wall",
                "call wall / major wall": "call_wall_major",
                "put wall / soporte crítico": "put_wall_major",
                "soporte técnico": "technical",
                "resistencia técnica": "technical",
            }
            if clean in mapping:
                return mapping[clean]
            raise ValueError(f"Type '{clean}' not in whitelist: {VALID_LEVEL_TYPES}")
        return clean

    @field_validator("timestamp")
    @classmethod
    def validate_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("Timestamp must include explicit timezone offset (e.g. 2026-11-06T06:45:00-05:00)")
        return v

    def to_price_level(self) -> PriceLevel:
        return PriceLevel(
            price=self.level,
            type=self.type,
            source=self.source,
            ts=self.timestamp,
            strength=self.strength,
            expiry=self.expiry.isoformat() if self.expiry else None,
            description=self.notes,
        )


def parse_manual_csv(csv_content: str) -> Tuple[List[PriceLevel], List[str]]:
    """
    Parses CSV content with columns:
    instrument, level, type, source, timestamp, strength, expiry, notes
    Returns validated PriceLevels and any validation error messages.
    """
    levels: List[PriceLevel] = []
    errors: List[str] = []
    seen_keys: Set[Tuple[str, float, str, str]] = set()

    try:
        df = pd.read_csv(io.StringIO(csv_content), skipinitialspace=True)
    except Exception as e:
        return [], [f"CSV parsing error: {e}"]

    required_cols = {"instrument", "level", "type", "timestamp", "strength"}
    missing = required_cols - set(df.columns)
    if missing:
        return [], [f"Missing required columns in CSV: {missing}"]

    for idx, row in df.iterrows():
        try:
            # Parse date fields
            ts_val = pd.to_datetime(row["timestamp"])
            if hasattr(ts_val, "to_pydatetime"):
                ts = ts_val.to_pydatetime()
            else:
                ts = ts_val

            expiry_val = row.get("expiry")
            exp_date = None
            if pd.notna(expiry_val):
                exp_date = pd.to_datetime(expiry_val).date()
                if exp_date < ts.date():
                    errors.append(f"Row {idx+1}: expiry ({exp_date}) cannot be earlier than timestamp ({ts.date()})")
                    continue

            # Duplicate check: instrument + level + type + timestamp
            key = (str(row["instrument"]).upper(), float(row["level"]), str(row["type"]).lower(), ts.isoformat())
            if key in seen_keys:
                errors.append(f"Row {idx+1}: duplicate entry for {key}")
                continue
            seen_keys.add(key)

            parsed_row = ManualCsvRow(
                instrument=str(row["instrument"]),
                level=float(row["level"]),
                type=str(row["type"]),
                source=str(row.get("source", "manual")),
                timestamp=ts,
                strength=int(row["strength"]),
                expiry=exp_date,
                notes=str(row.get("notes", "")) if pd.notna(row.get("notes")) else None,
            )
            levels.append(parsed_row.to_price_level())
        except Exception as ex:
            errors.append(f"Row {idx+1}: {ex}")

    return levels, errors


def parse_confluence_text(text: str, default_instrument: str, ref_timestamp: datetime) -> List[PriceLevel]:
    """
    Parses the user's custom evening text format:
    Example lines:
    26400.00 "Soporte por Confluencia Máxima (5G: DEX/RHO/GEX/VEX/TEX)"
    27050.00 "Call Wall / Major Wall"
    761.00 "Max Pain"
    """
    levels: List[PriceLevel] = []
    line_pattern = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)?)\s*"(.*)"\s*$')

    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        match = line_pattern.match(line)
        if match:
            price = float(match.group(1))
            desc = match.group(2).strip()

            # Infer strength and greeks
            strength = 3
            greeks = []
            g_match = re.search(r"\((\d+)G:\s*([^)]+)\)", desc)
            if g_match:
                n_greeks = int(g_match.group(1))
                greeks_str = g_match.group(2)
                greeks = [g.strip() for g in greeks_str.split("/")]
                # Strength scale: 4G=3, 5G=4, 6G+=5
                strength = min(5, max(2, n_greeks - 2))
            elif "Call Wall" in desc or "Put Wall" in desc or "Major" in desc or "Max Pain" in desc:
                strength = 5

            # Infer level type
            desc_lower = desc.lower()
            if "call wall" in desc_lower:
                l_type = "call_wall"
            elif "put wall" in desc_lower:
                l_type = "put_wall"
            elif "max pain" in desc_lower:
                l_type = "max_pain"
            elif "confluencia" in desc_lower:
                l_type = "confluence"
            elif "soporte" in desc_lower:
                l_type = "technical_support"
            elif "resistencia" in desc_lower:
                l_type = "technical_resistance"
            else:
                l_type = "technical"

            levels.append(
                PriceLevel(
                    price=price,
                    type=l_type,
                    source="manual_confluence",
                    ts=ref_timestamp,
                    strength=strength,
                    description=desc,
                    greeks=greeks if greeks else None,
                )
            )

    return levels


def parse_multi_instrument_confluence_text(
    text: str,
    default_instrument: str = "SPX",
    ref_timestamp: Optional[datetime] = None,
) -> Dict[str, List[PriceLevel]]:
    """
    Parses multi-instrument evening texts where instruments are marked with headers
    like NDX, QQQ, SPX, SPY, ES, NQ, followed by price quotes:
      NDX
      27200.00 "Resistencia por Confluencia (DEX/RHO)"
      27050.00 "Call Wall / Major Wall"
      SPX
      7550.00 "Resistencia por Confluencia (OI/CHARM/VANNA)"
    Returns a dict mapping instrument symbol to List[PriceLevel].
    """
    if ref_timestamp is None:
        ref_timestamp = datetime.now(timezone.utc)

    known_instruments = {"NDX", "QQQ", "SPX", "SPY", "ES", "NQ", "MES", "MNQ", "IWM", "DIA"}
    result: Dict[str, List[PriceLevel]] = {}
    current_inst = default_instrument.upper()
    line_pattern = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)?)\s*"(.*)"\s*$')

    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        upper_token = line.upper()
        if upper_token in known_instruments:
            current_inst = upper_token
            if current_inst not in result:
                result[current_inst] = []
            continue

        match = line_pattern.match(line)
        if match:
            price = float(match.group(1))
            desc = match.group(2).strip()

            strength = 3
            greeks = []
            g_match = re.search(r"\((\d+)G:\s*([^)]+)\)", desc)
            if g_match:
                n_greeks = int(g_match.group(1))
                greeks_str = g_match.group(2)
                greeks = [g.strip() for g in greeks_str.split("/")]
                strength = min(5, max(2, n_greeks - 2))
            elif "Call Wall" in desc or "Put Wall" in desc or "Major" in desc or "Max Pain" in desc:
                strength = 5

            desc_lower = desc.lower()
            if "call wall" in desc_lower:
                l_type = "call_wall"
            elif "put wall" in desc_lower:
                l_type = "put_wall"
            elif "max pain" in desc_lower:
                l_type = "max_pain"
            elif "confluencia" in desc_lower:
                l_type = "confluence"
            elif "soporte" in desc_lower:
                l_type = "technical_support"
            elif "resistencia" in desc_lower:
                l_type = "technical_resistance"
            else:
                l_type = "technical"

            lvl = PriceLevel(
                price=price,
                type=l_type,
                source="manual_confluence",
                ts=ref_timestamp,
                strength=strength,
                description=desc,
                greeks=greeks if greeks else None,
            )

            if current_inst not in result:
                result[current_inst] = []
            result[current_inst].append(lvl)

    return result
