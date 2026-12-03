"""Extract market facts from free-form pre-market notes."""

import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.briefing.schemas import ExpectedMoveRange, PreMarketInstrumentLevels, VixChange
from app.ingest.gex_levels_parser import parse_gex_levels_v4_line


_NUMBER = r"[+-]?(?:\d{1,3}(?:[,.]\d{3})+|\d+)(?:[,.]\d+)?"
_INSTRUMENTS = {"SPX", "NDX", "QQQ", "SPY"}


class TextBriefingExtraction(BaseModel):
    instruments: Dict[str, PreMarketInstrumentLevels]
    yesterday_close: Optional[float] = None
    overnight_high: Optional[float] = None
    overnight_low: Optional[float] = None
    vix_level: Optional[float] = None
    vix_change: Optional[VixChange] = None
    mnq_basis: Optional[float] = None
    expected_move_range: Optional[ExpectedMoveRange] = None
    explicit_master_level: Optional[float] = None
    price_direction: Optional[Literal["rising", "falling"]] = None
    warnings: List[str] = Field(default_factory=list)


def _parse_number(value: str) -> float:
    normalized = value.replace(" ", "")
    if "," in normalized and "." in normalized:
        decimal_separator = "," if normalized.rfind(",") > normalized.rfind(".") else "."
        thousands_separator = "." if decimal_separator == "," else ","
        normalized = normalized.replace(thousands_separator, "").replace(decimal_separator, ".")
    elif "," in normalized or "." in normalized:
        separator = "," if "," in normalized else "."
        left, right = normalized.rsplit(separator, 1)
        if len(right) == 3 and len(left.lstrip("+-")) <= 3:
            normalized = left + right
        else:
            normalized = left + "." + right
    return float(normalized)


def _instrument_for_line(line: str, current: str, default_instrument: str) -> str:
    match = re.match(r"^\s*(SPX|NDX|QQQ|SPY)\b", line, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    heading = re.fullmatch(r"\s*(SPX|NDX|QQQ|SPY)\s*:?\s*", line, re.IGNORECASE)
    if heading:
        return heading.group(1).upper()
    return current or default_instrument


def parse_text_briefing(text: str, default_instrument: str = "SPX") -> TextBriefingExtraction:
    """Parse relevant prices and context without inventing missing values."""
    default_instrument = default_instrument.upper()
    if default_instrument not in _INSTRUMENTS:
        raise ValueError(f"Instrumento no soportado: {default_instrument}")

    instruments: Dict[str, PreMarketInstrumentLevels] = {}
    warnings: List[str] = []
    current_instrument = default_instrument
    yesterday_close = None
    overnight_high = None
    overnight_low = None
    vix_level = None
    vix_change = None
    mnq_basis = None
    expected_move_range = None
    expected_move_high = None
    expected_move_low = None
    explicit_master_level = None
    has_rising_cue = False
    has_falling_cue = False

    def instrument_data(symbol: str) -> PreMarketInstrumentLevels:
        if symbol not in instruments:
            instruments[symbol] = PreMarketInstrumentLevels()
        return instruments[symbol]

    def add_price(target: List[float], value: float) -> None:
        if value not in target:
            target.append(value)

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        current_instrument = _instrument_for_line(line, current_instrument, default_instrument)
        instrument = instrument_data(current_instrument)

        if "|" in line and ("V=" in line or "SPOT=" in line or "PW=" in line or "CW=" in line):
            try:
                snapshot = parse_gex_levels_v4_line(line)
            except (ValueError, KeyError) as exc:
                warnings.append(f"Línea {line_number}: no se pudo interpretar el registro GEX ({exc}).")
            else:
                symbol = snapshot.unit.upper()
                if symbol not in _INSTRUMENTS:
                    warnings.append(f"Línea {line_number}: instrumento GEX no soportado: {symbol}.")
                else:
                    gex_instrument = instrument_data(symbol)
                    if snapshot.spot > 0:
                        gex_instrument.spot = snapshot.spot
                    if snapshot.call_wall > 0:
                        gex_instrument.call_wall = snapshot.call_wall
                        add_price(gex_instrument.resistances, snapshot.call_wall)
                    if snapshot.put_wall > 0:
                        gex_instrument.put_wall = snapshot.put_wall
                        add_price(gex_instrument.supports, snapshot.put_wall)
                    for level in snapshot.to_price_levels():
                        if level.type == "g_flip":
                            continue
                        target = (
                            gex_instrument.resistances
                            if gex_instrument.spot is not None and level.price > gex_instrument.spot
                            else gex_instrument.supports
                        )
                        add_price(target, level.price)
                    gex_instrument.g_flip = snapshot.zero_dex
                    if gex_instrument.g_flip is not None:
                        target = (
                            gex_instrument.resistances
                            if gex_instrument.spot is not None and gex_instrument.g_flip >= gex_instrument.spot
                            else gex_instrument.supports
                        )
                        add_price(target, gex_instrument.g_flip)
                    if snapshot.expected_move_sigma and snapshot.spot:
                        anchor = snapshot.expected_move_anchor or snapshot.spot
                        expected_move_range = ExpectedMoveRange(
                            low=round(anchor - snapshot.expected_move_sigma, 2),
                            high=round(anchor + snapshot.expected_move_sigma, 2),
                        )
                continue

        spot_match = re.search(
            rf"\b(?:SPX|NDX|QQQ|SPY)\b\s*(?:SPOT)?\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if spot_match:
            instrument.spot = _parse_number(spot_match.group(1))
        else:
            spot_match = re.search(rf"\bSPOT\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})", line, re.IGNORECASE)
            if spot_match:
                instrument.spot = _parse_number(spot_match.group(1))

        for label, attr in (
            (r"(?:G[- ]?FLIP|GAMMA\s*FLIP|FLIP|ZDEX)", "g_flip"),
            (r"(?:CALL\s*WALL|CW)", "call_wall"),
            (r"(?:PUT\s*WALL|PW)", "put_wall"),
            (r"(?:MAX\s*PAIN)", "max_pain"),
        ):
            prefix_match = re.search(rf"\b{label}\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})", line, re.IGNORECASE)
            if prefix_match:
                value = _parse_number(prefix_match.group(1))
                setattr(instrument, attr, value)
                if attr == "call_wall":
                    add_price(instrument.resistances, value)
                elif attr == "put_wall":
                    add_price(instrument.supports, value)

            suffix_match = re.search(rf"\$?({_NUMBER})\s*[\"' ]*{label}\b", line, re.IGNORECASE)
            if suffix_match and getattr(instrument, attr) is None:
                value = _parse_number(suffix_match.group(1))
                setattr(instrument, attr, value)
                if attr == "call_wall":
                    add_price(instrument.resistances, value)
                elif attr == "put_wall":
                    add_price(instrument.supports, value)

        for pattern, target in (
            (r"\bR\d?\b\s*[:=~]?\s*\$?(" + _NUMBER + r")", instrument.resistances),
            (r"\bS\d?\b\s*[:=~]?\s*\$?(" + _NUMBER + r")", instrument.supports),
            (r"\b(?:RESISTANCE|RESISTENCIA)\b\s*[:=~]?\s*\$?(" + _NUMBER + r")", instrument.resistances),
            (r"\b(?:SUPPORT|SOPORTE)\b\s*[:=~]?\s*\$?(" + _NUMBER + r")", instrument.supports),
        ):
            for match in re.finditer(pattern, line, re.IGNORECASE):
                add_price(target, _parse_number(match.group(1)))

        close_match = re.search(
            rf"\b(?:YESTERDAY(?:'S)?\s*CLOSE|PREVIOUS\s*CLOSE|CLOSE\s*PREV(?:IO)?|CIERRE\s*(?:DE\s*)?AYER|CIERRE\s*PREVIO)\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if close_match:
            yesterday_close = _parse_number(close_match.group(1))

        for label, target_name in (
            (r"(?:OVERNIGHT\s*(?:HIGH|MAX(?:IMUM)?)|ONH|M[ÁA]XIMO\s*OVERNIGHT)", "high"),
            (r"(?:OVERNIGHT\s*(?:LOW|MIN(?:IMUM)?)|ONL|M[ÍI]NIMO\s*OVERNIGHT)", "low"),
        ):
            match = re.search(rf"\b{label}\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})", line, re.IGNORECASE)
            if match:
                value = _parse_number(match.group(1))
                if target_name == "high":
                    overnight_high = value
                else:
                    overnight_low = value

        overnight_range_match = re.search(
            rf"\b(?:OVERNIGHT\s*RANGE|RANGO\s*OVERNIGHT)\b[^0-9+-]*({_NUMBER})\s*(?:-|–|—|TO|A)\s*({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if overnight_range_match:
            first = _parse_number(overnight_range_match.group(1))
            second = _parse_number(overnight_range_match.group(2))
            overnight_low = min(first, second)
            overnight_high = max(first, second)

        if vix_match := re.search(rf"\bVIX\b\s*(?:LEVEL|NIVEL)?\s*(?:~|≈|:|=)?\s*({_NUMBER})", line, re.IGNORECASE):
            vix_level = _parse_number(vix_match.group(1))
            remainder = line[vix_match.end():]
            changes = list(re.finditer(rf"([+-]\s*{_NUMBER})\s*(%)?", remainder))
            if changes:
                percent_change = next((match for match in changes if match.group(2)), None)
                change_match = percent_change or changes[0]
                vix_change = VixChange(
                    value=_parse_number(change_match.group(1).replace(" ", "")),
                    unit="percent" if change_match.group(2) else "points",
                )
        vix_change_match = re.search(
            rf"\b(?:VIX\s*)?(?:CHANGE|CAMBIO)\b\s*(?:~|≈|:|=)?\s*([+-]?{_NUMBER})\s*(%|PTS?|POINTS?)?",
            line,
            re.IGNORECASE,
        )
        if vix_change_match:
            unit_text = (vix_change_match.group(2) or "").lower()
            vix_change = VixChange(
                value=_parse_number(vix_change_match.group(1)),
                unit="percent" if unit_text == "%" else "points",
            )

        basis_match = re.search(
            rf"\b(?:MNQ\s*(?:BASIS|[-–]\s*NDX)|NQ\s*[-–]\s*NDX\s*(?:BASIS)?)\b\s*(?:~|≈|:|=)?\s*([+-]?{_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if basis_match:
            mnq_basis = _parse_number(basis_match.group(1))

        range_match = re.search(
            rf"\b(?:EXPECTED\s*MOVE(?:\s*RANGE)?|RANGO\s*(?:ESPERADO|IMPL[ÍI]CITO))\b[^0-9+-]*({_NUMBER})\s*(?:-|–|—|TO|A)\s*({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if range_match:
            first = _parse_number(range_match.group(1))
            second = _parse_number(range_match.group(2))
            if first != second:
                expected_move_range = ExpectedMoveRange(low=min(first, second), high=max(first, second))
            else:
                warnings.append(f"Línea {line_number}: el rango esperado debe tener dos valores distintos.")
        expected_high_match = re.search(
            rf"\b(?:EXPECTED\s*MOVE\s*(?:HIGH|HI)|EMH|MOVIMIENTO\s*ESPERADO\s*(?:ALTO|M[ÁA]XIMO))\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        expected_low_match = re.search(
            rf"\b(?:EXPECTED\s*MOVE\s*(?:LOW|LO)|EML|MOVIMIENTO\s*ESPERADO\s*(?:LOW|BAJO|M[ÍI]NIMO))\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if expected_high_match:
            expected_move_high = _parse_number(expected_high_match.group(1))
        if expected_low_match:
            expected_move_low = _parse_number(expected_low_match.group(1))

        master_match = re.search(
            rf"\b(?:NIVEL\s*(?:MAESTRO|CLAVE)|MASTER\s*LEVEL|KEY\s*LEVEL)\b\s*(?:~|≈|:|=)?\s*\$?({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if master_match is None:
            master_match = re.search(
                rf"\$?({_NUMBER})\s*[\"' ]*(?:NIVEL\s*(?:MAESTRO|CLAVE)|MASTER\s*LEVEL|KEY\s*LEVEL)\b",
                line,
                re.IGNORECASE,
            )
        if master_match:
            number_group = 1 if master_match.lastindex == 1 else 2
            explicit_master_level = _parse_number(master_match.group(number_group))

        lowered = line.lower()
        has_falling_cue |= bool(re.search(r"\b(cayendo|cay[oó]|bajando|cae|falling|dropping|downtrend)\b", lowered))
        has_rising_cue |= bool(re.search(r"\b(subiendo|sube|repuntando|recuperando|rising|climbing|uptrend)\b", lowered))

        suffix_level = re.search(
            rf"^\s*\$?({_NUMBER})\s+[\"']?(.*)$",
            line,
            re.IGNORECASE,
        )
        if suffix_level:
            value = _parse_number(suffix_level.group(1))
            description = suffix_level.group(2).lower()
            if re.search(r"\b(call\s*wall|resistencia|resistance)\b", description):
                add_price(instrument.resistances, value)
                if "call wall" in description:
                    instrument.call_wall = instrument.call_wall or value
            elif re.search(r"\b(put\s*wall|soporte|support)\b", description):
                add_price(instrument.supports, value)
                if "put wall" in description:
                    instrument.put_wall = instrument.put_wall or value
            elif "max pain" in description:
                instrument.max_pain = instrument.max_pain or value

    for symbol, instrument in instruments.items():
        if instrument.spot is None:
            continue
        if instrument.call_wall is None:
            above_spot = [price for price in instrument.resistances if price > instrument.spot]
            if above_spot:
                instrument.call_wall = min(above_spot)
        if instrument.put_wall is None:
            below_spot = [price for price in instrument.supports if price < instrument.spot]
            if below_spot:
                instrument.put_wall = max(below_spot)
        instrument.resistances.sort()
        instrument.supports.sort(reverse=True)

    if has_rising_cue and has_falling_cue:
        warnings.append("El texto contiene indicios de dirección alcista y bajista; no se asumió una dirección explícita.")
    direction: Optional[Literal["rising", "falling"]]
    if has_rising_cue == has_falling_cue:
        direction = None
    else:
        direction = "rising" if has_rising_cue else "falling"

    if overnight_high is not None and overnight_low is not None and overnight_low >= overnight_high:
        warnings.append("El mínimo overnight no está por debajo del máximo overnight; se descartó ese rango.")
        overnight_high = None
        overnight_low = None
    if expected_move_high is not None and expected_move_low is not None:
        if expected_move_high == expected_move_low:
            warnings.append("El rango esperado debe tener dos valores distintos; se descartó.")
        else:
            expected_move_range = ExpectedMoveRange(
                low=min(expected_move_low, expected_move_high),
                high=max(expected_move_low, expected_move_high),
            )

    return TextBriefingExtraction(
        instruments=instruments,
        yesterday_close=yesterday_close,
        overnight_high=overnight_high,
        overnight_low=overnight_low,
        vix_level=vix_level,
        vix_change=vix_change,
        mnq_basis=mnq_basis,
        expected_move_range=expected_move_range,
        explicit_master_level=explicit_master_level,
        price_direction=direction,
        warnings=warnings,
    )
