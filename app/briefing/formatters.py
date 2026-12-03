"""
Spanish number and currency formatters for briefing templates.
Rules:
- Dot (.) for thousands separator.
- Comma (,) for decimal separator.
- Examples: 7366.0 -> "7.366", 657.6 -> "657,6", -4.4 -> "-4,4%", +30 pb.
"""

from typing import Optional, Union


def format_es_number(value: Optional[Union[float, int]], decimal_places: Optional[int] = None) -> str:
    """
    Formats a numeric value using Spanish notation (dot for thousands, comma for decimals).
    If decimal_places is None, integer values have no decimals, while floats keep their meaningful decimals (up to 2).
    """
    if value is None:
        return "—"

    if isinstance(value, int) or (isinstance(value, float) and value.is_integer() and decimal_places is None):
        int_val = int(value)
        # Format with dot for thousands
        formatted = f"{int_val:,}".replace(",", ".")
        return formatted

    if decimal_places is not None:
        formatted = f"{value:,.{decimal_places}f}"
    else:
        # Default float: up to 2 decimal places, trimming trailing zeros
        formatted = f"{value:,.2f}"

    # Swap comma and dot: standard Python is comma for thousands, dot for decimals
    # Temporary placeholder
    formatted = formatted.replace(",", "X").replace(".", ",").replace("X", ".")
    if decimal_places is None and formatted.endswith(",00"):
        formatted = formatted[:-3]
    return formatted


def format_pct(value: Optional[float], sign: bool = True, decimal_places: int = 1) -> str:
    """
    Formats percentage: e.g. -4.4 -> "-4,4%", +70.0 -> "+70,0%"
    """
    if value is None:
        return "—"
    sign_str = "+" if sign and value > 0 else ""
    val_str = format_es_number(value, decimal_places=decimal_places)
    if val_str.endswith(",0"):
        val_str = val_str[:-2]
    return f"{sign_str}{val_str}%"


def format_pb(value: Optional[float]) -> str:
    """
    Formats basis points: e.g. 30 -> "+30 pb"
    """
    if value is None:
        return "—"
    sign_str = "+" if value > 0 else ""
    return f"{sign_str}{int(value)} pb"
