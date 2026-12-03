"""Back-adjusted continuous series for CME equity-index futures (ES, NQ).

ATAS serves the "#ESZ6"-style continuous instrument for higher timeframes,
switching to the next quarterly contract at the first session open after the
roll date (the Thursday eight days before the third-Friday expiration). At
that open the series jumps by the *calendar spread* (the next contract trades
above by the cost of carry) plus whatever the market really did over the
weekend. Expired contracts are not served, so the spread cannot be read from
overlapping prices.

The adjustment therefore removes only the theoretical carry,
``F * (r - q) * days / 365``, and keeps the residual (the genuine market move).
Older segments are shifted additively, so the newest contract keeps its real
prices and matches live data and live levels. With r ~ 4% and dividend yields
of ~1.3% (S&P 500) / ~0.7% (Nasdaq-100) the carry error is a few ES points
(tens of NQ points) per roll; every roll is logged with its observed gap,
the carry removed and the residual, so it can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Sequence
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
QUARTER_MONTHS = (3, 6, 9, 12)
DIVIDEND_YIELD = {"ES": 0.013, "NQ": 0.007}
DEFAULT_RATE = 0.04
# Longest normal break in a futures series (long weekend + holiday). A longer
# gap means the download is incomplete: rolls cannot be located across it.
MAX_GAP = timedelta(days=4)


class IncompleteSeriesError(ValueError):
    """The continuous series has a hole: storing it would corrupt the back-adjustment."""


def find_holes(bars: Sequence[dict[str, Any]], max_gap: timedelta = MAX_GAP) -> list[tuple[datetime, datetime]]:
    ordered = sorted(bar["time"] for bar in bars)
    return [(a, b) for a, b in zip(ordered, ordered[1:]) if b - a > max_gap]


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (4 - first.weekday()) % 7  # Friday == 4
    return first + timedelta(days=offset + 14)


def roll_date(expiration: date) -> date:
    """CME equity-index roll: the Thursday eight days before expiration."""
    return expiration - timedelta(days=8)


def quarterly_expirations(start: date, end: date) -> list[date]:
    out = []
    for year in range(start.year - 1, end.year + 2):
        for month in QUARTER_MONTHS:
            expiry = third_friday(year, month)
            if start - timedelta(days=100) <= expiry <= end + timedelta(days=100):
                out.append(expiry)
    return sorted(out)


def switch_time(roll: date) -> datetime:
    """First Globex open (18:00 New York) strictly after the roll Thursday's session."""
    day = roll + timedelta(days=1)
    while day.weekday() == 5:  # no Saturday session
        day += timedelta(days=1)
    # The Friday 18:00 open does not exist: Globex reopens Sunday 18:00.
    if day.weekday() == 4:
        day += timedelta(days=2)
    return datetime.combine(day, time(18, 0), tzinfo=NEW_YORK).astimezone(timezone.utc)


@dataclass(frozen=True)
class RollRecord:
    expiration_old: date
    switch_at: datetime
    observed_gap: float
    carry: float
    residual: float
    adjustment: float  # added to every bar before the switch (cumulative)


def carry_points(price: float, symbol: str, days: int, rate: float = DEFAULT_RATE) -> float:
    return price * (rate - DIVIDEND_YIELD.get(symbol, 0.01)) * days / 365.0


def _session_opens(bars: Sequence[dict[str, Any]], start: datetime, end: datetime) -> list[int]:
    """Indices of the first bar after a trading break (>= 30 min) within [start, end]."""
    opens = []
    for i in range(1, len(bars)):
        moment = bars[i]["time"]
        if start <= moment <= end and moment - bars[i - 1]["time"] >= timedelta(minutes=30):
            opens.append(i)
    return opens


def _locate_switch(
    bars: Sequence[dict[str, Any]], sunday_switch: datetime, expiry: date, symbol: str, days: int, rate: float
) -> int | None:
    """Bar index where the continuous series changed contract.

    Default: the first session open after the roll date (normally Sunday).
    ATAS sometimes switches one or more sessions later; a later *weekday*
    session open whose gap is at least half the expected carry, in its
    direction, is taken as the real switch (normal weekday reopen gaps are a
    small fraction of the calendar spread).
    """
    default = next((i for i, bar in enumerate(bars) if bar["time"] >= sunday_switch), None)
    if default is None or default == 0:
        return None
    if bars[default]["time"] - sunday_switch > MAX_GAP:
        return None  # no data around the roll (hole): never place a switch months later
    expiry_close = datetime.combine(expiry, time(17, 0), tzinfo=NEW_YORK).astimezone(timezone.utc)
    later = [i for i in _session_opens(bars, sunday_switch + timedelta(hours=1), expiry_close) if i > default]
    carry = carry_points(bars[default - 1]["close"], symbol, days, rate)
    best, best_gap = None, 0.0
    for i in later:
        gap = (bars[i]["open"] - bars[i - 1]["close"]) * (1 if carry >= 0 else -1)
        if gap >= 0.5 * abs(carry) and gap > best_gap:
            best, best_gap = i, gap
    return best if best is not None else default


def back_adjust(
    bars: Sequence[dict[str, Any]], symbol: str, *, rate: float = DEFAULT_RATE
) -> tuple[list[dict[str, Any]], list[RollRecord]]:
    """Additively back-adjust a continuous series at each quarterly switch.

    ``bars`` are dicts with an aware UTC ``time`` and open/high/low/close,
    oldest first. Returns adjusted copies and the roll log.
    """
    if not bars:
        return [], []
    holes = find_holes(bars)
    if holes:
        start, end = holes[0]
        raise IncompleteSeriesError(
            f"{symbol}: serie continua incompleta, hueco de {start:%Y-%m-%d} a {end:%Y-%m-%d} "
            f"({len(holes)} hueco/s): no se guarda para no corromper el ajuste de rolls"
        )
    ordered = sorted(bars, key=lambda bar: bar["time"])
    first_day, last_day = ordered[0]["time"].date(), ordered[-1]["time"].date()
    expiries = quarterly_expirations(first_day, last_day)

    switches: list[tuple[datetime, date, int]] = []
    for old, new in zip(expiries, expiries[1:]):
        moment = switch_time(roll_date(old))
        if ordered[0]["time"] < moment <= ordered[-1]["time"]:
            switches.append((moment, old, (new - old).days))

    records: list[tuple[int, date, datetime, float, float]] = []
    for moment, old, days in switches:
        index = _locate_switch(ordered, moment, old, symbol, days, rate)
        if index is None:
            continue
        previous_close = ordered[index - 1]["close"]
        gap = ordered[index]["open"] - previous_close
        carry = carry_points(previous_close, symbol, days, rate)
        records.append((index, old, ordered[index]["time"], gap, carry))

    # Cumulative adjustment applied from the newest switch backwards.
    adjustment_before = [0.0] * len(ordered)
    cumulative = 0.0
    log: list[RollRecord] = []
    boundaries = sorted(records, key=lambda item: item[0], reverse=True)
    pointer = len(ordered)
    for index, old, moment, gap, carry in boundaries:
        for i in range(index, pointer):
            adjustment_before[i] = cumulative
        cumulative += carry
        pointer = index
        log.append(RollRecord(old, moment, gap, carry, gap - carry, cumulative))
    for i in range(0, pointer):
        adjustment_before[i] = cumulative

    adjusted = []
    for bar, shift in zip(ordered, adjustment_before):
        copy = dict(bar)
        for key in ("open", "high", "low", "close"):
            if copy.get(key) is not None:
                copy[key] = float(copy[key]) + shift
        adjusted.append(copy)
    return adjusted, sorted(log, key=lambda record: record.switch_at)
