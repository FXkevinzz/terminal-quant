"""Dealer exposure (GEX/DEX/VEX/CEX) from a futures-option chain.

Inputs are the strikes an ATAS Options Board shows (open interest, prices
and, when ATAS provides them, implied volatility and greeks). When ATAS
withholds IV/greeks, IV is solved from the option price with Black-76 (the
standard model for options on futures) and greeks follow from it.

Sign convention (the usual "naive" dealer positioning used by GEX vendors):
customers sell calls (overwriting) and buy puts (protection), so dealers are
long calls (+1) and short puts (-1). The same dealer position multiplies every
greek, so GEX, DEX, VEX and CEX are mutually consistent. Totals are therefore
*estimates of dealer hedging pressure*, not observed positions; the
interpretation is:

* GEX > 0 above the flip: dealers buy dips and sell rips (mean reversion).
* GEX < 0 below the flip: dealers hedge with the move (momentum, larger range).

Units (per option contract with ``multiplier`` dollars per point):

* GEX: dollars of underlying dealers trade for a 1% move of the future.
* DEX: dollar delta notional.
* VEX: dollar delta change for +1 volatility point.
* CEX: dollar delta change per calendar day (charm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import brentq

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class _Normal:
    """Scalar standard normal via math.erf: ~50x faster than scipy.stats per call."""

    @staticmethod
    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / _SQRT2))

    @staticmethod
    def pdf(x: float) -> float:
        return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


norm = _Normal()

NEW_YORK = ZoneInfo("America/New_York")
ES_OPTION_MULTIPLIER = 50.0
DEFAULT_RATE = 0.04
MIN_T_YEARS = 1.0 / (365.0 * 24.0)  # one hour: keeps 0DTE math finite
MAX_IV = 3.0
MIN_IV = 0.01
YEAR_DAYS = 365.0


# --------------------------------------------------------------------------
# Black-76
# --------------------------------------------------------------------------

def _d1_d2(forward: float, strike: float, t: float, sigma: float) -> tuple[float, float]:
    sqrt_t = math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * t) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t


def black76_price(
    forward: float, strike: float, t: float, sigma: float, is_call: bool, rate: float = DEFAULT_RATE
) -> float:
    discount = math.exp(-rate * t)
    d1, d2 = _d1_d2(forward, strike, t, sigma)
    if is_call:
        return discount * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return discount * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def implied_volatility(
    price: float, forward: float, strike: float, t: float, is_call: bool, rate: float = DEFAULT_RATE
) -> Optional[float]:
    """Black-76 implied volatility, or None when the price is not invertible."""
    if price is None or price <= 0 or forward <= 0 or strike <= 0 or t <= 0:
        return None
    discount = math.exp(-rate * t)
    intrinsic = discount * max(forward - strike, 0.0) if is_call else discount * max(strike - forward, 0.0)
    upper_bound = discount * (forward if is_call else strike)
    if price <= intrinsic + 1e-9 or price >= upper_bound:
        return None

    def objective(sigma: float) -> float:
        return black76_price(forward, strike, t, sigma, is_call, rate) - price

    try:
        low, high = objective(MIN_IV), objective(MAX_IV)
        if low * high > 0:
            return None
        return float(brentq(objective, MIN_IV, MAX_IV, xtol=1e-7, maxiter=200))
    except (ValueError, RuntimeError):
        return None


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vanna: float  # d(delta)/d(sigma), per 1.00 of volatility
    charm: float  # d(delta)/d(time passing), per year


def black76_greeks(
    forward: float, strike: float, t: float, sigma: float, is_call: bool, rate: float = DEFAULT_RATE
) -> Greeks:
    discount = math.exp(-rate * t)
    sqrt_t = math.sqrt(t)
    d1, d2 = _d1_d2(forward, strike, t, sigma)
    pdf = norm.pdf(d1)
    delta = discount * (norm.cdf(d1) if is_call else norm.cdf(d1) - 1.0)
    gamma = discount * pdf / (forward * sigma * sqrt_t)
    vanna = -discount * pdf * d2 / sigma
    # d(d1)/dT, then delta(T) derivative; charm is minus it (time passing).
    dd1_dt = -math.log(forward / strike) / (2 * sigma * t * sqrt_t) + sigma / (4 * sqrt_t)
    ddelta_dt = -rate * delta + discount * pdf * dd1_dt
    return Greeks(delta=delta, gamma=gamma, vanna=vanna, charm=-ddelta_dt)


# --------------------------------------------------------------------------
# Chain model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OptionQuote:
    expiration: datetime
    strike: float
    is_call: bool
    open_interest: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    last: Optional[float] = None
    volume: Optional[float] = None
    iv: Optional[float] = None  # decimal (0.18), when the source provides it
    series: str = ""

    def reference_price(self) -> tuple[Optional[float], str]:
        """Mid when the market is two-sided, else last trade."""
        if self.bid is not None and self.ask is not None and 0 < self.bid <= self.ask:
            return (self.bid + self.ask) / 2, "mid"
        if self.last is not None and self.last > 0:
            return self.last, "last"
        return None, "none"


def expiration_datetime(expiration: str, settle: time = time(16, 0)) -> datetime:
    """CME equity options: PM settlement at 16:00 New York (weeklies, EOM)."""
    day = datetime.fromisoformat(expiration[:10]).date()
    return datetime.combine(day, settle, tzinfo=NEW_YORK)


def years_to_expiry(expiration: datetime, now: datetime) -> float:
    seconds = (expiration - now).total_seconds()
    return max(seconds / (YEAR_DAYS * 24 * 3600), 0.0)


@dataclass
class StrikeExposure:
    strike: float
    call_oi: float = 0.0
    put_oi: float = 0.0
    call_gex: float = 0.0
    put_gex: float = 0.0
    dex: float = 0.0
    vex: float = 0.0
    cex: float = 0.0

    @property
    def net_gex(self) -> float:
        return self.call_gex + self.put_gex


@dataclass
class ExpiryExposure:
    """Dealer gamma carried by one expiration (0DTE gamma dominates intraday)."""

    expiration: str
    days: float
    options: int
    gex: float
    share: float  # share of the chain's absolute gamma
    gamma_flip: Optional[float]


@dataclass
class GexNode:
    """A strike with large net dealer gamma.

    Positive nodes are where dealer hedging dampens moves (price tends to
    stall or pin); negative nodes are where hedging adds to the move.
    """

    strike: float
    net_gex: float
    distance: float  # strike - forward, points
    distance_em: Optional[float]  # in session expected-move units
    kind: str  # "freno" (positive gamma) | "acelerador" (negative gamma)


@dataclass
class ExposureProfile:
    forward: float
    as_of: datetime
    strikes: list[StrikeExposure]
    total_gex: float
    total_dex: float
    total_vex: float
    total_cex: float
    gamma_flip: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    call_wall_oi: Optional[float]
    put_wall_oi: Optional[float]
    max_pain: Optional[float]
    atm_iv: Optional[float]
    expected_move_1sd: Optional[float]
    expected_move_horizon_days: Optional[float]
    regime: str
    options_used: int
    options_skipped: int
    iv_sources: dict[str, int] = field(default_factory=dict)
    expirations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # v2 analytics
    gamma_curve: list[dict[str, float]] = field(default_factory=list)
    flip_zone: Optional[tuple[float, float]] = None
    flip_scenarios: dict[str, Optional[float]] = field(default_factory=dict)
    regime_confidence: str = "unknown"  # robust | ambiguous | unknown
    gamma_flip_at_close: Optional[float] = None
    session_close: Optional[datetime] = None
    expected_move_session: Optional[float] = None
    by_expiry: list[ExpiryExposure] = field(default_factory=list)
    nodes: list[GexNode] = field(default_factory=list)


@dataclass(frozen=True)
class _PricedOption:
    quote: OptionQuote
    t: float
    sigma: float


def _price_options(
    quotes: Iterable[OptionQuote], forward: float, now: datetime, rate: float
) -> tuple[list[_PricedOption], dict[str, int], int]:
    priced: list[_PricedOption] = []
    sources = {"atas": 0, "solved_mid": 0, "solved_last": 0}
    skipped = 0
    for quote in quotes:
        if quote.open_interest <= 0:
            continue
        t = max(years_to_expiry(quote.expiration, now), 0.0)
        if t <= 0:
            skipped += 1
            continue
        t = max(t, MIN_T_YEARS)
        sigma = quote.iv if quote.iv and MIN_IV <= quote.iv <= MAX_IV else None
        if sigma is not None:
            sources["atas"] += 1
        else:
            price, kind = quote.reference_price()
            sigma = (
                implied_volatility(price, forward, quote.strike, t, quote.is_call, rate)
                if price is not None
                else None
            )
            if sigma is None:
                skipped += 1
                continue
            sources["solved_mid" if kind == "mid" else "solved_last"] += 1
        priced.append(_PricedOption(quote=quote, t=t, sigma=sigma))
    return priced, sources, skipped


def _total_gex_curve(
    priced: Sequence[_PricedOption], spots: np.ndarray, multiplier: float, rate: float
) -> np.ndarray:
    """Total dealer GEX at every hypothetical spot, vectorized over options x spots."""
    strikes = np.array([option.quote.strike for option in priced])[:, None]
    t = np.array([option.t for option in priced])[:, None]
    sigma = np.array([option.sigma for option in priced])[:, None]
    weight = np.array(
        [(1.0 if option.quote.is_call else -1.0) * option.quote.open_interest for option in priced]
    )[:, None]
    spot = spots[None, :]
    sqrt_t = np.sqrt(t)
    d1 = (np.log(spot / strikes) + 0.5 * sigma**2 * t) / (sigma * sqrt_t)
    gamma = np.exp(-rate * t) * _INV_SQRT_2PI * np.exp(-0.5 * d1**2) / (spot * sigma * sqrt_t)
    return (weight * gamma).sum(axis=0) * multiplier * spots**2 * 0.01


def find_gamma_flip(
    priced: Sequence[_PricedOption],
    forward: float,
    multiplier: float,
    rate: float,
    span: float = 0.06,
    steps: int = 120,
) -> Optional[float]:
    """Spot level where total dealer GEX changes sign, nearest to the forward."""
    if not priced:
        return None
    grid_array = forward * (1 - span + 2 * span * np.arange(steps + 1) / steps)
    values = [float(value) for value in _total_gex_curve(priced, grid_array, multiplier, rate)]
    grid = [float(spot) for spot in grid_array]
    crossings = []
    for (s0, v0), (s1, v1) in zip(zip(grid, values), zip(grid[1:], values[1:])):
        if v0 == 0:
            crossings.append(s0)
        elif v0 * v1 < 0:
            crossings.append(s0 + (s1 - s0) * (-v0) / (v1 - v0))
    if not crossings:
        return None
    return min(crossings, key=lambda level: abs(level - forward))


def gamma_curve(
    priced: Sequence[_PricedOption],
    forward: float,
    multiplier: float,
    rate: float,
    span: float = 0.04,
    steps: int = 80,
) -> list[dict[str, float]]:
    """Total dealer GEX if the future were at each spot (sticky-strike IV)."""
    if not priced:
        return []
    spots = forward * (1 - span + 2 * span * np.arange(steps + 1) / steps)
    values = _total_gex_curve(priced, spots, multiplier, rate)
    return [{"spot": float(spot), "gex": float(value)} for spot, value in zip(spots, values)]


def next_session_close(now: datetime, settle: time = time(16, 0)) -> datetime:
    """Next 16:00 New York cash close on a weekday (holidays not modelled)."""
    local = now.astimezone(NEW_YORK)
    close = datetime.combine(local.date(), settle, tzinfo=NEW_YORK)
    if local >= close:
        close += timedelta(days=1)
    while close.weekday() >= 5:
        close += timedelta(days=1)
    return close


def _age(priced: Sequence[_PricedOption], years: float) -> list[_PricedOption]:
    """The chain ``years`` later: expired options drop out, the rest decay."""
    return [
        _PricedOption(option.quote, max(option.t - years, MIN_T_YEARS), option.sigma)
        for option in priced
        if option.t - years > 1e-9
    ]


def _scale_vol(priced: Sequence[_PricedOption], factor: float) -> list[_PricedOption]:
    return [_PricedOption(option.quote, option.t, option.sigma * factor) for option in priced]


def flip_scenarios(
    priced: Sequence[_PricedOption], forward: float, multiplier: float, rate: float
) -> dict[str, Optional[float]]:
    """Gamma flip under perturbations of the inputs we are least sure about.

    The flip is a model output, not an observed level: it moves with the IV
    surface and with which expirations carry the gamma. A flip that jumps
    around across these scenarios should be read as a zone, not a line.
    """
    if not priced:
        return {}
    nearest_t = min(option.t for option in priced)
    without_front = [option for option in priced if option.t - nearest_t > 1e-9]
    scenarios = {
        "base": list(priced),
        "iv_-20%": _scale_vol(priced, 0.8),
        "iv_+20%": _scale_vol(priced, 1.2),
        "sin_vencimiento_cercano": without_front,
    }
    # A scenario with no options left (single expiry) says nothing: drop it.
    return {
        name: find_gamma_flip(options, forward, multiplier, rate)
        for name, options in scenarios.items()
        if options
    }


def regime_confidence(forward: float, scenarios: dict[str, Optional[float]], total_gex: float) -> str:
    """robust: every scenario agrees on the side of the flip the price is on."""
    if not scenarios:
        return "unknown"
    sides = set()
    for flip in scenarios.values():
        if flip is None:
            sides.add("none")
        else:
            sides.add("above" if forward >= flip else "below")
    if sides == {"none"}:
        return "robust" if total_gex != 0 else "unknown"
    return "robust" if len(sides) == 1 else "ambiguous"


def _by_expiry(
    priced: Sequence[_PricedOption], forward: float, multiplier: float, rate: float
) -> list[ExpiryExposure]:
    groups: dict[str, list[_PricedOption]] = {}
    for option in priced:
        groups.setdefault(option.quote.expiration.date().isoformat(), []).append(option)
    totals = {
        key: float(_total_gex_curve(options, np.array([forward]), multiplier, rate)[0])
        for key, options in groups.items()
    }
    absolute = sum(abs(value) for value in totals.values()) or 1.0
    return [
        ExpiryExposure(
            expiration=key,
            days=min(option.t for option in groups[key]) * YEAR_DAYS,
            options=len(groups[key]),
            gex=totals[key],
            share=abs(totals[key]) / absolute,
            gamma_flip=find_gamma_flip(groups[key], forward, multiplier, rate),
        )
        for key in sorted(groups)
    ]


def gex_nodes(
    strikes: Sequence[StrikeExposure], forward: float, em: Optional[float], per_side: int = 4
) -> list[GexNode]:
    """Largest positive and negative net-GEX strikes, nearest first."""
    positive = sorted((row for row in strikes if row.net_gex > 0), key=lambda r: -r.net_gex)[:per_side]
    negative = sorted((row for row in strikes if row.net_gex < 0), key=lambda r: r.net_gex)[:per_side]
    nodes = [
        GexNode(
            strike=row.strike,
            net_gex=row.net_gex,
            distance=row.strike - forward,
            distance_em=(row.strike - forward) / em if em else None,
            kind="freno" if row.net_gex > 0 else "acelerador",
        )
        for row in positive + negative
    ]
    return sorted(nodes, key=lambda node: abs(node.distance))


def max_pain(quotes: Sequence[OptionQuote]) -> Optional[float]:
    """Settlement price that minimizes the intrinsic value paid to holders."""
    strikes = sorted({quote.strike for quote in quotes if quote.open_interest > 0})
    if not strikes:
        return None

    def payout(settle: float) -> float:
        return sum(
            quote.open_interest
            * (max(settle - quote.strike, 0.0) if quote.is_call else max(quote.strike - settle, 0.0))
            for quote in quotes
        )

    return min(strikes, key=payout)


def build_exposure_profile(
    quotes: Sequence[OptionQuote],
    forward: float,
    *,
    now: Optional[datetime] = None,
    multiplier: float = ES_OPTION_MULTIPLIER,
    rate: float = DEFAULT_RATE,
) -> ExposureProfile:
    if forward is None or forward <= 0:
        raise ValueError("A positive underlying price is required.")
    now = now or datetime.now(timezone.utc)
    priced, sources, skipped = _price_options(quotes, forward, now, rate)

    by_strike: dict[float, StrikeExposure] = {}
    for quote in quotes:
        row = by_strike.setdefault(quote.strike, StrikeExposure(strike=quote.strike))
        if quote.is_call:
            row.call_oi += quote.open_interest
        else:
            row.put_oi += quote.open_interest

    for option in priced:
        quote = option.quote
        greeks = black76_greeks(forward, quote.strike, option.t, option.sigma, quote.is_call, rate)
        dealer = 1.0 if quote.is_call else -1.0  # long calls, short puts
        size = dealer * quote.open_interest * multiplier
        row = by_strike[quote.strike]
        gex = greeks.gamma * size * forward * forward * 0.01
        if quote.is_call:
            row.call_gex += gex
        else:
            row.put_gex += gex
        row.dex += greeks.delta * size * forward
        row.vex += greeks.vanna * size * forward * 0.01
        row.cex += greeks.charm * size * forward / YEAR_DAYS

    strikes = sorted(by_strike.values(), key=lambda row: row.strike)
    total_gex = sum(row.net_gex for row in strikes)
    call_wall = max((row for row in strikes if row.call_gex > 0), key=lambda r: r.call_gex, default=None)
    put_wall = min((row for row in strikes if row.put_gex < 0), key=lambda r: r.put_gex, default=None)
    call_wall_oi = max((row for row in strikes if row.call_oi > 0), key=lambda r: r.call_oi, default=None)
    put_wall_oi = max((row for row in strikes if row.put_oi > 0), key=lambda r: r.put_oi, default=None)
    flip = find_gamma_flip(priced, forward, multiplier, rate)

    # ATM IV and 1-sigma expected move to the nearest expiration.
    atm_iv = expected_move = horizon_days = None
    if priced:
        nearest_t = min(option.t for option in priced)
        nearest = [option for option in priced if abs(option.t - nearest_t) < 1e-9]
        atm = sorted(nearest, key=lambda option: abs(option.quote.strike - forward))[:2]
        atm_iv = sum(option.sigma for option in atm) / len(atm)
        expected_move = forward * atm_iv * math.sqrt(nearest_t)
        horizon_days = nearest_t * YEAR_DAYS

    warnings: list[str] = []
    if not priced:
        warnings.append("Ninguna opción con precio u OI utilizable: no se puede calcular la exposición.")
    elif sources["solved_last"] > sources["atas"] + sources["solved_mid"]:
        warnings.append(
            "La mayoría de las IV salen del último precio negociado (sin bid/ask): "
            "con mercado cerrado o strikes ilíquidos pueden estar desfasadas."
        )

    if flip is None:
        regime = "positive" if total_gex > 0 else "negative" if total_gex < 0 else "neutral"
    else:
        regime = "positive" if forward >= flip else "negative"

    # v2: robustness of the flip, decay to the close, expiries, nodes.
    scenarios = flip_scenarios(priced, forward, multiplier, rate)
    flips = [value for value in scenarios.values() if value is not None]
    zone = (min(flips), max(flips)) if flips else None
    confidence = regime_confidence(forward, scenarios, total_gex)
    close = next_session_close(now)
    to_close = years_to_expiry(close, now)
    session_em = forward * atm_iv * math.sqrt(to_close) if atm_iv and to_close > 0 else None
    aged = _age(priced, to_close)
    flip_close = find_gamma_flip(aged, forward, multiplier, rate) if aged else None
    if confidence == "ambiguous":
        warnings.append(
            "Régimen gamma ambiguo: según la IV o el vencimiento cercano el precio queda a "
            "uno u otro lado del flip. Trata el flip como zona, no como línea."
        )

    return ExposureProfile(
        forward=forward,
        as_of=now,
        strikes=strikes,
        total_gex=total_gex,
        total_dex=sum(row.dex for row in strikes),
        total_vex=sum(row.vex for row in strikes),
        total_cex=sum(row.cex for row in strikes),
        gamma_flip=flip,
        call_wall=call_wall.strike if call_wall else None,
        put_wall=put_wall.strike if put_wall else None,
        call_wall_oi=call_wall_oi.strike if call_wall_oi else None,
        put_wall_oi=put_wall_oi.strike if put_wall_oi else None,
        max_pain=max_pain(quotes),
        atm_iv=atm_iv,
        expected_move_1sd=expected_move,
        expected_move_horizon_days=horizon_days,
        regime=regime,
        options_used=len(priced),
        options_skipped=skipped,
        iv_sources=sources,
        expirations=sorted({quote.expiration.date().isoformat() for quote in quotes}),
        warnings=warnings,
        gamma_curve=gamma_curve(priced, forward, multiplier, rate),
        flip_zone=zone,
        flip_scenarios=scenarios,
        regime_confidence=confidence,
        gamma_flip_at_close=flip_close,
        session_close=close,
        expected_move_session=session_em,
        by_expiry=_by_expiry(priced, forward, multiplier, rate),
        nodes=gex_nodes(strikes, forward, session_em or expected_move),
    )
