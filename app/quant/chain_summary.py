"""Options-chain tab computed from the real ATAS (Rithmic/CME) chain.

Replaces the former "calibrated" Yahoo/CME snapshots, which were fixed
numbers copied from screenshots of 2026-11-09/11 (spot 7,592.40, GEX
+3,002 M, zero gamma 7,581, hand-written OI by strike) and were shown as if
they were live. Everything here comes from the option quotes of the ES or NQ
Options Board in ATAS, priced with Black-76:

* "día" = the nearest expiration still trading, "total" = every expiration
  on the board (the board shows the series the trader selected);
* GEX in $M for a 1 % move with the dealer convention of ``options_exposure``;
* walls by gamma and by open interest, max pain, zero gamma (flip) per set;
* ATM IV, straddle, 1-sigma move to the front expiration, put/call ratios,
  25-delta skew and the IV term structure by expiration.

The OI report (former "CME ES") is the same CME open interest as read from
ATAS, with SPX/SPY equivalents through the theoretical carry basis
(F - S = F * (r - q) * days / 365), labelled as such.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

import numpy as np

from app.ingest.cme_client import CmeEsReport, CmeExpirationOiSummary, CmeStrikeOiNode
from app.ingest.continuous_futures import DEFAULT_RATE, DIVIDEND_YIELD
from app.ingest.yahoo_options import OptionsChainSummary, StrikeGexNode
from app.quant.options_exposure import (
    YEAR_DAYS,
    OptionQuote,
    _price_options,
    _PricedOption,
    _total_gex_curve,
    black76_greeks,
    black76_price,
    find_gamma_flip,
    max_pain,
)

MULTIPLIER = {"ES": 50.0, "NQ": 20.0}
CASH_INDEX = {"ES": ("SPX", "SPY", 10.0), "NQ": ("NDX", "QQQ", 41.0)}  # ETF ratio is approximate for QQQ
MONTH_CODES = "FGHJKMNQUVXZ"
MONTH_NAMES = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


@dataclass
class ChainSnapshot:
    symbol: str
    forward: float
    now: datetime
    quotes: list[OptionQuote]
    contract: Optional[str] = None  # e.g. ESZ6
    previous_close: Optional[float] = None


def _gex_millions(priced: Sequence[_PricedOption], forward: float, multiplier: float) -> float:
    if not priced:
        return 0.0
    return float(_total_gex_curve(priced, np.array([forward]), multiplier, DEFAULT_RATE)[0]) / 1e6


def _strike_rows(priced: Sequence[_PricedOption], forward: float, multiplier: float) -> dict[float, dict]:
    rows: dict[float, dict] = {}
    for option in priced:
        q = option.quote
        g = black76_greeks(forward, q.strike, option.t, option.sigma, q.is_call, DEFAULT_RATE)
        gex = (1 if q.is_call else -1) * g.gamma * q.open_interest * multiplier * forward * forward * 0.01 / 1e6
        row = rows.setdefault(q.strike, {"call_gex": 0.0, "put_gex": 0.0, "call_oi": 0, "put_oi": 0,
                                         "call_vol": 0, "put_vol": 0})
        side = "call" if q.is_call else "put"
        row[f"{side}_gex"] += gex
        row[f"{side}_oi"] += int(q.open_interest)
        row[f"{side}_vol"] += int(q.volume or 0)
    return rows


def _walls(rows: dict[float, dict], quotes: Sequence[OptionQuote]) -> tuple[dict, dict]:
    if not rows:
        empty = {"call_wall": None, "put_wall": None, "major_wall": None, "max_pain": None}
        return empty, {"call_wall": None, "put_wall": None}
    by_gamma = {
        "call_wall": max(rows, key=lambda k: rows[k]["call_gex"]),
        "put_wall": min(rows, key=lambda k: rows[k]["put_gex"]),
        "major_wall": max(rows, key=lambda k: abs(rows[k]["call_gex"] + rows[k]["put_gex"])),
        "max_pain": max_pain(list(quotes)),
    }
    by_oi = {
        "call_wall": max(rows, key=lambda k: rows[k]["call_oi"]),
        "put_wall": max(rows, key=lambda k: rows[k]["put_oi"]),
    }
    return by_gamma, by_oi


def _iv_at_delta(options: Sequence[_PricedOption], forward: float, target: float) -> Optional[float]:
    """IV of the option whose Black-76 delta is closest to ``target`` (0.25 calls, -0.25 puts)."""
    best, best_gap = None, 1.0
    for option in options:
        q = option.quote
        delta = black76_greeks(forward, q.strike, option.t, option.sigma, q.is_call, DEFAULT_RATE).delta
        if (q.is_call and target > 0) or (not q.is_call and target < 0):
            gap = abs(delta - target)
            if gap < best_gap:
                best, best_gap = option.sigma, gap
    return best if best_gap <= 0.1 else None


def _atm(options: Sequence[_PricedOption], forward: float) -> Optional[float]:
    near = sorted(options, key=lambda option: abs(option.quote.strike - forward))[:2]
    return sum(option.sigma for option in near) / len(near) if near else None


def contract_month(contract: Optional[str]) -> str:
    if contract and len(contract) >= 4 and contract[-2] in MONTH_CODES:
        return f"{MONTH_NAMES[MONTH_CODES.index(contract[-2])]} 2{contract[-1]}"
    return contract or "—"


def carry_basis(forward: float, symbol: str, days: float) -> float:
    """Theoretical future - cash basis in points (no live cash index here)."""
    return forward * (DEFAULT_RATE - DIVIDEND_YIELD.get(symbol, 0.0)) * max(days, 0.0) / 365.0


def build_chain_summary(snap: ChainSnapshot) -> OptionsChainSummary:
    multiplier = MULTIPLIER.get(snap.symbol, 50.0)
    priced, _, _ = _price_options(snap.quotes, snap.forward, snap.now, DEFAULT_RATE)
    if not priced:
        raise ValueError("La cadena no tiene opciones con precio y open interest utilizables.")
    by_expiry: dict[str, list[_PricedOption]] = {}
    for option in priced:
        by_expiry.setdefault(option.quote.expiration.date().isoformat(), []).append(option)
    expiries = sorted(by_expiry)
    front = by_expiry[expiries[0]]
    front_quotes = [o.quote for o in front]
    all_quotes = [o.quote for o in priced]
    front_rows = _strike_rows(front, snap.forward, multiplier)
    total_rows = _strike_rows(priced, snap.forward, multiplier)
    walls_day, oi_day = _walls(front_rows, front_quotes)
    walls_total, oi_total = _walls(total_rows, all_quotes)

    t_front = min(o.t for o in front)
    atm_iv = _atm(front, snap.forward) or 0.0
    atm_strike = min({o.quote.strike for o in front}, key=lambda k: abs(k - snap.forward))
    straddle = sum(
        black76_price(snap.forward, atm_strike, o.t, o.sigma, o.quote.is_call, DEFAULT_RATE)
        for o in front if o.quote.strike == atm_strike
    )
    call_oi = sum(q.open_interest for q in front_quotes if q.is_call)
    put_oi = sum(q.open_interest for q in front_quotes if not q.is_call)
    call_vol = sum(q.volume or 0 for q in all_quotes if q.is_call)
    put_vol = sum(q.volume or 0 for q in all_quotes if not q.is_call)
    skew_put = _iv_at_delta(front, snap.forward, -0.25)
    skew_call = _iv_at_delta(front, snap.forward, 0.25)

    # IV term structure and the 30-day ATM IV (variance-time interpolation when bracketed).
    term = []
    for key in expiries:
        options = by_expiry[key]
        term.append((key, min(o.t for o in options), _atm(options, snap.forward),
                     _iv_at_delta(options, snap.forward, -0.25), _iv_at_delta(options, snap.forward, 0.25)))
    target = 30 / YEAR_DAYS
    iv30 = None
    for (k0, t0, v0, *_), (k1, t1, v1, *_) in zip(term, term[1:]):
        if v0 and v1 and t0 <= target <= t1:
            w0, w1 = v0 * v0 * t0, v1 * v1 * t1
            iv30 = math.sqrt((w0 + (w1 - w0) * (target - t0) / (t1 - t0)) / target)
    if iv30 is None and term and term[-1][2]:
        iv30 = term[-1][2]  # longest available expiry (board may not reach 30 days)

    span = 0.05
    prices = [snap.forward * (1 - span + 2 * span * i / 40) for i in range(41)]
    curve_day = _total_gex_curve(front, np.array(prices), multiplier, DEFAULT_RATE) / 1e6
    curve_total = _total_gex_curve(priced, np.array(prices), multiplier, DEFAULT_RATE) / 1e6

    strikes = sorted(total_rows, key=lambda k: abs(k - snap.forward))[:60]
    profile = [
        StrikeGexNode(
            strike=k,
            call_gex=round(total_rows[k]["call_gex"], 1),
            put_gex=round(total_rows[k]["put_gex"], 1),
            net_gex=round(total_rows[k]["call_gex"] + total_rows[k]["put_gex"], 1),
            call_oi=total_rows[k]["call_oi"],
            put_oi=total_rows[k]["put_oi"],
            call_vol=total_rows[k]["call_vol"],
            put_vol=total_rows[k]["put_vol"],
        )
        for k in sorted(strikes)
    ]

    return OptionsChainSummary(
        symbol=snap.symbol,
        spot=round(snap.forward, 2),
        gex_neto_dia_m=round(_gex_millions(front, snap.forward, multiplier), 1),
        gex_neto_total_m=round(_gex_millions(priced, snap.forward, multiplier), 1),
        zero_gamma_dia=_round(find_gamma_flip(front, snap.forward, multiplier, DEFAULT_RATE)),
        zero_gamma_total=_round(find_gamma_flip(priced, snap.forward, multiplier, DEFAULT_RATE)),
        iv_atm_dia_pct=round(atm_iv * 100, 1),
        expected_move_1s_pts=round(snap.forward * atm_iv * math.sqrt(t_front), 2),
        straddle_atm_pts=round(straddle, 2),
        pc_ratio_oi_dia=round(put_oi / call_oi, 2) if call_oi else None,
        pc_ratio_volume=round(put_vol / call_vol, 2) if call_vol else None,
        iv_30d_pct=round(iv30 * 100, 1) if iv30 else None,
        skew_25d_pts=round((skew_put - skew_call) * 100, 1) if skew_put and skew_call else None,
        wall_gamma_dia=walls_day,
        wall_oi_dia=oi_day,
        wall_gamma_total=walls_total,
        wall_oi_total=oi_total,
        strike_profile=profile,
        gamma_curve_prices=[round(p, 2) for p in prices],
        gamma_curve_dia_m=[round(float(v), 1) for v in curve_day],
        gamma_curve_total_m=[round(float(v), 1) for v in curve_total],
        iv_expirations=[k[5:] for k, *_ in term],
        iv_atm_by_exp=[round(v * 100, 1) if v else None for _, _, v, _, _ in term],
        iv_25d_put_by_exp=[round(v * 100, 1) if v else None for _, _, _, v, _ in term],
        iv_25d_call_by_exp=[round(v * 100, 1) if v else None for _, _, _, _, v in term],
        as_of=snap.now.isoformat(),
    )


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 1) if value is not None else None


def _oi_summary(label: str, quotes: Sequence[OptionQuote], basis: float, etf_ratio: float) -> CmeExpirationOiSummary:
    by_strike: dict[float, list[int]] = {}
    for q in quotes:
        row = by_strike.setdefault(q.strike, [0, 0])
        row[0 if q.is_call else 1] += int(q.open_interest)
    calls = sum(r[0] for r in by_strike.values())
    puts = sum(r[1] for r in by_strike.values())
    call_wall = max(by_strike, key=lambda k: by_strike[k][0]) if by_strike else 0.0
    put_wall = max(by_strike, key=lambda k: by_strike[k][1]) if by_strike else 0.0
    major = max(by_strike, key=lambda k: sum(by_strike[k])) if by_strike else 0.0
    pain = max_pain(list(quotes)) or 0.0

    def cash(level: float) -> tuple[float, float]:
        spx = round(level - basis, 2)
        return spx, round(spx / etf_ratio, 2)

    (cw_s, cw_e), (pw_s, pw_e), (mw_s, mw_e), (mp_s, mp_e) = cash(call_wall), cash(put_wall), cash(major), cash(pain)
    return CmeExpirationOiSummary(
        expiration=label,
        call_oi_total=calls,
        put_oi_total=puts,
        pc_ratio=round(puts / calls, 2) if calls else 0.0,
        call_wall_es=call_wall, put_wall_es=put_wall, major_wall_es=major, max_pain_es=pain,
        call_wall_spx=cw_s, put_wall_spx=pw_s, major_wall_spx=mw_s, max_pain_spx=mp_s,
        call_wall_spy=cw_e, put_wall_spy=pw_e, major_wall_spy=mw_e, max_pain_spy=mp_e,
        strike_profile=[
            CmeStrikeOiNode(strike=k, call_oi=v[0], put_oi=v[1], total_oi=v[0] + v[1])
            for k, v in sorted(by_strike.items())
        ],
    )


def build_oi_report(snap: ChainSnapshot) -> CmeEsReport:
    """Open interest by strike (CME data via ATAS) with cash-index equivalents."""
    quotes = [q for q in snap.quotes if q.open_interest > 0]
    if not quotes:
        raise ValueError("La cadena no tiene open interest.")
    expiries = sorted({q.expiration for q in quotes})
    front = [q for q in quotes if q.expiration == expiries[0]]
    days = (expiries[-1] - snap.now).total_seconds() / 86400  # carry to the future's own expiry is ~ the last series
    basis = round(carry_basis(snap.forward, snap.symbol, days), 2)
    _, _, etf_ratio = CASH_INDEX.get(snap.symbol, ("", "", 10.0))
    change = (
        round((snap.forward - snap.previous_close) / snap.previous_close * 100, 2)
        if snap.previous_close else 0.0
    )
    return CmeEsReport(
        trade_date=snap.now.date().isoformat(),
        contract_month=contract_month(snap.contract),
        settle_price=round(snap.previous_close or snap.forward, 2),
        last_price=round(snap.forward, 2),
        change_pct=change,
        total_futures_oi=0,
        basis_es_spx=basis,
        front_day_summary=_oi_summary(expiries[0].date().isoformat(), front, basis, etf_ratio),
        total_40d_summary=_oi_summary(f"TODAS ({len(expiries)} vencimientos)", quotes, basis, etf_ratio),
        included_expirations=[e.strftime("%m-%d") for e in expiries],
        as_of=snap.now.isoformat(),
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
