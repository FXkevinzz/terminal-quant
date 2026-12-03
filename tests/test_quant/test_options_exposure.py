import math
from datetime import datetime, timedelta, timezone

import pytest

from app.quant.options_exposure import (
    OptionQuote,
    black76_greeks,
    black76_price,
    build_exposure_profile,
    expiration_datetime,
    implied_volatility,
    max_pain,
)

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
EXPIRY = NOW + timedelta(days=30)


def test_black76_put_call_parity_and_known_value():
    forward, strike, t, sigma, rate = 100.0, 100.0, 0.5, 0.2, 0.03
    call = black76_price(forward, strike, t, sigma, True, rate)
    put = black76_price(forward, strike, t, sigma, False, rate)
    assert call - put == pytest.approx(math.exp(-rate * t) * (forward - strike), abs=1e-10)
    # ATM Black-76 closed form: discount * F * (2N(sigma*sqrt(t)/2) - 1) = 5.5533
    from scipy.stats import norm
    closed_form = math.exp(-rate * t) * forward * (2 * norm.cdf(sigma * math.sqrt(t) / 2) - 1)
    assert call == pytest.approx(closed_form, abs=1e-10)
    assert call == pytest.approx(5.5533, abs=1e-4)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [90.0, 100.0, 112.0])
def test_implied_volatility_round_trip(is_call, strike):
    price = black76_price(100.0, strike, 0.25, 0.31, is_call)
    assert implied_volatility(price, 100.0, strike, 0.25, is_call) == pytest.approx(0.31, abs=1e-5)


def test_implied_volatility_rejects_prices_outside_bounds():
    assert implied_volatility(0.0, 100, 100, 0.1, True) is None
    assert implied_volatility(9.0, 110, 100, 0.1, True) is None  # below intrinsic
    assert implied_volatility(150.0, 100, 100, 0.1, True) is None  # above forward


def test_greeks_match_finite_differences():
    forward, strike, t, sigma = 7300.0, 7350.0, 10 / 365, 0.18
    greeks = black76_greeks(forward, strike, t, sigma, True)
    h = 0.5

    def delta(f=forward, s=sigma, tt=t):
        return black76_greeks(f, strike, tt, s, True).delta

    gamma_fd = (delta(f=forward + h) - delta(f=forward - h)) / (2 * h)
    vanna_fd = (delta(s=sigma + 1e-4) - delta(s=sigma - 1e-4)) / 2e-4
    charm_fd = -(delta(tt=t + 1e-5) - delta(tt=t - 1e-5)) / 2e-5
    price_up = black76_price(forward + h, strike, t, sigma, True)
    price_down = black76_price(forward - h, strike, t, sigma, True)
    assert greeks.delta == pytest.approx((price_up - price_down) / (2 * h), rel=1e-4)
    assert greeks.gamma == pytest.approx(gamma_fd, rel=1e-4)
    assert greeks.vanna == pytest.approx(vanna_fd, rel=1e-3)
    assert greeks.charm == pytest.approx(charm_fd, rel=1e-3)


def _chain(forward=7300.0, sigma=0.18):
    quotes = []
    t = (EXPIRY - NOW).total_seconds() / (365 * 24 * 3600)
    for strike in range(7000, 7605, 25):
        for is_call, oi in ((True, 1000 if strike >= 7400 else 100), (False, 1000 if strike <= 7200 else 100)):
            price = black76_price(forward, strike, t, sigma, is_call)
            quotes.append(
                OptionQuote(
                    expiration=EXPIRY, strike=float(strike), is_call=is_call,
                    open_interest=oi, bid=price * 0.99, ask=price * 1.01,
                )
            )
    return quotes


def test_profile_walls_flip_and_signs():
    profile = build_exposure_profile(_chain(), 7300.0, now=NOW)

    assert profile.options_used == len(_chain())
    assert profile.iv_sources["solved_mid"] == profile.options_used
    assert profile.call_wall_oi >= 7400 and profile.put_wall_oi <= 7200
    assert profile.call_wall >= 7400  # largest call gamma among the heavy call strikes
    assert profile.put_wall <= 7200
    calls = [row for row in profile.strikes if row.call_gex]
    puts = [row for row in profile.strikes if row.put_gex]
    assert all(row.call_gex > 0 for row in calls)
    assert all(row.put_gex < 0 for row in puts)
    # Heavy puts below and heavy calls above: a flip exists between the walls.
    assert profile.gamma_flip is not None
    assert profile.put_wall < profile.gamma_flip < profile.call_wall
    assert profile.regime == ("positive" if 7300 >= profile.gamma_flip else "negative")
    assert profile.atm_iv == pytest.approx(0.18, abs=1e-3)
    expected = 7300 * 0.18 * math.sqrt(30 / 365)
    assert profile.expected_move_1sd == pytest.approx(expected, rel=1e-3)


def test_atas_iv_is_used_when_present_and_expired_options_are_skipped():
    expired = OptionQuote(expiration=NOW - timedelta(hours=1), strike=7300, is_call=True, open_interest=10, last=5)
    with_iv = OptionQuote(expiration=EXPIRY, strike=7300, is_call=True, open_interest=10, iv=0.2)
    no_price = OptionQuote(expiration=EXPIRY, strike=7350, is_call=False, open_interest=10)

    profile = build_exposure_profile([expired, with_iv, no_price], 7300.0, now=NOW)

    assert profile.iv_sources["atas"] == 1
    assert profile.options_used == 1
    assert profile.options_skipped == 2


def test_max_pain_minimizes_holder_payout():
    quotes = [
        OptionQuote(expiration=EXPIRY, strike=100, is_call=True, open_interest=10),
        OptionQuote(expiration=EXPIRY, strike=110, is_call=True, open_interest=10),
        OptionQuote(expiration=EXPIRY, strike=90, is_call=False, open_interest=10),
        OptionQuote(expiration=EXPIRY, strike=100, is_call=False, open_interest=30),
    ]
    assert max_pain(quotes) == 100


def test_expiration_is_4pm_new_york():
    settle = expiration_datetime("2026-12-04")
    assert settle.astimezone(timezone.utc).hour == 21  # EST is UTC-5 in December


def test_profile_requires_positive_forward():
    with pytest.raises(ValueError):
        build_exposure_profile(_chain(), 0.0, now=NOW)


def test_v2_curve_crosses_zero_at_the_flip():
    profile = build_exposure_profile(_chain(), 7300.0, now=NOW)
    curve = profile.gamma_curve
    assert len(curve) == 81
    below = [p["gex"] for p in curve if p["spot"] < profile.gamma_flip - 30]
    above = [p["gex"] for p in curve if p["spot"] > profile.gamma_flip + 30]
    assert max(below) < 0 < min(above)  # heavy puts below, heavy calls above
    assert profile.flip_scenarios["base"] == pytest.approx(profile.gamma_flip)
    assert profile.flip_zone[0] <= profile.gamma_flip <= profile.flip_zone[1]


def test_v2_confidence_depends_on_distance_to_the_flip_zone():
    far = build_exposure_profile(_chain(forward=7500.0), 7500.0, now=NOW)
    assert far.regime == "positive" and far.regime_confidence == "robust"
    flip = build_exposure_profile(_chain(), 7300.0, now=NOW).gamma_flip
    near = build_exposure_profile(_chain(forward=flip), flip, now=NOW)
    assert near.flip_zone[0] - 1 <= flip <= near.flip_zone[1] + 1


def test_v2_expiry_breakdown_nodes_and_session_move():
    front = NOW + timedelta(hours=3)  # same-day expiry: 0DTE
    quotes = _chain() + [
        OptionQuote(expiration=front, strike=7300.0, is_call=is_call, open_interest=5000, last=10.0)
        for is_call in (True, False)
    ]
    profile = build_exposure_profile(quotes, 7300.0, now=NOW)
    assert [row.expiration for row in profile.by_expiry] == [front.date().isoformat(), EXPIRY.date().isoformat()]
    assert sum(row.share for row in profile.by_expiry) == pytest.approx(1.0)
    assert profile.by_expiry[0].days < 1
    # The session close is 16:00 New York today (NOW is 10:00 New York).
    assert profile.session_close.astimezone(timezone.utc).hour == 21
    hours = 6 / (365 * 24)
    assert profile.expected_move_session == pytest.approx(7300 * profile.atm_iv * math.sqrt(hours), rel=1e-6)
    assert profile.nodes and {node.kind for node in profile.nodes} <= {"freno", "acelerador"}
    assert all(abs(a.distance) <= abs(b.distance) for a, b in zip(profile.nodes, profile.nodes[1:]))
    # At the close the 0DTE options are gone, so the flip there uses only the monthly.
    assert profile.gamma_flip_at_close == pytest.approx(
        build_exposure_profile(_chain(), 7300.0, now=NOW + timedelta(hours=6)).gamma_flip, abs=2.0
    )


def test_next_session_close_skips_weekends():
    from app.quant.options_exposure import next_session_close

    friday_evening = datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc)  # 17:00 NY Friday
    assert next_session_close(friday_evening).date().isoformat() == "2026-12-07"
