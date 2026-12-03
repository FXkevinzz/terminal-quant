"""
Tests for Volatility Complex:
- Expected Move (Implied Move) calculations.
- Term structure classification (Contango vs Backwardation).
- VIX jump percentile ranking since 1990.
- Correlated selloff without safe haven.
- Derivative calendar math (Monthly OPEX & VIX expiry).
"""

from datetime import date
from app.briefing.schemas import CorrelationRegime, VixTermStructure
from app.quant.volatility import (
    calculate_implied_move,
    calculate_vix_change_percentile,
    classify_vix_term_structure,
    detect_correlated_selloff,
    get_third_friday,
    get_vix_expiry,
)


def test_calculate_implied_move_standard():
    spot = 7366.0
    vix = 27.0
    move = calculate_implied_move(spot=spot, vix=vix, k_sigma=1.0)

    assert move.sigma_multiple == 1.0
    assert move.method == "vix_30d_annualized"
    # move = 7366 * 0.27 / sqrt(252) ≈ 7366 * 0.27 / 15.8745 ≈ 125.28 pts
    assert 7200.0 < move.low < 7300.0
    assert 7450.0 < move.high < 7550.0


def test_calculate_implied_move_0dte():
    spot = 7366.0
    move_0dte = calculate_implied_move(spot=spot, vix=27.0, k_sigma=1.0, is_0dte=True, vix1d=35.0)

    assert move_0dte.method == "vix1d_0dte"
    # 0DTE with VIX1D 35.0 gives wider bounds than VIX 27.0
    assert move_0dte.high > 7500.0


def test_classify_vix_term_structure():
    # Backwardation (VIX 27 > VIX3M 20.5 -> ratio ~ 1.31)
    struct_back, ratio_back = classify_vix_term_structure(vix=27.0, vix3m=20.5)
    assert struct_back == VixTermStructure.BACKWARDATION
    assert ratio_back > 1.05

    # Contango (VIX 14.5 < VIX3M 18.0 -> ratio ~ 0.80)
    struct_cont, ratio_cont = classify_vix_term_structure(vix=14.5, vix3m=18.0)
    assert struct_cont == VixTermStructure.CONTANGO
    assert ratio_cont < 0.95

    # Flat (VIX 17.5 vs VIX3M 17.7 -> ratio ~ 0.99)
    struct_flat, ratio_flat = classify_vix_term_structure(vix=17.5, vix3m=17.7)
    assert struct_flat == VixTermStructure.FLAT


def test_vix_change_percentile_empirical():
    # +70% daily jump in VIX is historically extreme (top 0.1% since 1990)
    percentile, n_samples, rank = calculate_vix_change_percentile(vix_change_pct=70.0)

    assert percentile >= 99.5
    assert n_samples >= 8700
    assert rank <= 10


def test_detect_correlated_selloff():
    # SPX -4.36% with TLT -0.42%, GLD -0.85%, UUP -0.18% (no safe haven anywhere)
    triggered, regime, msg = detect_correlated_selloff(
        spx_return_1d=-4.36,
        tlt_return_1d=-0.42,
        gld_return_1d=-0.85,
        uup_return_1d=-0.18,
    )
    assert triggered is True
    assert regime == CorrelationRegime.RISK_OFF_CORRELATED
    assert "sin refugio" in msg

    # Normal market where TLT rises when SPX drops (traditional flight to quality)
    trig_normal, reg_normal, _ = detect_correlated_selloff(
        spx_return_1d=-2.0,
        tlt_return_1d=+1.2,
        gld_return_1d=+0.5,
        uup_return_1d=+0.1,
    )
    assert trig_normal is False


def test_derivative_calendar_dates_november_2026():
    # November 2026: 1st is Sunday -> 1st Friday is Nov 6 -> 3rd Friday is Nov 20
    opex_nov_2026 = get_third_friday(2026, 11)
    assert opex_nov_2026 == date(2026, 11, 20)

    # VIX expiry for November 2026: 30 days before Dec 2026 OPEX (Dec 18, 2026 - 30 days = Nov 18, 2026)
    vix_nov_2026 = get_vix_expiry(2026, 11)
    assert vix_nov_2026 == date(2026, 11, 18)
