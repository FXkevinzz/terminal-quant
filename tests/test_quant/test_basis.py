"""
Tests for Basis calculation and level conversion between Cash Indices and Futures.
"""

from datetime import datetime, timezone
from app.briefing.schemas import PriceLevel
from app.quant.basis import BasisCalculator


def test_compute_basis_normal_and_anomalous():
    calc = BasisCalculator(historical_median_basis={"ES_SPX": 25.0})

    # Normal basis: ES 7391.0 - SPX 7366.0 = +25.0
    quote_normal = calc.compute_basis(
        future_symbol="ES",
        index_symbol="SPX",
        future_spot=7391.0,
        index_spot=7366.0,
    )
    assert quote_normal.basis_value == 25.0
    assert quote_normal.is_anomalous is False

    # Anomalous basis: ES 7420.0 - SPX 7366.0 = +54.0 (diff of 29 pts > 15 pts)
    quote_anomalous = calc.compute_basis(
        future_symbol="ES",
        index_symbol="SPX",
        future_spot=7420.0,
        index_spot=7366.0,
    )
    assert quote_anomalous.basis_value == 54.0
    assert quote_anomalous.is_anomalous is True
    assert "ALERTA: Desviación anómala" in quote_anomalous.notes


def test_convert_levels_using_basis():
    calc = BasisCalculator()
    now = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    spx_levels = [
        PriceLevel(price=7350.0, type="put_wall", source="manual", ts=now, strength=5),
        PriceLevel(price=7400.0, type="call_wall", source="manual", ts=now, strength=5),
    ]

    # Basis ES vs SPX = +25.0
    es_levels = calc.convert_levels(spx_levels, basis_value=25.0, target_future_symbol="ES")
    assert len(es_levels) == 2
    assert es_levels[0].price == 7375.0
    assert es_levels[1].price == 7425.0


def test_generate_future_sequence():
    calc = BasisCalculator()
    # NDX targets: [27050.0, 27131.0, 27200.0] with NQ basis +70.0
    ndx_targets = [27050.0, 27131.0, 27200.0]
    nq_targets = calc.generate_future_sequence(ndx_targets, basis_value=70.0)
    assert nq_targets == [27120.0, 27201.0, 27270.0]
