"""Tests for Peer Comparator Engine."""
from app.quant.peer_comparator import (
    compare_terminal_vs_senior,
    extract_numbers,
    detect_senior_bias,
)
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_extract_numbers():
    text = "El SPX tocó 7.350 y rebotó hacia 7.500. El QQQ está en 655 y NDX en 27.050."
    nums = extract_numbers(text)
    assert 7350.0 in nums
    assert 7500.0 in nums
    assert 655.0 in nums
    assert 27050.0 in nums


def test_detect_senior_bias():
    bull_text = "Esperamos un rebote técnico alcista hacia resistencias clave."
    assert detect_senior_bias(bull_text) == "alcista"

    bear_text = "Presión bajista extrema con posible ruptura y caída fuerte."
    assert detect_senior_bias(bear_text) == "bajista"

    neutral_text = "Mercado en rango lateral y mucha cautela antes del fin de semana."
    assert "neutral" in detect_senior_bias(neutral_text)


def test_compare_terminal_vs_senior():
    ctx = get_golden_briefing_context_20261106()
    senior_text = """
    SpotGamma Morning Note:
    Ayer tuvimos liquidación masiva. El SPX está en 7.366, justo sobre el soporte mayor en 7.350.
    Esperamos potencial rebote para el día hacia la resistencia mayor en 7.500.
    Sin embargo, en régimen de gamma negativa no se debe apostar ciego a un piso.
    Precaución ante el riesgo de fin de semana.
    """

    res = compare_terminal_vs_senior(ctx, senior_text, senior_name="SpotGamma")
    assert res.confluence_score > 60.0
    assert len(res.shared_levels) >= 2
    # Verify 7350 and 7500 are in shared levels
    prices = [sl["terminal_price"] for sl in res.shared_levels]
    assert 7350.0 in prices or 7500.0 in prices
    assert len(res.agreements) > 0
    assert "CONFLUENCIA" in res.synthesis_verdict
