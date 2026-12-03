"""
Tests for Post-LLM Validator (Locale in Spanish, exact level matching, tolerance, hallucination catching).
"""

from app.briefing.validator import PostLLMValidator
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_validator_passes_on_grounded_text():
    ctx = get_golden_briefing_context_20261106()
    validator = PostLLMValidator()

    # Grounded narrative matching ctx facts exactly
    grounded_text = """
    Ayer el SPX se desplomó hacia 7.350 (-4,4%).
    El VIX saltó a 27 (+70%), su 3ª mayor subida histórica en percentil 99,9% con N=8782.
    El SPX está en ~7.366, bajo el G-Flip 7.439 y sobre el Put Wall Major 7.350.
    Rango implícito: 7.327 – 7.405.
    Resistencias clave en 7.375 y 7.400.
    """

    res = validator.validate_text(grounded_text, ctx)
    assert res.is_valid is True
    assert len(res.violations) == 0


def test_validator_catches_hallucinated_price_levels():
    ctx = get_golden_briefing_context_20261106()
    validator = PostLLMValidator()

    # Text containing invented price levels: 7.390 and 7.412 are NOT in context!
    hallucinated_text = """
    El SPX rebotará hacia 7.390 y si lo supera atacará 7.412.
    """

    res = validator.validate_text(hallucinated_text, ctx)
    assert res.is_valid is False
    assert len(res.violations) >= 2
    invented_prices = [v.numeric_value for v in res.violations]
    assert 7390.0 in invented_prices
    assert 7412.0 in invented_prices
    assert all("no coincide con ningún nivel exacto" in v.reason for v in res.violations)


def test_validator_catches_hallucinated_percentages():
    ctx = get_golden_briefing_context_20261106()
    validator = PostLLMValidator()

    # Invented percentage: 15.5% is not in context
    hallucinated_text = """
    La probabilidad del rebote es del 15,5% según el análisis.
    """

    res = validator.validate_text(hallucinated_text, ctx)
    assert res.is_valid is False
    assert any(v.category == "percentage" and v.numeric_value == 15.5 for v in res.violations)


def test_validator_respects_exemptions():
    ctx = get_golden_briefing_context_20261106()
    validator = PostLLMValidator()

    # Non-data numbers: dates, time, ordinals, timeframes, greek indicators
    exempted_text = """
    Informe del 6 nov 2026 a las 8:30 ET.
    Velas de 5 min con confluencia 8G y rango de 1σ.
    Es la 3ª subida más fuerte en una ventana de 1-2 semanas.
    Revisión de agenda entre 10–16 nov.
    """

    res = validator.validate_text(exempted_text, ctx)
    assert res.is_valid is True
    assert res.exempted_count >= 5
    assert len(res.violations) == 0


def test_spanish_number_formatting_parsing():
    ctx = get_golden_briefing_context_20261106()
    validator = PostLLMValidator()

    # Spanish formats: thousands dot, decimal comma, unicode minus
    text = "El SPX cotiza en 7.366 y QQQ en 657,6 con caída de −4,4%."
    res = validator.validate_text(text, ctx)
    assert res.is_valid is True
