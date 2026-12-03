"""
Golden tests verifying BriefingContext rendering and constraints across the 4 key market regimes:
1. Normal (Positive gamma, low VIX, contango)
2. FOMC (High impact event, event_risk, compressed range)
3. Post-Shock (Negative gamma, backwardation, size_minimo, no_overnight)
4. OPEX (Monthly expiration, opex_gamma_pin)
"""

from app.briefing.generator import BriefingGenerator
from tests.fixtures.golden_regimes import (
    get_golden_fomc_regime,
    get_golden_normal_regime,
    get_golden_opex_regime,
)
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_normal_regime_golden_rendering():
    ctx = get_golden_normal_regime()
    gen = BriefingGenerator()
    res = gen.generate(ctx, use_llm=False)

    assert res["status"] == "draft"
    full_md = res["full_markdown"]
    assert "Gamma POSITIVE" in full_md
    assert "7.500" in full_md
    assert "NORMAL" in full_md


def test_fomc_regime_golden_rendering():
    ctx = get_golden_fomc_regime()
    gen = BriefingGenerator()
    res = gen.generate(ctx, use_llm=False)

    full_md = res["full_markdown"]
    assert "EVENT_RISK" in full_md
    assert "SIZE_MINIMO" in full_md
    assert "FOMC Rate Decision" in full_md


def test_post_shock_regime_golden_rendering():
    ctx = get_golden_briefing_context_20261106()
    gen = BriefingGenerator()
    res = gen.generate(ctx, use_llm=False)

    full_md = res["full_markdown"]
    assert "Gamma NEGATIVE" in full_md
    assert "7.350" in full_md
    assert "NO_OVERNIGHT" in full_md
    assert "WEEKEND_RISK" in full_md


def test_opex_regime_golden_rendering():
    ctx = get_golden_opex_regime()
    gen = BriefingGenerator()
    res = gen.generate(ctx, use_llm=False)

    full_md = res["full_markdown"]
    assert "OPEX_GAMMA_PIN" in full_md
    assert "7.500" in full_md
