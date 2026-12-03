"""
Unit tests for BriefingContext v0.2 schema rules and validations.
"""

import pytest
from pydantic import ValidationError
from app.briefing.schemas import (
    BriefingContext,
    ScenarioProbabilitySource,
)
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_golden_briefing_context_validates():
    ctx = get_golden_briefing_context_20261106()
    assert ctx.report_id == "BRF-20261106-PRE-001"
    assert ctx.schema_version == "0.2"
    assert ctx.regime.gamma_regime == "negative"
    assert ctx.bias.score == 0
    assert "SPX" in ctx.instruments
    assert len(ctx.scenarios) == 3


def test_subjective_probability_cannot_have_percentage():
    ctx = get_golden_briefing_context_20261106()
    # If subjective_v0, probability must be None
    ctx.scenarios[0].probability = 45.0
    with pytest.raises(ValidationError) as exc:
        BriefingContext.model_validate(ctx.model_dump())
    assert "subjective_v0" in str(exc.value)


def test_calibrated_probabilities_must_sum_to_100():
    ctx = get_golden_briefing_context_20261106()
    for sc in ctx.scenarios:
        sc.probability_source = ScenarioProbabilitySource.CALIBRATED_MODEL
    ctx.scenarios[0].probability = 50.0
    ctx.scenarios[1].probability = 30.0
    ctx.scenarios[2].probability = 10.0  # Sum is 90%, should fail

    with pytest.raises(ValidationError) as exc:
        BriefingContext.model_validate(ctx.model_dump())
    assert "must sum to 100.0%" in str(exc.value)

    # Now make it 100%
    ctx.scenarios[2].probability = 20.0
    valid_ctx = BriefingContext.model_validate(ctx.model_dump())
    assert valid_ctx.scenarios[2].probability == 20.0


def test_analog_base_rate_requires_sample_size():
    ctx = get_golden_briefing_context_20261106()
    ctx.scenarios[0].probability_source = ScenarioProbabilitySource.ANALOG_BASE_RATE
    ctx.scenarios[0].probability = 55.0
    ctx.scenarios[0].sample_size = None  # Missing sample size
    with pytest.raises(ValidationError) as exc:
        BriefingContext.model_validate(ctx.model_dump())
    assert "sample_size must be declared" in str(exc.value)
