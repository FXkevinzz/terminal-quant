"""
Tests for Risk Flags Evaluator and Sizing Engine.
Verifies all declarative rules from docs/risk_flags.yaml and no_trade gating.
"""

from datetime import datetime, timezone
from app.briefing.schemas import (
    DataHealth,
    GammaRegime,
    ImpliedMove,
    MacroEvent,
    MacroEventType,
    MacroImpact,
    MarketRegime,
    OverallHealthStatus,
    ScenarioSize,
)
from app.risk.evaluator import RiskEvaluator


def test_evaluate_flags_friday_post_shock():
    evaluator = RiskEvaluator()
    # Friday morning (Nov 6, 2026 is Friday)
    friday_dt = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    regime = MarketRegime(
        gamma_regime=GammaRegime.NEGATIVE,
        vix=27.0,
        implied_move=ImpliedMove(low=7327.0, high=7405.0, method="vix_30d"),
    )
    health = DataHealth(overall=OverallHealthStatus.OK)

    flags, size, is_no_trade, _ = evaluator.evaluate_flags(
        ref_datetime=friday_dt,
        regime=regime,
        data_health=health,
        spot=7366.0,
        g_flip=7439.0,
        events=[],
        session="premarket",
    )

    assert "weekend_risk" in flags
    assert "no_overnight" in flags
    assert "size_minimo" in flags
    assert size == ScenarioSize.MINIMO
    assert is_no_trade is False


def test_event_risk_flag_trigger():
    evaluator = RiskEvaluator()
    now = datetime(2026, 11, 6, 7, 0, 0, tzinfo=timezone.utc)
    event_at_830 = datetime(2026, 11, 6, 8, 30, 0, tzinfo=timezone.utc)

    events = [
        MacroEvent(
            ts=event_at_830,
            type=MacroEventType.MACRO,
            impact=MacroImpact.HIGH,
            name="Non-Farm Payrolls",
        )
    ]
    regime = MarketRegime(gamma_regime=GammaRegime.POSITIVE, vix=15.0)
    health = DataHealth(overall=OverallHealthStatus.OK)

    flags, size, _, _ = evaluator.evaluate_flags(
        ref_datetime=now,
        regime=regime,
        data_health=health,
        spot=7400.0,
        g_flip=7380.0,
        events=events,
        session="premarket",
    )

    assert "event_risk" in flags
    assert "no_overnight" in flags


def test_no_trade_state_on_stale_data():
    evaluator = RiskEvaluator()
    now = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    regime = MarketRegime(gamma_regime=GammaRegime.POSITIVE, vix=16.0)
    # Stale data health
    health = DataHealth(overall=OverallHealthStatus.STALE)

    flags, size, is_no_trade, reason = evaluator.evaluate_flags(
        ref_datetime=now,
        regime=regime,
        data_health=health,
        spot=7400.0,
        g_flip=7380.0,
        events=[],
    )

    assert is_no_trade is True
    assert "no_trade" in flags
    assert "data_stale" in flags
    assert "STALE" in reason
