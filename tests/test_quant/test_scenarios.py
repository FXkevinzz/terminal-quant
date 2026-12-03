"""
Tests for Automated Scenario Generator.
Verifies that all targets and triggers are grounded 100% in real levels and no_trade blocks execution.
"""

from datetime import datetime, timezone
from app.briefing.schemas import (
    GammaRegime,
    InstrumentLevels,
    MarketRegime,
    PriceLevel,
    ScenarioSize,
)
from app.quant.scenarios import generate_scenarios


def test_scenarios_derived_from_actual_levels():
    now = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    spx = InstrumentLevels(
        symbol="SPX",
        spot=7366.0,
        spot_ts=now,
        resistances=[
            PriceLevel(price=7375.0, type="technical", source="gex", ts=now, strength=3),
            PriceLevel(price=7400.0, type="put_wall", source="gex", ts=now, strength=5),
            PriceLevel(price=7425.0, type="technical", source="gex", ts=now, strength=3),
            PriceLevel(price=7450.0, type="call_wall", source="gex", ts=now, strength=5),
        ],
        supports=[
            PriceLevel(price=7350.0, type="put_wall_major", source="gex", ts=now, strength=5),
            PriceLevel(price=7340.0, type="technical", source="manual", ts=now, strength=3),
            PriceLevel(price=7300.0, type="confluence", source="manual", ts=now, strength=5),
        ],
        g_flip=7439.0,
        put_wall_major=7350.0,
        call_wall_major=7450.0,
    )
    regime = MarketRegime(gamma_regime=GammaRegime.NEGATIVE, vix=27.0)

    scenarios = generate_scenarios(spx=spx, regime=regime, size=ScenarioSize.MINIMO)

    assert len(scenarios) == 3
    sc_a, sc_b, sc_c = scenarios[0], scenarios[1], scenarios[2]

    # Scenario A targets must be resistance levels from SPX: 7375, 7400, 7425, 7450
    assert sc_a.targets == [7375.0, 7400.0, 7425.0, 7450.0]
    assert sc_a.probability is None  # subjective_v0 rule
    assert sc_a.size == ScenarioSize.MINIMO

    # Scenario B targets must be support levels from SPX: 7350, 7340, 7300
    assert sc_b.targets == [7350.0, 7340.0, 7300.0]

    # Scenario C range endpoints
    assert 7375.0 in sc_c.targets
    assert 7350.0 in sc_c.targets


def test_scenarios_blocked_in_no_trade():
    now = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)
    spx = InstrumentLevels(symbol="SPX", spot=7366.0, spot_ts=now)
    regime = MarketRegime(gamma_regime=GammaRegime.NEGATIVE, vix=48.0)

    scenarios = generate_scenarios(
        spx=spx,
        regime=regime,
        is_no_trade=True,
        no_trade_reason="VIX extremo en gamma negativa.",
    )

    assert len(scenarios) == 1
    assert scenarios[0].id == "NO_TRADE"
    assert "HOY NO OPERAR" in scenarios[0].notes
