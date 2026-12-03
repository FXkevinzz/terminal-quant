from datetime import datetime, timezone

from app.briefing.schemas import InstrumentLevels, PriceLevel
from app.quant.scenarios import generate_pre_market_scenarios


def _instrument(spot=100.0):
    now = datetime(2026, 11, 24, tzinfo=timezone.utc)
    return InstrumentLevels(
        symbol="SPX",
        spot=spot,
        spot_ts=now,
        g_flip=101.0,
        put_wall_major=103.0,
        call_wall_major=104.0,
        max_pain=104.0,
        supports=[
            PriceLevel(price=95.0, type="technical", source="manual_text", ts=now, strength=3),
        ],
    )


def test_premarket_scenarios_match_requested_order_and_use_real_targets():
    result = generate_pre_market_scenarios(
        _instrument(),
        overnight_high=105,
        overnight_low=95,
        price_direction="falling",
    )

    assert [scenario.id for scenario in result.scenarios] == ["A", "B", "C"]
    assert [scenario.name for scenario in result.scenarios] == ["Alcista", "Rango", "Bajista"]
    assert result.scenarios[0].targets == [104.0]
    assert "30 minutos" in result.scenarios[1].invalidation
    assert result.scenarios[2].targets == [95.0]
    assert result.master_level.label == "Put Wall"
    assert result.master_level.price == 103.0
    assert result.master_level.side == "support"


def test_explicit_master_level_wins_and_missing_support_is_not_fabricated():
    instrument = _instrument()
    instrument.supports = []
    result = generate_pre_market_scenarios(
        instrument,
        explicit_master_level=99.0,
    )

    assert result.master_level.price == 99.0
    assert result.master_level.explicit is True
    assert result.scenarios[2].targets == []
    assert "no informado" in result.scenarios[2].notes.lower()


def test_master_level_uses_overnight_midpoint_for_nearby_structural_tie():
    result = generate_pre_market_scenarios(
        _instrument(),
        overnight_high=110.0,
        overnight_low=100.0,
    )

    assert result.master_level.label == "Put Wall"
    assert result.master_level.side == "support"
