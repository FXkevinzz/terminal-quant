"""
Golden Fixtures representing 4 fundamental market regimes:
1. Normal: Positive gamma, low VIX, contango, normal sizing.
2. FOMC: Macro high-impact event within hours, event_risk flag, compressed pre-announcement range.
3. Post-Shock: Drop > 3% or VIX +40%, negative gamma, backwardation, size_minimo, no_overnight.
4. OPEX: Options expiration within 1 day, opex_gamma_pin active, gamma pin to walls.
"""

from datetime import datetime, timezone
from app.briefing.schemas import (
    BiasFactor,
    BiasLabel,
    BiasMethod,
    BiasSummary,
    BriefingContext,
    DataHealth,
    GammaRegime,
    GammaWindow,
    ImpliedMove,
    InstrumentLevels,
    LiquidityRegime,
    MacroEvent,
    MacroEventType,
    MacroImpact,
    MarketRegime,
    MasterLevel,
    OverallHealthStatus,
    PriceLevel,
    Scenario,
    ScenarioProbabilitySource,
    ScenarioSize,
    SessionType,
    SourceHealth,
    SourceStatus,
    VixTermStructure,
)


def get_golden_normal_regime() -> BriefingContext:
    ref_ts = datetime(2026, 10, 15, 8, 0, 0, tzinfo=timezone.utc)
    return BriefingContext(
        report_id="BRF-20261015-NORMAL",
        generated_at=ref_ts,
        session=SessionType.PREMARKET,
        data_health=DataHealth(
            overall=OverallHealthStatus.OK,
            per_source=[
                SourceHealth(source="gex_levels_v4", last_update=ref_ts, age_seconds=300, status=SourceStatus.OK),
                SourceHealth(source="spot_prices", last_update=ref_ts, age_seconds=60, status=SourceStatus.OK),
            ],
        ),
        regime=MarketRegime(
            gamma_regime=GammaRegime.POSITIVE,
            gamma_window=GammaWindow.TOTAL,
            vix=14.5,
            vix_percentile_1y=22.0,
            vix_change_pct=-2.5,
            vix_term_structure=VixTermStructure.CONTANGO,
            implied_move=ImpliedMove(low=7450.0, high=7520.0, method="vix_30d_annualized"),
            liquidity=LiquidityRegime.HIGH,
        ),
        bias=BiasSummary(
            score=45,
            label=BiasLabel.ALCISTA,
            confidence=75,
            method=BiasMethod.HEURISTIC_V0,
            factors=[
                BiasFactor(name="gamma_positive", value="positive", weight=40.0, contribution=30.0),
                BiasFactor(name="vix_contango", value="contango", weight=30.0, contribution=15.0),
            ],
            flags=[],
        ),
        instruments={
            "SPX": InstrumentLevels(
                symbol="SPX",
                spot=7485.0,
                spot_ts=ref_ts,
                resistances=[PriceLevel(price=7500.0, type="call_wall", source="gex", ts=ref_ts, strength=5)],
                supports=[PriceLevel(price=7450.0, type="put_wall", source="gex", ts=ref_ts, strength=5)],
                g_flip=7440.0,
                call_wall_major=7500.0,
                put_wall_major=7450.0,
            ),
        },
        scenarios=[
            Scenario(
                id="A",
                name="Continuación alcista hacia Call Wall",
                probability_label="moderada ventaja",
                probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
                trigger=["Sostiene 7.480"],
                invalidation="Pérdida de 7.460",
                targets=[7500.0, 7520.0],
                entry="Largo en retest 7.480",
                stop="Bajo 7.460",
                size=ScenarioSize.NORMAL,
            )
        ],
        master_level=MasterLevel(
            zone_label="SPX 7.480–7.500",
            spx_zone="7.480–7.500",
            spy_equivalent="745–747",
            es_equivalent="~7.510–7.530",
            above_rules=["Sobre 7.500: extensión a 7.520"],
            below_rules=["Bajo 7.480: consolidación hacia 7.450"],
        ),
    )


def get_golden_fomc_regime() -> BriefingContext:
    ref_ts = datetime(2026, 9, 18, 8, 0, 0, tzinfo=timezone.utc)
    return BriefingContext(
        report_id="BRF-20260918-FOMC",
        generated_at=ref_ts,
        session=SessionType.PREMARKET,
        data_health=DataHealth(overall=OverallHealthStatus.OK),
        regime=MarketRegime(
            gamma_regime=GammaRegime.NEUTRAL,
            gamma_window=GammaWindow.TOTAL,
            vix=18.0,
            vix_term_structure=VixTermStructure.FLAT,
            implied_move=ImpliedMove(low=7200.0, high=7320.0, method="vix_30d_annualized"),
        ),
        bias=BiasSummary(
            score=0,
            label=BiasLabel.NEUTRAL,
            confidence=50,
            method=BiasMethod.HEURISTIC_V0,
            flags=["event_risk", "size_minimo"],
        ),
        instruments={
            "SPX": InstrumentLevels(
                symbol="SPX",
                spot=7260.0,
                spot_ts=ref_ts,
                resistances=[PriceLevel(price=7300.0, type="call_wall", source="gex", ts=ref_ts, strength=5)],
                supports=[PriceLevel(price=7220.0, type="put_wall", source="gex", ts=ref_ts, strength=5)],
                g_flip=7250.0,
                call_wall_major=7300.0,
                put_wall_major=7220.0,
            ),
        },
        scenarios=[
            Scenario(
                id="A",
                name="Rango comprimido pre-FOMC",
                probability_label="alta",
                probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
                trigger=["Comportamiento lateral pre-14:00 ET"],
                invalidation="Ruptura temprana",
                targets=[7280.0, 7240.0],
                entry="No operar o tamaño mínimo",
                stop="Extremos del rango",
                size=ScenarioSize.MINIMO,
            )
        ],
        events=[
            MacroEvent(
                ts=datetime(2026, 9, 18, 14, 0, 0, tzinfo=timezone.utc),
                type=MacroEventType.FOMC,
                impact=MacroImpact.HIGH,
                name="FOMC Rate Decision",
            )
        ],
        master_level=MasterLevel(
            zone_label="SPX 7.250 Pivot FOMC",
            spx_zone="7.250",
            spy_equivalent="722",
            es_equivalent="~7.275",
            above_rules=["Sobre 7.260: rango alcista a 7.300"],
            below_rules=["Bajo 7.240: rango bajista a 7.220"],
        ),
    )


def get_golden_opex_regime() -> BriefingContext:
    ref_ts = datetime(2026, 10, 16, 8, 0, 0, tzinfo=timezone.utc)
    return BriefingContext(
        report_id="BRF-20261016-OPEX",
        generated_at=ref_ts,
        session=SessionType.PREMARKET,
        data_health=DataHealth(overall=OverallHealthStatus.OK),
        regime=MarketRegime(
            gamma_regime=GammaRegime.POSITIVE,
            gamma_window=GammaWindow.ZERO_DTE,
            vix=15.0,
            vix_term_structure=VixTermStructure.CONTANGO,
            implied_move=ImpliedMove(low=7480.0, high=7520.0, method="vix_30d_annualized"),
        ),
        bias=BiasSummary(
            score=10,
            label=BiasLabel.NEUTRAL,
            confidence=70,
            method=BiasMethod.HEURISTIC_V0,
            flags=["opex_gamma_pin"],
        ),
        instruments={
            "SPX": InstrumentLevels(
                symbol="SPX",
                spot=7500.0,
                spot_ts=ref_ts,
                resistances=[PriceLevel(price=7510.0, type="call_wall", source="gex", ts=ref_ts, strength=5)],
                supports=[PriceLevel(price=7490.0, type="put_wall", source="gex", ts=ref_ts, strength=5)],
                call_wall_major=7510.0,
                put_wall_major=7490.0,
                max_pain=7500.0,
            ),
        },
        scenarios=[
            Scenario(
                id="A",
                name="Gamma Pin en 7.500",
                probability_label="alta",
                probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
                trigger=["Spot gravita hacia 7.500"],
                invalidation="Desanclaje con volumen",
                targets=[7500.0],
                entry="Venta de prima en extremos",
                stop="Ruptura de 7.485 o 7.515",
                size=ScenarioSize.NORMAL,
            )
        ],
        events=[
            MacroEvent(
                ts=datetime(2026, 10, 16, 16, 0, 0, tzinfo=timezone.utc),
                type=MacroEventType.OPEX,
                impact=MacroImpact.HIGH,
                name="Monthly OPEX",
            )
        ],
        master_level=MasterLevel(
            zone_label="SPX 7.500 Strike Pin",
            spx_zone="7.500",
            spy_equivalent="747",
            es_equivalent="~7.525",
            above_rules=["Sobre 7.505: tope en 7.510 Call Wall"],
            below_rules=["Bajo 7.495: suelo en 7.490 Put Wall"],
        ),
    )
