"""
Reference BriefingContext built from Friday 2026-11-06 real-world data.

It is the golden fixture for the test suite and the API's demo fallback when
no active context has been saved yet. Its prices are from 2026-11-06 and must
never be presented as current market data.
"""

REFERENCE_REPORT_ID = "BRF-20261106-PRE-001"

from datetime import date, datetime, timezone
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


def get_golden_briefing_context_20261106() -> BriefingContext:
    ref_ts = datetime(2026, 11, 6, 8, 0, 0, tzinfo=timezone.utc)

    # 1. Data Health
    health = DataHealth(
        overall=OverallHealthStatus.OK,
        per_source=[
            SourceHealth(
                source="gex_levels_v4",
                last_update=datetime(2026, 11, 6, 7, 45, 0, tzinfo=timezone.utc),
                age_seconds=900.0,
                status=SourceStatus.OK,
            ),
            SourceHealth(
                source="spot_prices",
                last_update=datetime(2026, 11, 6, 7, 58, 0, tzinfo=timezone.utc),
                age_seconds=120.0,
                status=SourceStatus.OK,
            ),
            SourceHealth(
                source="macro_calendar",
                last_update=datetime(2026, 11, 6, 7, 0, 0, tzinfo=timezone.utc),
                age_seconds=3600.0,
                status=SourceStatus.OK,
            ),
        ],
    )

    # 2. Market Regime
    regime = MarketRegime(
        gamma_regime=GammaRegime.NEGATIVE,
        gamma_window=GammaWindow.TOTAL,
        vix=27.0,
        vix_percentile_1y=88.5,
        vix_change_pct=70.0,
        vix_change_percentile_since_1990=99.9,
        vix_sample_size_since_1990=8782,
        vix_as_of_date=date(2026, 11, 5),
        vix_term_structure=VixTermStructure.BACKWARDATION,
        implied_move=ImpliedMove(
            sigma_multiple=1.0,
            low=7327.0,
            high=7405.0,
            method="vix_30d_annualized",
        ),
        liquidity=LiquidityRegime.NORMAL,
    )

    # 3. Bias
    bias = BiasSummary(
        score=0,
        label=BiasLabel.NEUTRAL,
        confidence=65,
        method=BiasMethod.HEURISTIC_V0,
        factors=[
            BiasFactor(name="gamma_regime", value="negative", weight=30.0, contribution=-30.0),
            BiasFactor(name="vix_spike", value=70.0, weight=20.0, contribution=-20.0),
            BiasFactor(name="overnight_futures_bounce", value="ES +30pb, NQ +170pb", weight=25.0, contribution=25.0),
            BiasFactor(name="put_wall_support", value="7350 held", weight=25.0, contribution=25.0),
        ],
        flags=["size_minimo", "no_overnight", "no_fade", "weekend_risk"],
    )

    # 4. Instruments
    # SPX
    spx_resistances = [
        PriceLevel(price=7375.0, type="technical", source="gex_levels_v4", ts=ref_ts, strength=3),
        PriceLevel(price=7400.0, type="put_wall", source="gex_levels_v4", ts=ref_ts, strength=5, description="Put Wall"),
        PriceLevel(price=7425.0, type="technical", source="gex_levels_v4", ts=ref_ts, strength=3),
        PriceLevel(price=7439.0, type="g_flip", source="gex_levels_v4", ts=ref_ts, strength=4, description="G-Flip"),
        PriceLevel(price=7450.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=4, description="5G Confluencia"),
        PriceLevel(price=7475.0, type="call_wall", source="gex_levels_v4", ts=ref_ts, strength=5, description="Call Wall"),
        PriceLevel(price=7500.0, type="major_wall", source="gex_levels_v4", ts=ref_ts, strength=5),
    ]
    spx_supports = [
        PriceLevel(price=7350.0, type="put_wall_major", source="gex_levels_v4", ts=ref_ts, strength=5, description="Put Wall Major"),
        PriceLevel(price=7345.0, type="friction", source="gex_levels_v4", ts=ref_ts, strength=3),
        PriceLevel(price=7340.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=7327.0, type="1d_min", source="market_data", ts=ref_ts, strength=3, description="mín. 1D"),
        PriceLevel(price=7300.0, type="confluence_maxima", source="manual_confluence", ts=ref_ts, strength=5, description="8G Confluencia Máxima"),
        PriceLevel(price=7273.0, type="technical", source="manual_confluence", ts=ref_ts, strength=2),
        PriceLevel(price=7250.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=4, description="6G"),
    ]
    spx = InstrumentLevels(
        symbol="SPX",
        spot=7366.0,
        spot_ts=ref_ts,
        resistances=spx_resistances,
        supports=spx_supports,
        g_flip=7439.0,
        put_wall_major=7350.0,
        call_wall_major=7475.0,
        expected_move_1sigma=114.56,
        prior_close=7688.0,
        change_1d_pct=-4.4,
    )

    # NDX
    ndx_resistances = [
        PriceLevel(price=27050.0, type="call_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Call Wall Major"),
        PriceLevel(price=27131.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=27200.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=27310.0, type="1d_max", source="market_data", ts=ref_ts, strength=3, description="máx. 1D"),
        PriceLevel(price=27542.0, type="technical", source="manual_confluence", ts=ref_ts, strength=2),
    ]
    ndx_supports = [
        PriceLevel(price=27000.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=26843.0, type="g_flip", source="manual_confluence", ts=ref_ts, strength=4, description="G-Flip"),
        PriceLevel(price=26800.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=26720.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
        PriceLevel(price=26600.0, type="put_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Put Wall Major"),
        PriceLevel(price=26400.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=4, description="5G"),
    ]
    ndx = InstrumentLevels(
        symbol="NDX",
        spot=27039.0,
        spot_ts=ref_ts,
        resistances=ndx_resistances,
        supports=ndx_supports,
        g_flip=26843.0,
        put_wall_major=26600.0,
        call_wall_major=27050.0,
    )

    # QQQ
    qqq = InstrumentLevels(
        symbol="QQQ",
        spot=657.6,
        spot_ts=ref_ts,
        resistances=[
            PriceLevel(price=660.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
            PriceLevel(price=664.2, type="1d_max", source="market_data", ts=ref_ts, strength=3, description="máx. 1D"),
            PriceLevel(price=665.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
            PriceLevel(price=670.0, type="call_wall", source="manual_confluence", ts=ref_ts, strength=5, description="Call Wall"),
            PriceLevel(price=675.0, type="confluence_maxima", source="manual_confluence", ts=ref_ts, strength=5, description="8G"),
        ],
        supports=[
            PriceLevel(price=657.43, type="g_flip", source="manual_confluence", ts=ref_ts, strength=4, description="G-Flip"),
            PriceLevel(price=655.0, type="major", source="manual_confluence", ts=ref_ts, strength=4, description="Major"),
            PriceLevel(price=651.0, type="1d_min", source="market_data", ts=ref_ts, strength=3, description="mín. 1D"),
            PriceLevel(price=650.0, type="put_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Put Wall Major"),
            PriceLevel(price=645.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=3),
            PriceLevel(price=640.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=4),
        ],
        g_flip=657.43,
        put_wall_major=650.0,
        call_wall_major=670.0,
    )

    # SPY
    spy = InstrumentLevels(
        symbol="SPY",
        spot=734.4,
        spot_ts=ref_ts,
        resistances=[
            PriceLevel(price=735.0, type="put_wall", source="manual_confluence", ts=ref_ts, strength=4, description="Put Wall"),
            PriceLevel(price=735.87, type="g_flip", source="manual_confluence", ts=ref_ts, strength=4, description="G-Flip"),
            PriceLevel(price=738.3, type="1d_max", source="market_data", ts=ref_ts, strength=3, description="máx. 1D"),
            PriceLevel(price=740.0, type="call_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Call Wall Major"),
            PriceLevel(price=745.0, type="confluence", source="manual_confluence", ts=ref_ts, strength=3),
        ],
        supports=[
            PriceLevel(price=733.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
            PriceLevel(price=730.5, type="1d_min", source="market_data", ts=ref_ts, strength=3, description="mín. 1D"),
            PriceLevel(price=730.0, type="put_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Put Wall Major"),
            PriceLevel(price=728.0, type="technical", source="manual_confluence", ts=ref_ts, strength=3),
            PriceLevel(price=725.0, type="put_wall_major", source="manual_confluence", ts=ref_ts, strength=5, description="Put Wall Major"),
        ],
        g_flip=735.87,
        put_wall_major=730.0,
        call_wall_major=740.0,
    )

    # 5. Scenarios
    scenarios = [
        Scenario(
            id="A",
            name="Rebote técnico intradía",
            probability=None,
            probability_label="ligera ventaja",
            probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
            trigger=[
                "sostiene 7.350",
                "recupera 7.375 y luego 7.400",
                "QQQ sobre 660",
                "NDX sobre 27.050",
                "VIX bajo 27",
                "CRWV/IREN sostienen",
            ],
            invalidation="Pérdida de 7.325",
            targets=[7400.0, 7425.0, 7439.0, 7450.0, 7475.0],
            entry="Largo en el retest de 7.350–7.355 que aguante",
            stop="Bajo 7.325",
            size=ScenarioSize.MINIMO,
            notes="Parciales en 7.400 y 7.439. Cerrar antes del cierre: el riesgo del fin de semana es real",
        ),
        Scenario(
            id="B",
            name="Ruptura de 7.340",
            probability=None,
            probability_label="moderada",
            probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
            trigger=[
                "velas de 5 min cerrando bajo 7.340",
                "QQQ bajo 650",
                "NDX bajo 26.843",
                "VIX sobre 30",
            ],
            invalidation="Recuperación sostenida sobre 7.377",
            targets=[7327.0, 7300.0, 7273.0, 7250.0, 7200.0],
            entry="Corto en el retest fallido de 7.345–7.350",
            stop="Sobre 7.377",
            size=ScenarioSize.MINIMO,
            notes="Parciales en 7.300 y 7.250. La barrida de 7.000–7.100 es para las próximas 1–2 semanas, no para hoy",
        ),
        Scenario(
            id="C",
            name="Rango 7.340–7.400",
            probability=None,
            probability_label="baja",
            probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
            trigger=["Fallo en romper 7.340 a la baja o 7.400 al alza"],
            invalidation="Ruptura confirmada de 7.340 o 7.400",
            targets=[7400.0, 7340.0],
            entry="Fade solo en extremos comprobados",
            stop="Fuera del rango",
            size=ScenarioSize.MINIMO,
            notes="Latigazos fuertes con gamma corta. No hacer fade en medio del rango",
        ),
    ]

    # 6. Events
    events = [
        MacroEvent(
            ts=datetime(2026, 11, 6, 8, 30, tzinfo=timezone.utc),
            type=MacroEventType.MACRO,
            impact=MacroImpact.HIGH,
            name="Non-Farm Payrolls (NFP)",
            consensus="65K",
            previous="29K",
        ),
        MacroEvent(
            ts=datetime(2026, 11, 18, 16, 0, tzinfo=timezone.utc),
            type=MacroEventType.VIX_EXPIRY,
            impact=MacroImpact.HIGH,
            name="Vencimiento VIX",
        ),
        MacroEvent(
            ts=datetime(2026, 11, 20, 16, 0, tzinfo=timezone.utc),
            type=MacroEventType.OPEX,
            impact=MacroImpact.HIGH,
            name="OPEX Mensual",
        ),
    ]

    # 7. Master Level
    master = MasterLevel(
        zone_label="SPX 7.340–7.350 (Put Wall Major + soporte)",
        spx_zone="7.340–7.350",
        spy_equivalent="731,7–732,7",
        es_equivalent="~7.371–7.381",
        above_rules=["Sobre 7.375: 7.400 → 7.439"],
        below_rules=["Bajo 7.340: 7.300 → 7.250"],
    )

    return BriefingContext(
        report_id=REFERENCE_REPORT_ID,
        generated_at=ref_ts,
        session=SessionType.PREMARKET,
        data_health=health,
        regime=regime,
        bias=bias,
        instruments={"SPX": spx, "NDX": ndx, "QQQ": qqq, "SPY": spy},
        scenarios=scenarios,
        events=events,
        master_level=master,
        warnings=[],
    )
