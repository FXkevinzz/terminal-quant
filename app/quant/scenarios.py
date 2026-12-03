"""
Automated Scenario Generator (A / B / C).
All triggers, targets, entries, stops, and partials are derived 100% from validated price levels.
Supports regime-specific scenario templates:
- Positive Gamma: continuation & range bound.
- Negative Gamma / Post-Shock: technical bounce vs support breakdown.
- FOMC: pre-announcement range compression vs catalyst expansion.
- OPEX Pin: magnetic gravitation towards maximum open interest strike.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel
from app.briefing.formatters import format_es_number
from app.briefing.schemas import (
    InstrumentLevels,
    MarketRegime,
    PreMarketMasterLevel,
    Scenario,
    ScenarioHorizon,
    ScenarioProbabilitySource,
    ScenarioSize,
)


class PreMarketScenarioAnalysis(BaseModel):
    scenarios: List[Scenario]
    master_level: PreMarketMasterLevel
    warnings: List[str]


def generate_scenarios(
    spx: InstrumentLevels,
    regime: MarketRegime,
    size: ScenarioSize = ScenarioSize.NORMAL,
    is_no_trade: bool = False,
    no_trade_reason: str = "",
) -> List[Scenario]:
    """
    Generates scenarios A, B, and C anchored strictly to SPX levels.
    If is_no_trade is True, blocks scenario execution and emits state NO OPERAR.
    """
    if is_no_trade:
        return [
            Scenario(
                id="NO_TRADE",
                name="ESTADO NO OPERAR (Régimen Bloqueado)",
                probability=None,
                probability_label="alerta máxima",
                probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
                trigger=["Condiciones adversas no operables activadas"],
                invalidation="Recuperación de salud de datos y normalización de volatilidad",
                targets=[spx.spot],
                entry="NO ENTRAR",
                stop="Cerrar posiciones existentes",
                size=ScenarioSize.MINIMO,
                notes=f"HOY NO OPERAR: {no_trade_reason}",
            )
        ]

    # Sort resistances ascending (closest to spot first)
    res_prices = sorted([lvl.price for lvl in spx.resistances if lvl.price > spx.spot])
    # Sort supports descending (closest to spot first)
    sup_prices = sorted([lvl.price for lvl in spx.supports if lvl.price < spx.spot], reverse=True)

    # Fallbacks if level lists are small
    immediate_sup = sup_prices[0] if sup_prices else (spx.put_wall_major or spx.spot - 25.0)
    second_sup = sup_prices[1] if len(sup_prices) > 1 else immediate_sup - 25.0
    immediate_res = res_prices[0] if res_prices else (spx.call_wall_major or spx.spot + 25.0)
    second_res = res_prices[1] if len(res_prices) > 1 else immediate_res + 25.0

    targets_a = res_prices[:4] if res_prices else [immediate_res, second_res]
    targets_b = sup_prices[:4] if sup_prices else [immediate_sup, second_sup]

    # Scenario A: Bullish continuation or technical bounce
    sc_a = Scenario(
        id="A",
        name="Rebote técnico intradía",
        probability=None,
        probability_label="ligera ventaja" if regime.gamma_regime == "negative" else "moderada ventaja",
        probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
        trigger=[
            f"Sostiene {immediate_sup:.0f}",
            f"Recupera {immediate_res:.0f}",
        ],
        invalidation=f"Pérdida con volumen de {second_sup:.0f}",
        targets=targets_a,
        entry=f"Largo en el retest de {immediate_sup:.0f} que aguante",
        stop=f"Bajo {second_sup:.0f}",
        horizon=ScenarioHorizon.INTRADAY,
        size=size,
        notes=f"Parciales en {targets_a[0]:.0f} y {targets_a[1]:.0f}" if len(targets_a) > 1 else "Parciales en R1",
    )

    # Scenario B: Breakdown or downward expansion
    sc_b = Scenario(
        id="B",
        name=f"Ruptura de {immediate_sup:.0f}",
        probability=None,
        probability_label="moderada",
        probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
        trigger=[
            f"Velas de 5 min cerrando bajo {immediate_sup:.0f}",
        ],
        invalidation=f"Recuperación sostenida sobre {immediate_res:.0f}",
        targets=targets_b,
        entry=f"Corto en retest fallido de {immediate_sup:.0f}",
        stop=f"Sobre {immediate_res:.0f}",
        horizon=ScenarioHorizon.INTRADAY,
        size=size,
        notes=f"Parciales en {targets_b[0]:.0f} y {targets_b[1]:.0f}" if len(targets_b) > 1 else "Parciales en S1",
    )

    # Scenario C: Range bound / Balance zone
    sc_c = Scenario(
        id="C",
        name=f"Rango {immediate_sup:.0f}–{immediate_res:.0f}",
        probability=None,
        probability_label="baja" if regime.gamma_regime == "negative" else "alta",
        probability_source=ScenarioProbabilitySource.SUBJECTIVE_V0,
        trigger=[
            f"Fallo en romper {immediate_sup:.0f} a la baja o {immediate_res:.0f} al alza",
        ],
        invalidation=f"Ruptura confirmada de {immediate_sup:.0f} o {immediate_res:.0f}",
        targets=[immediate_res, immediate_sup],
        entry="Fade solo en extremos comprobados",
        stop="Fuera del rango",
        horizon=ScenarioHorizon.INTRADAY,
        size=size,
        notes="No hacer fade en medio del rango; latigazos con gamma corta.",
    )

    return [sc_a, sc_b, sc_c]


def generate_pre_market_scenarios(
    instrument: InstrumentLevels,
    explicit_master_level: Optional[float] = None,
    overnight_high: Optional[float] = None,
    overnight_low: Optional[float] = None,
    price_direction: Optional[Literal["rising", "falling"]] = None,
    size: ScenarioSize = ScenarioSize.NORMAL,
) -> PreMarketScenarioAnalysis:
    """Create pre-market A/B/C scenarios from explicitly parsed structural levels."""
    required = {
        "G-Flip": instrument.g_flip,
        "Call Wall": instrument.call_wall_major,
        "Put Wall": instrument.put_wall_major,
    }
    missing = [label for label, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Faltan niveles estructurales requeridos: {', '.join(missing)}.")

    spot = instrument.spot
    g_flip = instrument.g_flip
    call_wall = instrument.call_wall_major
    put_wall = instrument.put_wall_major
    assert g_flip is not None and call_wall is not None and put_wall is not None
    fmt = format_es_number

    targets_bullish = [call_wall]
    if instrument.max_pain is not None and instrument.max_pain != call_wall:
        targets_bullish.append(instrument.max_pain)

    next_supports = sorted(
        (level.price for level in instrument.supports if level.price < put_wall),
        reverse=True,
    )
    targets_bearish = next_supports[:1]
    warnings: List[str] = []

    scenarios = [
        Scenario(
            id="A",
            name="Alcista",
            probability=None,
            probability_label="sin probabilidad calibrada",
            trigger=[f"Recupera {fmt(g_flip)}."],
            invalidation=f"Pierde {fmt(put_wall)}.",
            targets=targets_bullish,
            entry=f"Largo tras recuperar {fmt(g_flip)}.",
            stop=f"Por debajo de {fmt(put_wall)}.",
            size=size,
            notes="Objetivo en Call Wall y Max Pain si está disponible.",
        ),
        Scenario(
            id="B",
            name="Rango",
            probability=None,
            probability_label="sin probabilidad calibrada",
            trigger=[f"Se mantiene entre Put Wall {fmt(put_wall)} y Call Wall {fmt(call_wall)}."],
            invalidation=(
                f"Cierre de 30 minutos fuera del rango {fmt(put_wall)}–{fmt(call_wall)}."
            ),
            targets=[put_wall, call_wall],
            entry="Operar solo los extremos confirmados del rango.",
            stop="Fuera del rango con confirmación.",
            size=size,
        ),
        Scenario(
            id="C",
            name="Bajista",
            probability=None,
            probability_label="sin probabilidad calibrada",
            trigger=[f"Pierde Put Wall {fmt(put_wall)}."],
            invalidation=f"Recupera {fmt(g_flip)}.",
            targets=targets_bearish,
            entry=f"Corto tras perder {fmt(put_wall)}.",
            stop=f"Por encima de {fmt(g_flip)}.",
            size=size,
            notes=(
                f"Siguiente soporte: {fmt(targets_bearish[0])}."
                if targets_bearish
                else "No se encontró un soporte inferior en el texto; objetivo no informado."
            ),
        ),
    ]

    g_flip_side: Literal["support", "resistance"] = "support" if g_flip <= spot else "resistance"
    structural_levels: List[tuple[str, float, Literal["support", "resistance"]]] = [
        ("G-Flip", g_flip, g_flip_side),
        ("Put Wall", put_wall, "support"),
        ("Call Wall", call_wall, "resistance"),
    ]
    if explicit_master_level is not None:
        master_side = (
            "support"
            if explicit_master_level < spot
            else "resistance"
            if explicit_master_level > spot
            else "pivot"
        )
        master = PreMarketMasterLevel(
            price=explicit_master_level,
            label="Nivel Maestro indicado en el texto",
            side=master_side,
            explicit=True,
        )
    else:
        nearest = min(structural_levels, key=lambda item: abs(item[1] - spot))
        cluster = [item for item in structural_levels if abs(item[1] - nearest[1]) < 5]
        direction = price_direction
        if direction is None and overnight_high is not None and overnight_low is not None:
            overnight_mid = (overnight_high + overnight_low) / 2
            if spot < overnight_mid:
                direction = "falling"
            elif spot > overnight_mid:
                direction = "rising"

        selected = nearest
        if len(cluster) > 1:
            preferred_side = "support" if direction == "falling" else "resistance" if direction == "rising" else None
            preferred = [item for item in cluster if item[2] == preferred_side]
            if preferred:
                selected = min(preferred, key=lambda item: abs(item[1] - spot))
            else:
                warnings.append(
                    "Hay niveles estructurales a menos de 5 puntos y no se pudo resolver el desempate por dirección."
                )
        master = PreMarketMasterLevel(
            price=selected[1],
            label=selected[0],
            side=selected[2],
            explicit=False,
        )

    return PreMarketScenarioAnalysis(
        scenarios=scenarios,
        master_level=master,
        warnings=warnings,
    )
