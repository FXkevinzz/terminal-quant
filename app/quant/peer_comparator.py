"""
Peer Comparator Engine:
Compares the Quantitative Options Terminal outputs (BriefingContext) against
external discretionary or professional analyses (e.g. SpotGamma, senior mentor notes,
institutional desks) to compute objective confluence scores and isolate discrepancies.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Dict, Any

from app.briefing.schemas import BriefingContext


@dataclass
class SharedLevel:
    price: float
    instrument: str
    terminal_type: str
    trader_context: str


@dataclass
class PeerComparisonResult:
    session_date: str
    report_id: str
    senior_trader_name: str
    confluence_score: float         # 0 - 100%
    terminal_bias: str
    senior_bias: str
    bias_aligned: bool
    shared_levels: List[Dict[str, Any]]
    unmatched_senior_levels: List[float]
    divergences: List[str]
    agreements: List[str]
    synthesis_verdict: str

    def to_db_dict(self) -> Dict[str, Any]:
        return {
            "session_date": self.session_date,
            "report_id": self.report_id,
            "senior_trader_name": self.senior_trader_name,
            "senior_bias": self.senior_bias,
            "confluence_score": self.confluence_score,
            "shared_levels": json.dumps(self.shared_levels),
            "divergences": json.dumps(self.divergences),
        }


def extract_numbers(text: str) -> List[float]:
    """Extracts price numbers with 3 to 5 digits (e.g., 7350, 7.350, 27050, 655)."""
    raw_tokens = re.findall(r"\b(\d{1,2}(?:\.\d{3})*(?:,\d+)?|\d{3,5}(?:\.\d+)?)\b", text)
    nums = []
    for tok in raw_tokens:
        clean = tok.replace(".", "").replace(",", ".")
        try:
            val = float(clean)
            if 600.0 <= val <= 35000.0:  # Sensible index prices (QQQ 600.. NDX 30000)
                nums.append(val)
        except ValueError:
            continue
    return sorted(list(set(nums)))


def detect_senior_bias(text: str) -> str:
    """Heuristic classification of senior trader sentiment."""
    t = text.lower()
    bull_words = ["alcista", "rebote", "long", "largo", "subida", "recuperar", "comprar", "rally"]
    bear_words = ["bajista", "caída", "desplome", "short", "corto", "presión", "vender", "ruptura"]
    neutral_words = ["rango", "lateral", "cautela", "esperar", "neutral", "mixto"]

    bull_count = sum(1 for w in bull_words if w in t)
    bear_count = sum(1 for w in bear_words if w in t)
    neutral_count = sum(1 for w in neutral_words if w in t)

    if bull_count > bear_count and bull_count > neutral_count:
        return "alcista"
    elif bear_count > bull_count and bear_count > neutral_count:
        return "bajista"
    elif neutral_count > 0 or bull_count == bear_count:
        return "neutral / cautela"
    return "neutral"


def compare_terminal_vs_senior(
    ctx: BriefingContext,
    senior_text: str,
    senior_name: str = "Senior Trader / SpotGamma",
) -> PeerComparisonResult:
    """
    Compares the terminal's quantitative outputs against senior trader commentary.
    """
    senior_bias = detect_senior_bias(senior_text)
    terminal_bias = ctx.bias.label.value.lower() if ctx.bias else "neutral"

    bias_aligned = (
        ("alcista" in senior_bias and "alcista" in terminal_bias)
        or ("bajista" in senior_bias and "bajista" in terminal_bias)
        or ("neutral" in senior_bias and "neutral" in terminal_bias)
    )

    # Collect all terminal levels
    terminal_levels: Dict[float, Dict[str, str]] = {}
    for sym, inst in ctx.instruments.items():
        if inst.spot:
            terminal_levels[inst.spot] = {
                "instrument": sym,
                "type": "spot",
                "description": "Spot Actual",
            }
        if inst.g_flip:
            terminal_levels[inst.g_flip] = {
                "instrument": sym,
                "type": "g_flip",
                "description": "Gamma Flip (0G)",
            }
        all_inst_levels = inst.supports + inst.resistances
        for lvl in all_inst_levels:
            terminal_levels[lvl.price] = {
                "instrument": sym,
                "type": lvl.type,
                "description": lvl.description or lvl.type,
            }

    # Extract numbers mentioned by senior trader
    senior_nums = extract_numbers(senior_text)
    shared_levels = []
    unmatched_senior = []

    for s_num in senior_nums:
        # Match within tolerance ±5 points
        matched = False
        for t_price, meta in terminal_levels.items():
            if abs(t_price - s_num) <= 5.0:
                shared_levels.append({
                    "price": s_num,
                    "terminal_price": t_price,
                    "instrument": meta["instrument"],
                    "terminal_type": meta["type"],
                    "description": meta["description"],
                })
                matched = True
                break
        if not matched:
            unmatched_senior.append(s_num)

    agreements = []
    divergences = []

    # Agreement analysis
    if shared_levels:
        lvl_names = [f"{sl['instrument']} {sl['price']:.0f} ({sl['description']})" for sl in shared_levels[:4]]
        agreements.append(f"Confluencia de niveles clave en: {', '.join(lvl_names)}.")

    if bias_aligned:
        agreements.append(f"Alineación en sesgo direccional: ambos ven mercado '{senior_bias}'.")
    else:
        divergences.append(
            f"Divergencia de sesgo: La terminal marca '{terminal_bias.upper()}' (Score {ctx.bias.score:+d}), "
            f"mientras el análisis del trader sugiere '{senior_bias.upper()}'."
        )

    # Risk flag analysis
    flags = ctx.bias.flags if ctx.bias else []
    if "weekend_risk" in flags and not any(w in senior_text.lower() for w in ["fin de semana", "weekend", "lunes"]):
        divergences.append("La terminal alerta sobre 'weekend_risk' (riesgo de fin de semana), no enfatizado por el analista.")

    if "size_minimo" in flags:
        agreements.append("Régimen de gamma negativa detectado: se impone prudencia de sizing (0.25R).")

    # Score calculation
    level_score = min(50.0, len(shared_levels) * 15.0)  # up to 50 pts
    bias_score = 30.0 if bias_aligned else 15.0
    risk_score = 20.0 if not divergences or len(divergences) <= 1 else 10.0
    total_confluence = round(min(100.0, level_score + bias_score + risk_score), 1)

    # Synthesis verdict
    if total_confluence >= 75.0:
        verdict = "ALTA CONFLUENCIA INSTITUCIONAL: El modelo matemático valida la tesis del trader senior."
    elif total_confluence >= 50.0:
        verdict = "CONFLUENCIA MODERADA: Coincidencia en niveles clave, pero con matices en sesgo o gestión de riesgo."
    else:
        verdict = "DIVERGENCIA ELEVADA: La terminal y el analista difieren significativamente. Priorizar disciplina de niveles."

    return PeerComparisonResult(
        session_date=ctx.generated_at.strftime("%Y-%m-%d"),
        report_id=ctx.report_id,
        senior_trader_name=senior_name,
        confluence_score=total_confluence,
        terminal_bias=terminal_bias.upper(),
        senior_bias=senior_bias.upper(),
        bias_aligned=bias_aligned,
        shared_levels=shared_levels,
        unmatched_senior_levels=unmatched_senior,
        divergences=divergences,
        agreements=agreements,
        synthesis_verdict=verdict,
    )
