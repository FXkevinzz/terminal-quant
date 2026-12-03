"""
Read-only Quant Chat Tool Calling Engine.
The Chatbot DOES NOT compute numbers in its head or hallucinate.
It strictly queries the quantitative engine via deterministic tools.
"""

import re
from typing import Any, Dict, Optional
from app.api.what_if import WhatIfRequest, simulate_what_if
from app.briefing.formatters import format_es_number
from app.briefing.schemas import BriefingContext


class QuantChatEngine:
    def __init__(self, ctx: BriefingContext):
        self.ctx = ctx

    def tool_get_levels(self, symbol: str) -> Dict[str, Any]:
        """
        Tool: Queries exact price levels for a symbol.
        """
        inst = self.ctx.instruments.get(symbol.upper())
        if not inst:
            return {"error": f"Instrumento '{symbol}' no encontrado en el contexto actual."}

        res = [f"{format_es_number(lvl.price)} ({lvl.description or lvl.type})" for lvl in inst.resistances]
        sup = [f"{format_es_number(lvl.price)} ({lvl.description or lvl.type})" for lvl in inst.supports]
        return {
            "symbol": inst.symbol,
            "spot": format_es_number(inst.spot),
            "g_flip": format_es_number(inst.g_flip) if inst.g_flip else "No disponible",
            "call_wall": format_es_number(inst.call_wall_major) if inst.call_wall_major else "No disponible",
            "put_wall": format_es_number(inst.put_wall_major) if inst.put_wall_major else "No disponible",
            "resistances": res,
            "supports": sup,
        }

    def tool_get_regime_and_bias(self) -> Dict[str, Any]:
        """
        Tool: Queries current market regime and bias factors.
        """
        return {
            "gamma_regime": self.ctx.regime.gamma_regime.value,
            "vix": format_es_number(self.ctx.regime.vix, 2),
            "vix_term_structure": self.ctx.regime.vix_term_structure.value if self.ctx.regime.vix_term_structure else "Desconocido",
            "bias_score": self.ctx.bias.score,
            "bias_label": self.ctx.bias.label.value,
            "bias_confidence": f"{self.ctx.bias.confidence}%",
            "active_flags": self.ctx.bias.flags,
            "factors": [
                f"{f.name}: {f.value} (peso: {f.weight}%, contrib: {f.contribution:+0.1f})"
                for f in self.ctx.bias.factors
            ],
        }

    def tool_simulate_what_if(
        self,
        spot: Optional[float] = None,
        vix: Optional[float] = None,
        basis: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Tool: Runs What-If simulation through the quantitative engine.
        """
        req = WhatIfRequest(spot=spot, vix=vix, basis=basis)
        res = simulate_what_if(self.ctx, req)
        return {
            "simulated_spot": format_es_number(res.simulated_spot),
            "simulated_vix": format_es_number(res.simulated_vix, 2),
            "new_implied_move_low": format_es_number(res.implied_move["low"]),
            "new_implied_move_high": format_es_number(res.implied_move["high"]),
            "term_structure": res.term_structure,
            "new_bias_score": res.bias_score,
            "new_bias_label": res.bias_label,
            "active_flags": res.active_flags,
            "recommended_size": res.recommended_size,
            "is_no_trade": res.is_no_trade,
            "summary_impact": res.summary_impact,
        }

    def tool_explain_risk_flags(self) -> Dict[str, Any]:
        """
        Tool: Explains currently active risk flags.
        """
        flags = self.ctx.bias.flags
        explanations = {
            "size_minimo": "VIX elevado y gamma corta aumentan la volatilidad realizada -> Sizing mínimo (0.25R).",
            "no_overnight": "Riesgo de fin de semana o evento de alto impacto -> Cerrar posiciones intradiarias antes del cierre.",
            "no_fade": "El spot cotiza a menos de 0.5 sigma del G-Flip -> Evitar operar contra tendencia en medio del rango.",
            "weekend_risk": "Cierre de viernes o previo a feriado -> Prohibido swing abierto al lunes.",
            "data_stale": "Fuentes con retraso crítico -> Precaución máxima.",
            "no_trade": "Régimen caótico o datos degradados -> Estado de abstención operativa.",
        }
        return {f: explanations.get(f, "Flag activo de gestión de riesgo.") for f in flags}

    def process_query(self, query: str) -> str:
        """
        Inspects user natural language question, calls the appropriate deterministic tool,
        and builds a strictly grounded response.
        """
        q = query.lower()

        # Check for What-If scenario query: e.g. "qué pasa si el vix cierra sobre 30", "si vix sube a 30"
        vix_match = re.search(r"vix\s*(?:sobre|en|sube a|a|=|>)?\s*([0-9]+(?:\.[0-9]+)?)", q)
        spot_match = re.search(r"(?:spot|spx)\s*(?:en|sube a|cae a|a|=|>)?\s*([0-9]{4}(?:\.[0-9]+)?)", q)

        if ("si el vix" in q) or ("si sube el vix" in q) or ("vix" in q and vix_match is not None):
            target_vix = float(vix_match.group(1)) if vix_match else 30.0
            target_spot = float(spot_match.group(1)) if spot_match else None
            sim = self.tool_simulate_what_if(spot=target_spot, vix=target_vix)

            lines = [
                f"🤖 **Simulación What-If (Motor Cuantitativo):**",
                f"Si el **VIX se sitúa en {sim['simulated_vix']}**:",
                f"- **Rango Implícito:** Se ensancha a `{sim['new_implied_move_low']} – {sim['new_implied_move_high']}`.",
                f"- **Estructura a Plazo:** {sim['term_structure'].upper()}.",
                f"- **Nuevo Sesgo:** {sim['new_bias_label'].upper()} (Score: {sim['new_bias_score']:+d} pts).",
                f"- **Flags de Riesgo:** `{'`, `'.join(sim['active_flags'])}`.",
                f"- **Regla de Sizing:** **{sim['recommended_size'].upper()}**.",
            ]
            if sim["is_no_trade"]:
                lines.append("⚠️ **ALERTA:** Se activaría el estado **NO OPERAR**.")
            return "\n".join(lines)

        # Query levels
        if "nivel" in q or "soporte" in q or "resistencia" in q or "wall" in q or "g-flip" in q:
            sym = "NDX" if "ndx" in q else "QQQ" if "qqq" in q else "SPY" if "spy" in q else "SPX"
            data = self.tool_get_levels(sym)
            if "error" in data:
                return f"❌ {data['error']}"

            lines = [
                f"📊 **Niveles Calculados para {data['symbol']} (Spot: {data['spot']}):**",
                f"- **G-Flip:** {data['g_flip']} | **Call Wall:** {data['call_wall']} | **Put Wall:** {data['put_wall']}",
                f"- **Resistencias:** {' · '.join(data['resistances'][:4])}",
                f"- **Soportes:** {' · '.join(data['supports'][:4])}",
            ]
            return "\n".join(lines)

        # Query flags / sizing
        if "flag" in q or "riesgo" in q or "size" in q or "tamaño" in q:
            data = self.tool_explain_risk_flags()
            lines = ["🛡️ **Flags de Riesgo Activos y Gestión de Capital:**"]
            for f, exp in data.items():
                lines.append(f"- **`{f}`:** {exp}")
            return "\n".join(lines)

        # Default: Summary of regime and bias
        status = self.tool_get_regime_and_bias()
        return (
            f"ℹ️ **Estado Actual del Motor:**\n"
            f"- **Régimen:** Gamma {status['gamma_regime'].upper()} | VIX {status['vix']} ({status['vix_term_structure']})\n"
            f"- **Sesgo:** {status['bias_label'].upper()} (Score: {status['bias_score']:+d} | Confianza: {status['bias_confidence']})\n"
            f"- **Flags Activos:** `{'`, `'.join(status['active_flags'])}`"
        )
