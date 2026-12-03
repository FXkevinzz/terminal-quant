"""
Script to generate and export sample briefings for Friday 2026-11-06 (Full & Compact).
"""

from pathlib import Path
import sys
sys.path.insert(0, ".")

from app.briefing.generator import BriefingGenerator
from app.briefing.reference_context import get_golden_briefing_context_20261106


def main():
    ctx = get_golden_briefing_context_20261106()
    generator = BriefingGenerator()

    # Grounded narrative derived directly from the user's golden sample
    golden_narrative = {
        "context": (
            "→ Ayer el SPX se desplomó de 7.688 a 7.350 (-4,4%). El escenario B se dio con violencia.\n"
            "→ El VIX saltó a 27 (+70%), en percentil histórico 99,9% desde 1990 (N=8782). Venta correlacionada: no hubo refugio.\n"
            "→ Fue el mayor día de ventas minoristas desde el Covid.\n"
            "→ Agenda: NFP publicado a las 8:30 ET · Vencimiento VIX 18 nov · OPEX 20 nov."
        ),
        "key_points": (
            "→ El SPX está en ~7.366: bajo el G-Flip 7.439, justo encima del Put Wall Major 7.350.\n"
            "→ Rango implícito del día (1,0σ): 7.327 – 7.405.\n"
            "→ Riesgo de fin de semana: si hoy cierra débil, el lunes puede ser de alta volatilidad."
        ),
        "alerts": [
            "ojito con el nasdaq",
            "Cerrar posiciones intradiarias antes del cierre: riesgo fin de semana activo.",
        ],
    }

    result = generator.generate(ctx, mock_llm_narrative=golden_narrative)

    out_full = Path("data/samples/rendered_full_briefing_20261106.md")
    out_compact = Path("data/samples/rendered_compact_briefing_20261106.md")

    out_full.write_text(result["full_markdown"], encoding="utf-8")
    out_compact.write_text(result["compact_markdown"], encoding="utf-8")

    print(f"Status: {result['status']}")
    print(f"Violations: {result['violations']}")
    print(f"Exported full briefing to {out_full.resolve()}")
    print(f"Exported compact briefing to {out_compact.resolve()}")


if __name__ == "__main__":
    main()
