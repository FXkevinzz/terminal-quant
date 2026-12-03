"""
Tests for BriefingGenerator (Deterministic Jinja2 rendering, Compact mode, SQLite persistence).
"""

from app.briefing.generator import BriefingGenerator
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_render_pure_deterministic_full_and_compact():
    ctx = get_golden_briefing_context_20261106()
    generator = BriefingGenerator()

    result = generator.generate(ctx, use_llm=False)

    assert result["report_id"] == "BRF-20261106-PRE-001"
    assert result["status"] == "draft"
    assert len(result["violations"]) == 0

    full_md = result["full_markdown"]
    compact_md = result["compact_markdown"]

    # Verify all 10 sections exist in full markdown
    assert "## 1. HEADER / METADATA" in full_md
    assert "## 2. RESUMEN EJECUTIVO" in full_md
    assert "## 3. CONTEXTO" in full_md
    assert "## 4. LA CLAVE DEL DÍA" in full_md
    assert "## 5. NIVELES POR INSTRUMENTO" in full_md
    assert "## 6. ESCENARIOS" in full_md
    assert "## 7. SESGO Y RIESGO" in full_md
    assert "## 8. BLOQUE MNQ/MES" in full_md
    assert "## 9. NIVEL MAESTRO" in full_md
    assert "## 10. ALERTAS + CHECKLIST + ANEXO" in full_md

    # Verify exact price levels are formatted in Spanish (e.g. 7.366, 7.350, 27.050)
    assert "7.366" in full_md
    assert "7.350" in full_md
    assert "27.050" in full_md
    assert "7.439" in full_md  # G-Flip

    # Verify Compact Mode structure
    assert "⚡ Resumen Ejecutivo" in compact_md
    assert "🎯 Nivel Maestro" in compact_md
    assert "📋 Escenarios Operativos" in compact_md
    assert "Desplegar Anexo Completo" in compact_md


def test_generator_catches_hallucination_and_falls_back():
    ctx = get_golden_briefing_context_20261106()
    generator = BriefingGenerator()

    # Supply mock narrative with an invented level (7.999 is NOT in context)
    bad_narrative = {
        "context": "El mercado alcanzará 7.999 sin duda alguna.",
        "key_points": "Atentos a 7.999.",
    }

    result = generator.generate(ctx, mock_llm_narrative=bad_narrative)

    assert result["status"] == "failed_validation"
    assert len(result["violations"]) > 0
    assert any("7999" in v for v in result["violations"])

    # Full markdown must still render deterministically without the hallucination
    assert "7.999" not in result["full_markdown"]
