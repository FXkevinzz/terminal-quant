from datetime import datetime, timezone

from app.quant.chain_summary import ChainSnapshot, build_chain_summary, build_oi_report
from app.quant.source_contrast import SourceContrastEngine
from tests.test_api_options import _quotes

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


def test_source_contrast_engine_on_the_same_chain():
    snap = ChainSnapshot("ES", 7400.0, NOW, _quotes(now=NOW), "ESZ6")
    result = SourceContrastEngine().compare_sources(build_chain_summary(snap), build_oi_report(snap))
    names = [r.level_name for r in result.rows]
    assert names == ["Call Wall", "Major Wall", "Put Wall", "Max Pain", "G-Flip"]
    for row in result.rows:
        assert row.cadena_dia.status in ("green", "amber", "red", "neutral")
        assert row.cme_es.status in ("green", "amber", "red", "neutral")
    # The OI column is in the same points as the chain (no basis applied).
    call_row = result.rows[0]
    assert call_row.cme_es.value == 7500.0
    assert "Basis teórico" in result.basis_note and "mismos puntos" in result.legend


def test_missing_sources_are_neutral_not_invented():
    result = SourceContrastEngine().compare_sources(object(), object())
    assert all(row.cadena_dia.value is None and row.cme_es.value is None for row in result.rows)
    assert all(row.cme_es.status == "neutral" for row in result.rows)
