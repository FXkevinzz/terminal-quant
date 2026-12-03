"""
Unit tests for GEX Levels V4 parser and data extraction.
"""

from pathlib import Path
from app.ingest.gex_levels_parser import parse_gex_levels_v4_line


def test_parse_real_gex_levels_sample():
    sample_path = Path("data/samples/gex_levels_sample_v4.txt")
    with open(sample_path, "r", encoding="utf-8") as f:
        line = f.read().strip()

    snapshot = parse_gex_levels_v4_line(line)

    assert snapshot.unit == "SPX"
    assert snapshot.version == 4
    assert snapshot.spot == 7353.73
    assert snapshot.call_wall == 7700.0
    assert snapshot.put_wall == 7000.0
    assert snapshot.zero_dex == 7496.16
    assert snapshot.net_gamma == -15716752915.5572
    assert snapshot.regime == "Negative_GEX"
    assert snapshot.iv_percentile == 24.73

    # Check frictions
    assert "F1" in snapshot.frictions
    assert snapshot.frictions["F1"] == (7350.0, "Medium")
    assert snapshot.frictions["F2"] == (7375.0, "Medium")
    assert snapshot.frictions["F3"] == (7355.0, "Low")

    # Check Value Areas
    assert snapshot.value_areas == [7000.0, 7700.0, 7600.0, 7500.0, 7650.0]

    # Check G-Flip calculation from gamma profile
    # Strike 7650 is negative (-67.9M) and 7700 is positive (+549.6M)
    g_flip = snapshot.calculate_g_flip()
    assert g_flip is not None
    assert 7650.0 < g_flip < 7700.0

    # Check PriceLevels conversion
    levels = snapshot.to_price_levels()
    assert len(levels) > 10
    types = {lvl.type for lvl in levels}
    assert "call_wall" in types
    assert "put_wall" in types
    assert "zero_dex" in types
    assert "g_flip" in types
