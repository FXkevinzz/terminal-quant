"""
Unit tests for manual CSV parser and confluence text parser.
"""

from datetime import datetime, timezone
from app.ingest.manual_csv_parser import parse_manual_csv, parse_confluence_text


def test_parse_valid_manual_csv():
    csv_text = """instrument,level,type,source,timestamp,strength,expiry,notes
SPX,7350,put_wall_major,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Put Wall Major
SPX,7500,call_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Call Wall
NDX,27050,call_wall_major,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Major Resistance
"""
    levels, errors = parse_manual_csv(csv_text)
    assert len(errors) == 0
    assert len(levels) == 3
    assert levels[0].price == 7350.0
    assert levels[0].type == "put_wall_major"
    assert levels[0].strength == 5


def test_parse_csv_invalid_instrument_and_duplicates():
    csv_text = """instrument,level,type,source,timestamp,strength,expiry,notes
INVALID,1000,call_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Bad Symbol
SPX,7350,put_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Level 1
SPX,7350,put_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Duplicate Level
"""
    levels, errors = parse_manual_csv(csv_text)
    assert len(levels) == 1
    assert len(errors) == 2
    assert any("not in whitelist" in err for err in errors)
    assert any("duplicate entry" in err for err in errors)


def test_parse_confluence_text():
    text = """
26400.00 "Soporte por Confluencia Máxima (5G: DEX/RHO/GEX/VEX/TEX)"
26000.00 "Soporte por Confluencia Máxima (7G: GEX/VEX/OI/TEX/DEX/RHO/VANNA)"
27050.00 "Call Wall / Major Wall"
761.00 "Max Pain"
25800.00 "Soporte Técnico"
"""
    ts = datetime(2026, 11, 6, 6, 0, 0, tzinfo=timezone.utc)
    levels = parse_confluence_text(text, default_instrument="NDX", ref_timestamp=ts)

    assert len(levels) == 5
    assert levels[0].price == 26400.0
    assert levels[0].greeks == ["DEX", "RHO", "GEX", "VEX", "TEX"]
    assert levels[0].strength == 3  # 5G -> strength 3
    assert levels[1].price == 26000.0
    assert levels[1].strength == 5  # 7G -> strength 5
    assert levels[2].type == "call_wall"
    assert levels[3].type == "max_pain"
