from pathlib import Path

from app.ingest.text_briefing_parser import parse_text_briefing


def test_parser_extracts_levels_macro_and_explicit_master():
    text = """
    SPX ~7,161
    G-Flip ~7,250
    Call Wall 7,300
    Put Wall 7,100
    R: 7,185
    S: 7,145
    Cierre previo: 7,140
    Overnight High: 7,210
    ONL: 7,130
    VIX 18.4 (+0.6, +3.3%)
    MNQ basis: +24.3
    Expected move range: 7,100 - 7,250
    Nivel Maestro: 7,145
    """

    parsed = parse_text_briefing(text)

    spx = parsed.instruments["SPX"]
    assert spx.spot == 7161
    assert spx.g_flip == 7250
    assert spx.call_wall == 7300
    assert spx.put_wall == 7100
    assert 7185 in spx.resistances
    assert 7145 in spx.supports
    assert parsed.yesterday_close == 7140
    assert parsed.overnight_high == 7210
    assert parsed.overnight_low == 7130
    assert parsed.vix_level == 18.4
    assert parsed.vix_change.value == 3.3
    assert parsed.vix_change.unit == "percent"
    assert parsed.mnq_basis == 24.3
    assert parsed.expected_move_range.low == 7100
    assert parsed.expected_move_range.high == 7250
    assert parsed.explicit_master_level == 7145


def test_parser_supports_flip_alias_suffix_master_and_overnight_range():
    parsed = parse_text_briefing(
        """
        SPX ~7,161
        flip ~7,250
        Call Wall 7,300
        Put Wall 7,100
        Overnight Range: 7,130 – 7,210
        7,145 Nivel Clave
        """
    )

    assert parsed.instruments["SPX"].g_flip == 7250
    assert parsed.overnight_low == 7130
    assert parsed.overnight_high == 7210
    assert parsed.explicit_master_level == 7145


def test_parser_extracts_separate_vix_change_and_expected_move_high_low():
    parsed = parse_text_briefing(
        """
        SPX ~7,161
        VIX: 18.4
        VIX Change: +3.2%
        Expected Move High: 7,220
        Expected Move Low: 7,100
        """
    )

    assert parsed.vix_level == 18.4
    assert parsed.vix_change.value == 3.2
    assert parsed.vix_change.unit == "percent"
    assert parsed.expected_move_range.low == 7100
    assert parsed.expected_move_range.high == 7220


def test_parser_uses_gex_snapshot_levels_and_expected_move():
    line = Path("data/samples/gex_levels_sample_v4.txt").read_text(encoding="utf-8").strip()

    parsed = parse_text_briefing(line)
    spx = parsed.instruments["SPX"]

    assert spx.spot == 7353.73
    assert spx.call_wall == 7700
    assert spx.put_wall == 7000
    assert spx.g_flip == 7496.16
    assert spx.supports
    assert parsed.expected_move_range.low == 7239.17
    assert parsed.expected_move_range.high == 7468.29


def test_pipe_parser_uses_zdex_directly_instead_of_inferred_gamma_crossing():
    parsed = parse_text_briefing(
        "SPX|V=4|UNIT=SPX|TS=2026-11-24T14:00:00Z|"
        "SPOT=7549.94|CW=7700|PW=7500|ZDEX=7998.59|"
        "GP=7500:-10_7600:10"
    )

    spx = parsed.instruments["SPX"]
    assert spx.spot == 7549.94
    assert spx.call_wall == 7700
    assert spx.put_wall == 7500
    assert spx.g_flip == 7998.59
    assert 7550 not in spx.resistances
    assert 7550 not in spx.supports


def test_parser_does_not_infer_missing_facts_and_rejects_bad_instrument():
    parsed = parse_text_briefing("Spot: 7,161\nVIX 18.4")
    assert parsed.instruments["SPX"].spot == 7161
    assert parsed.instruments["SPX"].g_flip is None
    assert parsed.instruments["SPX"].call_wall is None
    assert parsed.overnight_high is None

    try:
        parse_text_briefing("SPX ~7,161", default_instrument="ES")
    except ValueError as exc:
        assert "no soportado" in str(exc)
    else:
        raise AssertionError("Unsupported instruments should be rejected.")
