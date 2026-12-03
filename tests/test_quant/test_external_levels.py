import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

from app.ingest.gexlevels_app import ExternalLevels, parse_state, read_app_levels
from app.quant import premarket as pm
from app.quant.external_levels import convert, load_today, parse_text, save

NOW = datetime(2026, 12, 3, 14, 15, tzinfo=timezone.utc)


def _state(stamp="2026-12-03T14:05:00Z", gamma="short"):
    key = "api:/market-context/latest?symbol=ES&basis=signed_flow&extended=1"
    return {"cache": {key: {"at": 0, "value": {
        "display_levels": {"timestamp": stamp, "spot": 7364.0, "call_wall": 7400.0, "put_wall": 7300.0, "zero_dex": 7390.5},
        "regime": {"gamma": gamma, "label": "Short gamma"}}}}}


# ---------------------------------------------------------------- GEX Levels app cache

def test_parse_state_reads_walls_flip_and_regime():
    levels = parse_state(_state(), "ES")
    assert (levels.call_wall, levels.put_wall, levels.flip) == (7400.0, 7300.0, 7390.5)
    assert levels.regime == "negative" and levels.age_minutes(NOW) == 10
    assert parse_state(_state(), "NQ") is None


def test_read_app_levels_status(tmp_path):
    path = tmp_path / "state.json"
    assert read_app_levels("ES", NOW, path) == (None, "app no instalada")
    path.write_text(json.dumps(_state()), encoding="utf-8")
    levels, status = read_app_levels("ES", NOW, path)
    assert levels and status == "al día (10 min)"
    path.write_text(json.dumps(_state(stamp="2026-11-24T20:00:00Z")), encoding="utf-8")
    levels, status = read_app_levels("ES", NOW, path)
    assert levels is None and status.startswith("dato viejo")
    path.write_text("{no json", encoding="utf-8")
    assert read_app_levels("ES", NOW, path)[1].startswith("formato no reconocido")


# ---------------------------------------------------------------- pasted levels

PASTED = """SPY
spot 685,20
call wall 690
put wall: 680
flip 684.5
max pain 683

QQQ
spot 615.4
cw 620
basura sin número
"""


def test_parse_text_plain_blocks():
    blocks, skipped = parse_text(PASTED)
    spy, qqq = blocks
    assert (spy.unit, spy.spot, spy.call_wall, spy.put_wall, spy.flip) == ("SPY", 685.2, 690.0, 680.0, 684.5)
    assert spy.others == [(683.0, "max pain")]
    assert (qqq.unit, qqq.call_wall) == ("QQQ", 620.0)
    assert skipped == ["basura sin número"]


def test_parse_text_v4_line():
    line = "SPX|V=4|UNIT=SPX|TS=2026-12-01T14:30:02.160Z|STAMP=1|SPOT=7398.26|CW=7500|PW=7300|REGIME=Positive_GEX|EMS=40|GP=7300:-100_7400:200_7500:300"
    (block,), _ = parse_text(line)
    assert (block.unit, block.call_wall, block.put_wall, block.regime) == ("SPX", 7500.0, 7300.0, "positive")


def test_convert_scales_to_the_future_and_rounds_to_tick():
    (spy, _), _ = parse_text(PASTED)
    levels, note = convert(spy, 6880.0, NOW)
    factor = 6880.0 / 685.2
    assert levels.symbol == "ES" and levels.call_wall == round(690 * factor * 4) / 4
    assert levels.call_wall * 4 == int(levels.call_wall * 4)
    assert "SPY→ES" in note


def test_convert_needs_spot_and_price():
    blocks, _ = parse_text("QQQ\ncw 620\n")
    assert convert(blocks[0], 21000.0)[0] is None
    blocks, _ = parse_text(PASTED)
    levels, note = convert(blocks[0], None)
    assert levels is None and "ATAS" in note
    es_blocks, _ = parse_text("ES\ncall wall 7400\n")
    assert convert(es_blocks[0], None)[0].call_wall == 7400.0  # ES needs no conversion


def test_save_and_load_only_today(tmp_path):
    path = tmp_path / "levels.json"
    (spy, _), _ = parse_text(PASTED)
    levels, _ = convert(spy, 6880.0, NOW)
    save([levels], date(2026, 12, 3), path)
    loaded = load_today("ES", date(2026, 12, 3), path)
    assert loaded[0].call_wall == levels.call_wall and loaded[0].extra == levels.extra
    assert load_today("NQ", date(2026, 12, 3), path) == []
    assert load_today("ES", date(2026, 12, 4), path) == []


# ---------------------------------------------------------------- pre-market with extra sources

def test_premarket_shows_external_line_and_regime_mismatch():
    ctx = pm.SymbolContext(
        "ES", price=7364.0, exposure={"gamma_flip": 7388.3, "call_wall": 7400.0, "put_wall": 7300.0, "regime": "positive"},
        plan=SimpleNamespace(forecast_sigma_points=71.2, max_micro_held_session=1, stop_50=3.2, regime_percentile=71),
        external=[ExternalLevels("ES", "GEX Levels (app)", NOW, call_wall=7425.0, put_wall=7275.0, flip=7390.5, regime="negative")],
    )
    text = "\n".join(pm.symbol_block(ctx, SimpleNamespace(max_consecutive_losses=2)))
    assert "📡 GEXL: CW 7 425 · PW 7 275 · flip 7 390,50 · gamma −" in text
    assert "⚠ Régimen distinto al de ATAS" in text
    assert any(lv.label == "call wall GEXL" for lv in pm.key_levels(ctx))


def test_history_is_kept_and_same_source_replaced(tmp_path):
    from app.quant.external_levels import load_history

    path = tmp_path / "levels.json"
    path.write_text(json.dumps({"day": "2026-12-02", "levels": [
        {"symbol": "ES", "source": "niveles pegados SPY", "as_of": "2026-12-02T14:00:00+00:00", "call_wall": 7000.0}]}),
        encoding="utf-8")  # first format
    (spy, qqq), _ = parse_text(PASTED)
    first, _ = convert(spy, 6880.0, NOW)
    save([first], date(2026, 12, 3), path)
    second, _ = convert(spy, 6900.0, NOW)
    nq, _ = convert(qqq, 25000.0, NOW)
    save([second, nq], date(2026, 12, 3), path)
    history = load_history(path)
    assert sorted(history) == [date(2026, 12, 2), date(2026, 12, 3)]
    es = load_today("ES", date(2026, 12, 3), path)
    assert len(es) == 1 and es[0].call_wall == second.call_wall
    assert load_today("ES", date(2026, 12, 2), path)[0].call_wall == 7000.0
