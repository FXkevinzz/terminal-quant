from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np

from app.ingest.atas_live_provider import parse_unfinished_auctions, parse_vwap_bands, parse_xray_iv
from app.quant import day_narrative as dn
from app.quant import premarket as pm
from app.quant.vwap_hvn import CHART_SETTINGS, H9_SETTINGS, hvn_clusters
from scripts.send_narrative import should_send

NY = ZoneInfo("America/New_York")


def ny(h, m, day=3):
    return datetime(2026, 12, day, h, m, tzinfo=NY)


# ---------------------------------------------------------------- provider parsers

def test_parse_vwap_bands_takes_last_row():
    payload = {"columns": ["time", "VWAP|TWAP", "Upper Deviation 1", "Lower Deviation 1", "Upper Deviation 2", "Lower Deviation 2"],
               "bars": [["2026-12-03T17:36:00", 7384.0, 7410.0, 7358.0, 7436.0, 7332.0],
                        ["2026-12-03T17:37:00", 7384.2, 7410.3, 7358.2, 7436.3, 7332.1]]}
    bands = parse_vwap_bands(payload)
    assert bands["vwap"] == 7384.2 and bands["upper_2"] == 7436.3 and bands["lower_1"] == 7358.2


def test_parse_unfinished_auctions_keeps_untouched():
    payload = {"levelsTillTouch": [
        {"price": 7349.0, "fromTime": "2026-12-03T13:45:00", "isTouched": False},
        {"price": 7422.5, "fromTime": "2026-12-03T17:36:00", "isTouched": True}]}
    assert [lv["price"] for lv in parse_unfinished_auctions(payload)] == [7349.0]


def test_parse_xray_iv():
    payload = {"columns": ["time", "Options X-Ray: Implied Volatility"], "bars": [["2026-12-03T07:15:00", 15.97], ["2026-12-03T07:20:00", 15.56]]}
    assert parse_xray_iv(payload) == 15.56


# ---------------------------------------------------------------- HVN settings

def test_chart_settings_are_stricter_than_h9():
    prices = 7400 + 0.25 * np.arange(40)
    volume = np.zeros(40)
    volume[10:22] = 100.0  # 12 ticks wide, 1200 contracts
    assert hvn_clusters(prices, volume, 0.25, H9_SETTINGS)  # wide enough for 5 ticks
    assert not hvn_clusters(prices, volume, 0.25, CHART_SETTINGS["ES"])  # under 1500 contracts


# ---------------------------------------------------------------- premarket

def _ctx():
    return pm.SymbolContext(
        "ES", price=7364.0,
        prior=pm.PriorSession(ny(0, 0, 2).date(), 7438.25, 7393.0, 7414.0),
        overnight_high=7424.75, overnight_low=7315.5,
        exposure={"gamma_flip": 7388.3, "call_wall": 7400.0, "put_wall": 7300.0, "regime": "negative",
                  "regime_confidence": "robust", "expected_move_session": 41.9},
        vwap=7392.0, unfinished=[7349.0],
        plan=SimpleNamespace(forecast_sigma_points=71.2, max_micro_held_session=1, stop_50=3.2, regime_percentile=71),
    )


def test_key_levels_merge_close_levels_and_keep_first_label():
    levels = pm.key_levels(_ctx())
    labels = {lv.label for lv in levels}
    assert "VWAP" not in labels  # 7392 is within 2 pts of the prior low (7393), which comes first
    assert [lv.price for lv in levels] == sorted(lv.price for lv in levels)


def test_scenarios_below_flip():
    ctx = _ctx()
    levels = pm.key_levels(ctx)
    bull, bear = pm.scenarios(levels, ctx.price, ctx.exposure["gamma_flip"])
    assert bull[0].label == "flip" and [lv.price for lv in bull[1]] == [7393.0, 7400.0]
    assert bear[0].price == 7349.0 and bear[1][0].price == 7315.5


def test_symbol_block_text():
    text = "\n".join(pm.symbol_block(_ctx(), SimpleNamespace(max_consecutive_losses=2)))
    assert "Gap -50 · abre BAJO el rango de ayer" in text
    assert "🔴 Gamma NEGATIVA" in text
    assert "▲ Sobre 7 388,25 (flip)" in text
    assert "1 MES máx · stop ≥ 3,2 pts · 2 pérdidas = parar" in text


def test_build_premarket_without_calendar_says_so():
    text = pm.build_premarket([_ctx()], None, None, ny(9, 15).astimezone(timezone.utc))
    assert text.startswith("☀️ PREMERCADO · jue 03-12 · 09:15 NY")
    assert "Calendario no disponible" in text


def test_overnight_range_stops_at_the_open():
    bars = [{"time": int(ny(h, m).timestamp()), "high": hi, "low": lo}
            for h, m, hi, lo in ((8, 0, 7400, 7390), (9, 29, 7410, 7380), (9, 31, 7500, 7300))]
    assert pm.overnight_range(bars, ny(12, 0)) == (7410, 7380)


# ---------------------------------------------------------------- narrative

def _bar(h, m, o, hi, lo, c, v, d):
    return {"time": int(ny(h, m).timestamp()), "open": o, "high": hi, "low": lo, "close": c, "volume": v, "delta": d}


def test_blocks_absorption_level_and_regime():
    bars = [_bar(9, 30, 7355, 7380, 7354, 7378, 1000, 500),
            _bar(10, 0, 7378, 7389, 7370, 7386, 1000, -400),   # up with negative delta → absorption
            _bar(10, 30, 7386, 7416, 7385, 7415, 3000, 300)]   # crosses 7400 (call wall) and 7414 (prior close)
    blocks = dn.session_blocks(bars, ny(12, 0))
    assert [b.cvd for b in blocks] == [500, 100, 400]
    regimes = [dn.RegimePoint(ny(9, 30), "negative", 7393)] + [
        dn.RegimePoint(ny(10, 31 + i), "positive", 7391) for i in range(5)]
    prior = pm.PriorSession(ny(0, 0, 2).date(), 7438.25, 7393.0, 7414.0)
    levels = dn.reference_levels(prior, (7424.75, 7315.5), dn.RegimePoint(ny(9, 30), "negative", 7393, 7400, 7300))
    dn.annotate(blocks, levels, regimes, "ES")
    assert any(n.startswith("absorción: sube") for n in blocks[1].notes)
    third = blocks[2].notes
    assert third.index("sube a 7 400 (call wall)") < third.index("sube a 7 414 (cierre de ayer: gap cerrado)")
    assert "volumen alto" in third
    assert any("gamma pasa a POSITIVA" in n for n in third)


def test_regime_flicker_is_not_a_change():
    regimes = [dn.RegimePoint(ny(9, 30), "negative", 1), dn.RegimePoint(ny(9, 31), "positive", 1)] + [
        dn.RegimePoint(ny(9, 32 + i), "negative", 1) for i in range(5)]
    assert dn.regime_change(regimes) is None


def test_opening_against_the_night():
    blocks = [dn.Block(ny(9, 30), 7355, 7380, 7354, 7378, 1000, 500, 500)]
    prior = pm.PriorSession(ny(0, 0, 2).date(), 7438.25, 7393.0, 7414.0)
    points = dn.key_points(blocks, prior, 7356.0, [], "ES")
    assert points[0].startswith("La apertura NO confirmó la noche")


# ---------------------------------------------------------------- sender window

def test_narrative_window():
    at = datetime(2026, 12, 3, 12, 30).time()
    assert should_send(datetime(2026, 12, 3, 12, 31), at, None)[0]
    assert not should_send(datetime(2026, 12, 3, 13, 31), at, None)[0]
    assert not should_send(datetime(2026, 12, 3, 12, 40), at, "2026-12-03")[0]
    assert not should_send(datetime(2026, 12, 5, 12, 40), at, None)[0]  # Saturday
