from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.auction import NEW_YORK, Auction, Bar
from app.quant.entry_framework import (
    Level,
    build_checklist,
    build_zones,
    layer_stats,
    lean,
    load_triggers,
    save_trigger,
    tag_trade,
    trade_id,
    zone_at,
)
from app.quant.trade_journal import JournalTrade


def test_zones_group_close_levels_and_count_families():
    levels = [Level(7400.0, "opciones", "Call wall"), Level(7401.0, "volumen", "VAH ayer"),
              Level(7401.5, "vwap", "VWAP +1σ"), Level(7420.0, "volumen", "HVN")]
    zones = build_zones(levels, tolerance=2.0, price=7410.0)
    assert [z.score for z in zones] == [3, 1]
    assert zones[0].families == ["volumen", "opciones", "vwap"] and zones[0].distance == pytest.approx(-9.25)
    assert zone_at(zones, 7402.5, 2.0) is zones[0] and zone_at(zones, 7410.0, 2.0) is None


def test_lean_is_a_transparent_vote():
    label, reasons = lean(105, vwap=100, prior={"vah": 103, "val": 95, "poc": 99}, developing_poc=101)
    assert label == "alcista" and "sobre VWAP" in reasons and "sobre el valor de ayer" in reasons
    assert lean(100, vwap=101, prior={"vah": 103, "val": 95, "poc": 99}, developing_poc=99)[0] == "rotación / neutral"


def _signals(price=7402.0):
    return {
        "price": price, "as_of": "2026-12-02T10:45:00-05:00",
        "auction": {"prior": {"day": "2026-12-01", "vah": 7401.0, "poc": 7380.0, "val": 7360.0, "high": 7420.0, "low": 7350.0},
                    "today": {"developing_poc": 7395.0, "ib_high": 7410.0, "ib_low": 7385.0, "ib_complete": True,
                              "open_type": "dentro del valor"}},
        "vwap": {"vwap": 7396.0, "sd": 3.0, "band_1": [7393.0, 7399.0], "band_2": [7390.0, 7402.0], "z": 2.0},
        "hvn": {"above": [], "below": [], "inside": [], "naked_pocs": []},
        "scalping": {"noise_stop_50": 3.8, "noise_stop_25": 7.0, "vol_percentile": 84},
        "no_chase": {"blocked": "largos", "message": "Últimos 30 min alcistas"},
    }


def test_checklist_marks_zone_filters_and_vetoes():
    dashboard = {"exposure": {"regime": "positive", "regime_confidence": "robust", "call_wall": 7400.0,
                              "nodes": [], "expected_move_session": 20.0},
                 "bars": [{"time": 1000 + 60 * i, "delta": 10} for i in range(10)], "big_trades": [],
                 "session": {"cvd": 500}, "hedge_pressure": [{"mm_delta_change": 50}]}
    c = build_checklist("ES", _signals(), dashboard, {"overall": "OK"}, None)
    assert c.ready.startswith("EN ZONA") and c.at_zone["score"] >= 3
    assert c.context["lean"] == "alcista" and c.trigger_proxies["delta_5m"] == 50
    assert any(not f["ok"] and f["name"] == "R5 no perseguir" for f in c.filters)
    stopped = build_checklist("ES", _signals(), dashboard, {"overall": "PARAR"}, None)
    assert stopped.ready.startswith("NO OPERAR")


def _minutes(day, prices):
    t0 = datetime(day.year, day.month, day.day, 9, 30, tzinfo=NEW_YORK)
    return [Bar(t0 + timedelta(minutes=i), p, p + 0.5, p - 0.5, p, 100.0) for i, p in enumerate(prices)]


def test_tagging_uses_only_bars_before_the_entry():
    day = date(2026, 12, 2)
    bars = _minutes(day, [100.0] * 30 + [130.0] * 30)  # a jump after 10:00
    opened = datetime(2026, 12, 2, 10, 0, tzinfo=NEW_YORK).astimezone(timezone.utc)
    trade = JournalTrade("A", opened, opened + timedelta(minutes=5), 100.0, 101.0, 1, "long", 50.0, 4, "MESZ6", "ES", 300)
    prior = Auction(date(2026, 12, 1), 95, 99, 90, 96, 95.0, 98.0, 92.0, 99, 91, 1e4)
    tagged = tag_trade(trade, bars, prior)
    assert tagged.vwap_side in ("sobre VWAP", "bajo VWAP")
    assert tagged.value_location == "sobre el valor"
    # The VWAP at entry ignores the later 130s: it sits at ~100, so the confluence zone includes it.
    assert tagged.confluence_score >= 1 and any("VWAP" in m for m in tagged.confluence)


def test_trigger_marks_round_trip_and_layer_stats(tmp_path):
    path = tmp_path / "t.db"
    save_trigger("A|2026-12-02T15:00:00+00:00|long", "absorcion", "iceberg en VAL", path)
    assert load_triggers(path)["A|2026-12-02T15:00:00+00:00|long"]["trigger"] == "absorcion"
    with pytest.raises(ValueError):
        save_trigger("x", "inventado", path=path)
    opened = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)
    trade = JournalTrade("A", opened, opened, 1, 1, 1, "long", 10.0, 0, "MESZ6", "ES", 60)
    assert trade_id(trade) == "A|2026-12-02T15:00:00+00:00|long"


def test_layer_stats_groups_by_each_layer():
    from app.quant.entry_framework import TaggedTrade

    trades = [TaggedTrade("a", "ES", "long", "t", 1, 50.0, confluence_score=3, aligned=True, trigger="absorcion"),
              TaggedTrade("b", "ES", "short", "t", 1, -20.0, confluence_score=0, aligned=False)]
    stats = {(s.layer, s.group): s for s in layer_stats(trades)}
    assert stats[("Confluencia en la entrada", "3+ familias")].total_pnl == 50.0
    assert stats[("Gatillo (marcado por ti)", "sin marcar")].trades == 1


def test_entry_endpoints_without_data():
    client = TestClient(api_main.app)
    assert client.get("/api/entry/trades").json()["trades"] == []
    assert client.post("/api/entry/trigger", json={"trade_id": "A|x|long", "trigger": "nope"}).status_code == 422
    assert client.post("/api/entry/trigger", json={"trade_id": "A|x|long", "trigger": "barrida"}).json()["status"] == "ok"
    checklist = client.get("/api/entry/checklist?symbol=ES").json()
    assert checklist["symbol"] == "ES" and "triggers" in checklist
