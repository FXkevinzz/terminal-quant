from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.market_brief import build_brief
from app.quant.session_guard import GuardRules, GuardStatus


def _plan():
    return SimpleNamespace(
        forecast_sigma_points=95.9, forecast_range_points=153.0, regime_percentile=90.0,
        holding_minutes=4, stop_50=4.2, stop_25=7.9, es99_points=324.0,
        max_contracts_held_session=0, max_micro_held_session=1,
        as_of_session="2026-11-27", sessions_missing=1,
    )


def test_brief_has_gex_volatility_and_guard_sections():
    dashboard = {
        "last_price": 7361.5, "stale": False,
        "exposure": {
            "regime": "positive", "regime_confidence": "robust", "gamma_flip": 7291.1,
            "flip_zone": [7288.0, 7354.0], "call_wall": 7350, "put_wall": 7350, "max_pain": 7400,
            "total_gex": 1.335e9, "expected_move_session": 13.1,
            "nodes": [{"strike": 7400, "kind": "freno", "distance": 38.5}, {"strike": 7350, "kind": "acelerador", "distance": -11.5}],
        },
    }
    guard = GuardStatus(day="2026-11-30", rules=GuardRules(), accounts=[], overall="OK")
    text = build_brief({"ES": dashboard, "NQ": None}, {"ES": _plan(), "NQ": None}, guard,
                       now=datetime(2026, 11, 30, 18, 40, tzinfo=timezone.utc))
    assert "13:40 NY" in text and "Gamma POSITIVA (frena), robusta" in text
    assert "7 400 freno (+38)" in text and "percentil 90" in text and "1 MES" in text
    assert "Sin cadena de opciones" in text  # NQ without ATAS
    assert "Guardián: sin operaciones hoy" in text
    assert "datos hasta 2026-11-27" in text and "⚠ Volatilidad con datos hasta 2026-11-27: faltan 1" in text


def test_send_endpoint_reports_missing_telegram(monkeypatch):
    async def fake_collect():
        return "brief"

    monkeypatch.setattr("app.quant.market_brief.collect_brief", fake_collect)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr("app.notifications.telegram_service.load_dotenv", lambda *a, **k: None)
    client = TestClient(api_main.app)
    assert client.get("/api/brief").json() == {"text": "brief"}
    response = client.post("/api/telegram/brief")
    assert response.status_code == 400


def test_scheduled_send_window_follows_new_york_time():
    from datetime import time, timedelta

    from scripts.send_brief import should_send

    nine = time(9, 0)
    winter = datetime(2026, 12, 1, 14, 5, tzinfo=timezone.utc)  # 09:05 EST, Tuesday
    assert should_send(winter, nine, None)[0]
    assert not should_send(winter - timedelta(hours=1), nine, None)[0]  # 08:05 NY
    assert not should_send(winter, nine, "2026-12-01")[0]  # already sent today
    summer = datetime(2027, 7, 6, 13, 5, tzinfo=timezone.utc)  # 09:05 EDT
    assert should_send(summer, nine, "2027-07-05")[0]
    assert not should_send(summer + timedelta(hours=1), nine, None)[0]  # 10:05 NY
    saturday = datetime(2026, 12, 5, 14, 5, tzinfo=timezone.utc)
    assert should_send(saturday, nine, None) == (False, "fin de semana en Nueva York")


def test_scheduled_run_outside_the_window_sends_nothing(tmp_path, monkeypatch):
    import scripts.send_brief as send_brief

    monkeypatch.setattr(send_brief, "should_send", lambda *a: (False, "fuera de hora"))
    log = tmp_path / "brief.log"
    assert send_brief.main(["--at-ny", "09:00", "--log", str(log)]) == 0
    assert "no se envía: fuera de hora" in log.read_text(encoding="utf-8")


def test_catch_up_window_is_45_minutes_after_nine_new_york():
    from datetime import time, timedelta

    from scripts.send_brief import should_send

    nine = time(9, 0)
    winter_0940 = datetime(2026, 12, 1, 14, 40, tzinfo=timezone.utc)
    assert should_send(winter_0940, nine, None)[0]
    assert not should_send(winter_0940 + timedelta(minutes=10), nine, None)[0]  # 09:50
    summer_0940 = datetime(2027, 7, 6, 13, 40, tzinfo=timezone.utc)
    assert should_send(summer_0940, nine, None)[0]
    assert not should_send(summer_0940 + timedelta(minutes=10), nine, None)[0]
    assert not should_send(winter_0940 - timedelta(minutes=41), nine, None)[0]  # 08:59


def test_collect_today_structures_live_data_and_survives_atas_down():
    import asyncio

    from app.quant.market_brief import collect_today

    dashboard = {
        "last_price": 7392.5, "stale": False, "connected": True,
        "exposure": {
            "regime": "positive", "regime_confidence": "robust", "gamma_flip": 7328.4,
            "flip_zone": [7323.0, 7352.0], "call_wall": 7400, "put_wall": 7500, "max_pain": 7400,
            "total_gex": 3.0e9, "expected_move_session": 25.6, "gamma_flip_at_close": 7330.0,
            "nodes": [{"strike": 7400, "kind": "freno", "distance": 7.5, "net_gex": 1e8, "distance_em": 0.3}],
        },
    }

    class Service:
        async def get(self, symbol):
            if symbol == "NQ":
                raise ConnectionError("ATAS cerrado")
            return dashboard

    data = asyncio.run(collect_today(service=Service(), plan_builder=lambda symbol: _plan()))
    es, nq = data["symbols"]
    assert es["price"] == 7392.5 and es["exposure"]["flip_zone"] == [7323.0, 7352.0]
    assert es["plan"]["as_of_session"] == "2026-11-27" and es["plan"]["sessions_missing"] == 1
    assert nq["exposure"] is None and "ATAS no disponible" in nq["error"] and nq["plan"]
    assert data["guard"]["overall"] == "OK" and "TERMINAL QUANT" in data["text"]
