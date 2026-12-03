from datetime import datetime, timezone

from fastapi.testclient import TestClient

import app.api.main as api_main
import app.quant.premarket as pm

client = TestClient(api_main.app)


class FakeService:
    async def get(self, symbol, force=False):
        return {"connected": True, "last_price": 6880.0 if symbol == "ES" else 25000.0,
                "exposure": {"options_used": 120, "regime": "negative"}}


def _fake_payload(calls):
    async def collect(now=None, save=True):
        calls.append(now)
        return {"generated_at": datetime.now(timezone.utc).isoformat(), "generated_at_ny": "03-12-2026 09:15",
                "text": "☀️ PREMERCADO", "sources": {}}
    return collect


def test_levels_are_converted_saved_and_sent(monkeypatch):
    sent, calls = [], []
    monkeypatch.setattr(api_main, "atas_live_service", FakeService())
    monkeypatch.setattr(pm, "collect_premarket_payload", _fake_payload(calls))
    monkeypatch.setattr(api_main, "send_telegram_message", lambda text: sent.append(text) or 1)
    monkeypatch.setattr(api_main, "_auto_send_allowed", lambda now: True)

    response = client.post("/api/premarket/levels", json={"text": "SPY\nspot 685.2\ncall wall 690\nput wall 680\n"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["levels"][0]["symbol"] == "ES" and body["levels"][0]["call_wall"] == round(690 * 6880 / 685.2 * 4) / 4
    assert body["sent"] == 1 and sent[0].startswith("🔄 Premercado actualizado")
    from app.quant.external_levels import load_today

    assert load_today("ES", datetime.now(api_main._NY).date())


def test_levels_after_the_close_are_not_auto_sent(monkeypatch):
    sent = []
    monkeypatch.setattr(api_main, "atas_live_service", FakeService())
    monkeypatch.setattr(pm, "collect_premarket_payload", _fake_payload([]))
    monkeypatch.setattr(api_main, "send_telegram_message", lambda text: sent.append(text) or 1)
    monkeypatch.setattr(api_main, "_auto_send_allowed", lambda now: False)

    assert client.post("/api/premarket/levels", json={"text": "ES\ncall wall 7400\n"}).json()["sent"] == 0
    assert sent == []


def test_unreadable_levels_are_rejected():
    response = client.post("/api/premarket/levels", json={"text": "hola mundo"})
    assert response.status_code == 422


def test_auto_send_window():
    assert api_main._auto_send_allowed(datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc))  # jue 09:30 NY
    assert not api_main._auto_send_allowed(datetime(2026, 12, 3, 21, 30, tzinfo=timezone.utc))  # 16:30 NY
    assert not api_main._auto_send_allowed(datetime(2026, 12, 5, 14, 30, tzinfo=timezone.utc))  # sábado


def test_automation_status(monkeypatch):
    monkeypatch.setattr(api_main, "atas_live_service", FakeService())
    monkeypatch.setattr(pm, "today_events", lambda now: [])
    body = client.get("/api/automation/status").json()
    assert body["atas"]["ES"]["ok"] and body["atas"]["ES"]["options"] == 120
    assert body["atas"]["ES"]["gexlevels_app"] == "app no instalada"
    assert body["calendar"] == "en vivo"
    assert set(body["tasks"]) >= {"Premercado 09:15 NY", "Narrativa 12:30"}
