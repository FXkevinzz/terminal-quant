from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ingest.atas_mcp_provider import AtasMcpUnavailableError


client = TestClient(api_main.app)


def test_atas_xray_endpoint_returns_provider_snapshot(monkeypatch):
    expected = {
        "symbol": "NQ",
        "indicators": {},
        "indicator_errors": {},
        "trades": [],
        "trades_error": None,
        "large_trades_filter_applied": False,
    }

    class FakeProvider:
        def __init__(self):
            pass

        async def get_xray_snapshot(self, *, symbol, trade_limit):
            assert symbol == "NQ"
            assert trade_limit == 10
            return expected

    monkeypatch.setattr(api_main, "AtasXRayProvider", FakeProvider)

    response = client.get("/api/atas/xray?symbol=NQ")

    assert response.status_code == 200
    assert response.json() == expected


def test_atas_xray_endpoint_reports_provider_errors(monkeypatch):
    class FakeProvider:
        def __init__(self):
            pass

        async def get_xray_snapshot(self, *, symbol, trade_limit):
            raise AtasMcpUnavailableError("ATAS server is unavailable.")

    monkeypatch.setattr(api_main, "AtasXRayProvider", FakeProvider)

    response = client.get("/api/atas/xray")

    assert response.status_code == 502
    assert response.json()["detail"] == "ATAS server is unavailable."


def test_atas_xray_endpoint_only_accepts_es_or_nq():
    response = client.get("/api/atas/xray?symbol=SPX")

    assert response.status_code == 422
