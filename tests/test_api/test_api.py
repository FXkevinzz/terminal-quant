"""
Tests for FastAPI Backend Endpoints:
- Health and status.
- Briefing fetching and workflow transition.
- What-If simulation endpoint.
- Read-only quant chat tool calling.
- File upload for levels (CSV and Confluence text).
- Dashboard HTML rendering.
"""

import io
from fastapi.testclient import TestClient
from app.api.main import app


client = TestClient(app)


def test_api_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert data["overall_health"] in ("ok", "degraded", "stale")
    assert len(data["sources"]) > 0


def test_api_get_latest_briefing():
    resp = client.get("/api/briefings/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert "report_id" in data
    assert "BRF-" in data["report_id"]


def test_api_instrument_levels():
    resp = client.get("/api/instruments/SPX/levels")
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "SPX"
    assert data["spot"] == 7366.0
    assert len(data["resistances"]) > 0
    assert len(data["supports"]) > 0


def test_api_what_if_simulation():
    # Simulate VIX rising to 32.0 and Spot to 7400.0
    payload = {"spot": 7400.0, "vix": 32.0, "basis": 25.0}
    resp = client.post("/api/what-if/simulate", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["simulated_spot"] == 7400.0
    assert data["simulated_vix"] == 32.0
    assert data["term_structure"] == "backwardation"
    assert data["recommended_size"] == "minimo"  # VIX > 25 in negative gamma triggers size_minimo
    assert "size_minimo" in data["active_flags"]


def test_api_quant_chat_tool_calling():
    # 1. Query What-If via chat
    resp1 = client.post("/api/chat", json={"query": "¿Qué cambia si el VIX cierra sobre 30?"})
    assert resp1.status_code == 200
    ans1 = resp1.json()["response"]
    assert "Simulación What-If" in ans1
    assert "Rango Implícito" in ans1
    assert "size_minimo" in ans1

    # 2. Query levels via chat
    resp2 = client.post("/api/chat", json={"query": "Dame los niveles de NDX"})
    assert resp2.status_code == 200
    ans2 = resp2.json()["response"]
    assert "Niveles Calculados para NDX" in ans2
    assert "27.050" in ans2 or "27.000" in ans2


def test_api_upload_csv_levels():
    csv_content = """instrument,level,type,source,timestamp,strength,expiry,notes
SPX,7350,put_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Put Wall Major
SPX,7475,call_wall,manual,2026-11-06T06:45:00-05:00,5,2026-11-06,Call Wall
"""
    files = {"file": ("test_levels.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    resp = client.post("/api/upload/levels", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["parsed_count"] == 2
    assert len(data["errors"]) == 0
    assert data["preview"][0]["price"] == 7350.0


def test_serve_dashboard_html():
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "TERMINAL MACRO-CUANTITATIVA" in html
    assert "Cadena de opciones" in html or "Backtesting de Mi Plataforma" in html
    assert "Quant Chat" in html
    assert 'id="react-scorecard-root"' in html
    assert 'id="react-ml-insights-root"' not in html  # demo ML panel removed
    assert 'id="react-what-if-root"' in html
    assert 'id="react-atas-xray-root"' in html
    assert 'src="/static/dashboard-islands.js"' in html
