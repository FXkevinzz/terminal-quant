from fastapi.testclient import TestClient

import app.api.main as api_main
from app.api.security import is_trusted_origin
from app.storage import db


client = TestClient(api_main.app)
CHAT = {"query": "nivel"}


def test_cross_origin_post_is_rejected():
    response = client.post(
        "/api/chat/query", json=CHAT, headers={"Origin": "https://evil.example"}
    )
    assert response.status_code == 403


def test_cross_site_fetch_without_origin_is_rejected():
    response = client.post(
        "/api/chat/query", json=CHAT, headers={"Sec-Fetch-Site": "cross-site"}
    )
    assert response.status_code == 403


def test_allowlisted_and_same_origin_posts_are_accepted():
    for origin in ("http://127.0.0.1:5173", "http://testserver"):
        response = client.post("/api/chat/query", json=CHAT, headers={"Origin": origin})
        assert response.status_code == 200, origin


def test_non_browser_post_without_origin_is_accepted():
    assert client.post("/api/chat/query", json=CHAT).status_code == 200


def test_cors_does_not_allow_arbitrary_origins():
    response = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_untrusted_host_header_is_rejected():
    response = client.get("/api/health", headers={"Host": "rebind.evil.example"})
    assert response.status_code == 400


def test_null_origin_is_not_trusted():
    assert not is_trusted_origin("null", "127.0.0.1:8000", [])


def test_health_reports_context_source():
    context = client.get("/api/health").json()["context"]
    assert context["source"] in ("persisted", "reference")
    assert context["report_id"]


def test_uploaded_levels_persist_active_context(monkeypatch, tmp_path):
    sqlite_path = tmp_path / "app.db"
    monkeypatch.setattr(db, "SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr(db, "DUCKDB_PATH", tmp_path / "historical.duckdb")
    monkeypatch.setattr(db, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(db, "CLEAN_DIR", tmp_path / "clean")
    monkeypatch.setattr("app.briefing.generator.SQLITE_DB_PATH", sqlite_path)
    db.init_storage()
    monkeypatch.setattr(
        api_main, "CURRENT_CONTEXT", api_main.get_golden_briefing_context_20261106()
    )
    monkeypatch.setattr(api_main, "CONTEXT_SOURCE", "reference")
    assert db.load_active_context() is None

    response = client.post(
        "/api/upload/text",
        json={"text": "7400 Call Wall\n7300 Put Wall", "default_instrument": "SPX"},
    )

    assert response.status_code == 200
    stored = db.load_active_context()
    assert stored is not None
    restored = api_main.BriefingContext.model_validate_json(stored)
    assert restored.instruments["SPX"].call_wall_major == 7400
    assert api_main.CONTEXT_SOURCE == "persisted"


def test_upload_on_a_new_day_starts_todays_report(monkeypatch, tmp_path):
    from datetime import datetime, timezone

    sqlite_path = tmp_path / "app.db"
    monkeypatch.setattr(db, "SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr("app.briefing.generator.SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr(api_main, "SQLITE_DB_PATH", sqlite_path)
    db.init_storage()
    monkeypatch.setattr(api_main, "CURRENT_CONTEXT", api_main.get_golden_briefing_context_20261106())
    gex = "SPX|V=4|UNIT=SPX|TS=2026-12-01T14:30:02.160Z|STAMP=1|SPOT=7398.26|CW=7500|PW=7300|REGIME=Positive_GEX|EMS=40|GP=7300:-100_7400:200_7500:300"

    response = client.post("/api/upload/text", json={"text": gex, "default_instrument": "SPX"})

    assert response.status_code == 200
    context = api_main.CURRENT_CONTEXT
    today = datetime.now(api_main.NEW_YORK).strftime("%Y%m%d")
    assert context.report_id.startswith(f"BRF-{today}-PRE-")
    assert context.generated_at.date() >= datetime(2026, 12, 1, tzinfo=timezone.utc).date()
    # Facts of 06-11 are gone: VIX, events, scenarios and the other instruments.
    assert context.regime.vix is None and not context.events and not context.scenarios
    assert set(context.instruments) == {"SPX"} and context.instruments["SPX"].spot == 7398.26
    latest = client.get("/api/briefings/latest").json()
    assert latest["report_id"] == context.report_id
    text = latest["rendered_compact"] + latest["rendered_markdown"]
    for stale in ("Covid", "SpotGamma", "escenario B", "3.002,4", "VIX 27"):
        assert stale not in text
    assert "7.398,26" in text and "Call Wall 7.500" in text


def test_text_without_price_on_a_new_day_uses_old_price_only_to_split(monkeypatch, tmp_path):
    sqlite_path = tmp_path / "app.db"
    monkeypatch.setattr(db, "SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr("app.briefing.generator.SQLITE_DB_PATH", sqlite_path)
    db.init_storage()
    monkeypatch.setattr(api_main, "CURRENT_CONTEXT", api_main.get_golden_briefing_context_20261106())
    response = client.post("/api/upload/text", json={"text": "7400 Call Wall\n7300 Put Wall", "default_instrument": "SPX"})
    data = response.json()
    assert response.status_code == 200 and data["notes"] and "sin precio nuevo" in data["notes"][0]
    assert set(api_main.CURRENT_CONTEXT.instruments) == {"SPX"}
