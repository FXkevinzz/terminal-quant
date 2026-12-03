from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_api_macro_pulse():
    resp = client.get("/api/macro/pulse")
    assert resp.status_code == 200
    data = resp.json()
    assert "macro_sentiment_index" in data
    assert "hard_rule_status" in data
    assert "hard_rule_message" in data
    assert "events" in data
    assert "news" in data
    assert "context_bullets" in data
    assert "key_focus_bullets" in data


def test_api_macro_calendar():
    resp = client.get("/api/macro/calendar?impact=High")
    assert resp.status_code == 200
    events = resp.json()
    assert isinstance(events, list)
    for ev in events:
        assert ev["impact"] == "High"


def test_api_macro_news():
    resp = client.get("/api/macro/news")
    assert resp.status_code == 200
    news = resp.json()
    assert isinstance(news, list)
    assert len(news) > 0
    assert "sentiment" in news[0]
