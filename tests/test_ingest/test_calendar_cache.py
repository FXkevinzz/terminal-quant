import json
import time

import app.ingest.macro_news as mn

FEED = [{"country": "USD", "impact": "High", "title": "Initial Jobless Claims", "date": "2026-12-03T08:30:00-05:00"}]


class FakeClient:
    def __init__(self, status, calls):
        self.status, self.calls = status, calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url):
        self.calls.append(url)
        return type("R", (), {"status_code": self.status, "json": lambda _self: FEED})()


def _engine(monkeypatch, tmp_path, status, calls):
    monkeypatch.setattr(mn.MacroNewsEngine, "_feed_cache_path", staticmethod(lambda: tmp_path / "ff.json"))
    monkeypatch.setattr(mn.httpx, "Client", lambda **kw: FakeClient(status, calls))
    return mn.MacroNewsEngine()


def test_feed_is_downloaded_once_and_reused(monkeypatch, tmp_path):
    calls = []
    engine = _engine(monkeypatch, tmp_path, 200, calls)
    assert engine._calendar_feed("u") == FEED
    assert engine._calendar_feed("u") == FEED
    assert len(calls) == 1


def test_rate_limited_uses_todays_copy(monkeypatch, tmp_path):
    (tmp_path / "ff.json").write_text(json.dumps({"fetched": time.time() - 3600, "data": FEED}), encoding="utf-8")
    calls = []
    engine = _engine(monkeypatch, tmp_path, 429, calls)
    assert engine._calendar_feed("u") == FEED and calls == ["u"]
    events = engine.fetch_live_calendar()
    assert engine.last_calendar_source == "live" and events[0].title == "Initial Jobless Claims"


def test_rate_limited_without_copy_is_none(monkeypatch, tmp_path):
    assert _engine(monkeypatch, tmp_path, 429, [])._calendar_feed("u") is None
