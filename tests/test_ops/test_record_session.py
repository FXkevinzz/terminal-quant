import asyncio
from datetime import datetime, timezone

from scripts import record_session


def test_window_winter_and_summer():
    # 2026-12-03 is a Thursday in standard time (NY = UTC-5).
    assert not record_session.in_window(datetime(2026, 12, 3, 14, 14, tzinfo=timezone.utc))  # 09:14 NY
    assert record_session.in_window(datetime(2026, 12, 3, 14, 15, tzinfo=timezone.utc))  # 09:15 NY
    assert record_session.in_window(datetime(2026, 12, 3, 21, 4, tzinfo=timezone.utc))  # 16:04 NY
    assert not record_session.in_window(datetime(2026, 12, 3, 21, 5, tzinfo=timezone.utc))  # 16:05 NY
    # Daylight saving time (NY = UTC-4): 2027-07-15 is a Thursday.
    assert record_session.in_window(datetime(2027, 7, 15, 13, 15, tzinfo=timezone.utc))  # 09:15 NY


def test_window_skips_weekends():
    assert not record_session.in_window(datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc))  # Saturday 10:00 NY


class _Service:
    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = []

    async def get(self, symbol, force=False):
        self.calls.append((symbol, force))
        if symbol in self.fail:
            raise RuntimeError("ATAS cerrado")
        return {"exposure": {"gamma_flip": 7400.0, "regime": "positive"}}


def test_record_once_reports_each_symbol_and_survives_errors():
    service = _Service(fail={"NQ"})
    outcome = asyncio.run(record_session.record_once(service))
    assert service.calls == [("ES", True), ("NQ", True)]
    assert outcome["ES"].startswith("flip 7400.0")
    assert outcome["NQ"].startswith("error: RuntimeError")


def test_main_outside_window_does_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(record_session, "in_window", lambda now: False)
    log = tmp_path / "recorder.log"
    assert record_session.main(["--log", str(log)]) == 0
    assert "fuera de la sesión" in log.read_text(encoding="utf-8")
