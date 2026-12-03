from datetime import date, datetime, timedelta

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.auction import NEW_YORK, Bar
from app.quant.entry_framework import TaggedTrade, trade_id
from app.quant.session_guard import GuardRules
from app.quant.session_review import build_review, chase_check, default_day, review_text
from app.quant.trade_journal import JournalTrade

DAY = date(2026, 12, 2)


def _trade(h, m, side, pnl, minutes=3):
    opened = datetime(2026, 12, 2, h, m, tzinfo=NEW_YORK)
    return JournalTrade("A", opened, opened + timedelta(minutes=minutes), 7000, 7000, 1, side, pnl, 0, "MESZ6", "ES", minutes * 60)


def _minutes(prices, start=(9, 0)):
    t0 = datetime(2026, 12, 2, *start, tzinfo=NEW_YORK)
    return [Bar(t0 + timedelta(minutes=i), p, p + 0.25, p - 0.25, p, 100) for i, p in enumerate(prices)]


def test_chase_check_uses_the_30_minutes_before_entry():
    rising = _minutes([100 + 0.2 * i for i in range(60)])
    assert chase_check(_trade(9, 45, "long", 0), rising).ok is False
    assert chase_check(_trade(9, 45, "short", 0), rising).ok is True
    assert chase_check(_trade(9, 5, "long", 0), rising).ok is None  # not enough bars


def test_review_counts_rule_breaks_and_untagged_triggers():
    trades = [_trade(9, 40, "short", -50), _trade(9, 50, "short", -60), _trade(10, 30, "long", 120)]
    tagged = [TaggedTrade(trade_id(t), "ES", t.side, "", 7000, t.pnl, confluence_score=score, confluence=["VAH ayer"],
                          trigger=trig)
              for t, score, trig in zip(trades, (3, 0, 2), ("absorcion", None, None))]
    minutes = {"ES": _minutes([100 - 0.1 * i for i in range(120)])}  # falling: shorts chase, longs do not
    review = build_review(DAY, trades, tagged, minutes, GuardRules(max_consecutive_losses=2, cooldown_minutes=0))
    assert len(review.trades) == 3 and review.pnl == 10
    assert review.rule_breaks["R5 no perseguir"] == 2
    assert review.rule_breaks["Entrada en zona (2+ familias)"] == 1
    assert review.rule_breaks["Guardián en OK"] == 1  # two losses in a row before the 10:30 long
    assert review.untagged == 2
    text = review_text(review)
    assert "REVISIÓN DE LA SESIÓN · 2026-12-02" in text and "gatillo sin marcar" in text


def test_default_day_falls_back_to_last_trading_day():
    trades = [_trade(9, 40, "short", -50)]
    assert default_day(trades, now=datetime(2026, 12, 5, 12, 0, tzinfo=NEW_YORK)) == DAY
    assert default_day(trades, now=datetime(2026, 12, 2, 12, 0, tzinfo=NEW_YORK)) == DAY


def test_review_endpoint_without_trades():
    data = TestClient(api_main.app).get("/api/review/session").json()
    assert data["trades"] == [] and data["lessons"] == ["Sin operaciones este día."]


def test_scheduled_sender_sends_every_missed_finished_day(monkeypatch):
    import json

    import scripts.send_review as sender

    def saved(day, trades, built):
        path = sender.saved_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"day": day, "trades": trades, "text": f"REVISIÓN {day}", "built_at": built}),
                        encoding="utf-8")

    saved("2026-12-01", 7, "2026-12-01T22:00:00+00:00")  # built after the close: kept
    saved("2026-12-02", 0, "2026-12-02T22:00:00+00:00")
    sender.sent_marker().write_text("2026-11-30", encoding="utf-8")
    sent = []
    monkeypatch.setattr("app.notifications.telegram_service.send_telegram_message", lambda text: sent.append(text) or 1)
    # Laptop turned on mid-session on 12-02: 12-01 is sent, 12-02 is not finished yet.
    noon = datetime(2026, 12, 2, 12, 44, tzinfo=NEW_YORK)
    result = sender.send_saved(noon)
    assert sent == ["REVISIÓN 2026-12-01"] and "2026-12-02" not in result
    assert sender.sent_marker().read_text(encoding="utf-8") == "2026-12-01"
    # After the close, 12-02 is processed (no trades: nothing sent) and nothing repeats.
    evening = datetime(2026, 12, 2, 18, 0, tzinfo=NEW_YORK)
    assert "sin operaciones" in sender.send_saved(evening) and len(sent) == 1
    assert sender.send_saved(evening) == "nada pendiente"


def test_stale_saved_review_is_rebuilt(monkeypatch):
    import json

    import scripts.send_review as sender

    path = sender.saved_path("2026-12-01")
    path.write_text(json.dumps({"day": "2026-12-01", "trades": 0, "text": "vieja",
                                "built_at": "2026-12-01T17:40:00+00:00"}), encoding="utf-8")  # 12:40 NY: before the close
    monkeypatch.setattr(sender, "build", lambda day: (f"nueva {day}", 7))
    assert sender.load_or_build(date(2026, 12, 1)) == ("nueva 2026-12-01", 7)
