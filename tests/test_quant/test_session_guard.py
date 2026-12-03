from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.quant.session_guard import (
    GuardRules,
    group_decisions,
    guard_history,
    guard_status,
    load_rules,
    replay,
    save_rules,
)
from app.quant.trade_journal import JournalTrade

NY = timezone(timedelta(hours=-5))  # EST in December


def _trade(hour, minute, pnl, second=0, side="short", account="A", minutes=3):
    opened = datetime(2026, 12, 2, hour, minute, second, tzinfo=NY)
    return JournalTrade(account, opened, opened + timedelta(minutes=minutes), 7000, 7000, 1, side, pnl, 0, "MESZ6", "ES", minutes * 60)


def test_fills_seconds_apart_are_one_decision():
    trades = [_trade(9, 42, -136, 51), _trade(9, 42, -141, 52), _trade(9, 50, 20, side="long")]
    decisions = group_decisions(trades)
    assert [d.fills for d in decisions] == [2, 1]
    assert decisions[0].pnl == -277


def test_status_escalates_with_streak_limit_and_cooldown():
    rules = GuardRules(daily_loss_limit=500, max_consecutive_losses=2, cooldown_minutes=15, max_decisions=4)
    one_loss = [_trade(9, 30, -50)]
    waiting = guard_status(one_loss, rules, now=datetime(2026, 12, 2, 9, 40, tzinfo=NY))
    assert waiting.overall == "ESPERAR" and waiting.accounts[0].resume_at
    later = guard_status(one_loss, rules, now=datetime(2026, 12, 2, 10, 0, tzinfo=NY))
    assert later.overall == "PRECAUCIÓN"  # one more loss stops the day
    two = guard_status(one_loss + [_trade(10, 0, -30)], rules, now=datetime(2026, 12, 2, 11, 0, tzinfo=NY))
    assert two.overall == "PARAR"
    big = guard_status([_trade(9, 30, -600)], rules, now=datetime(2026, 12, 2, 11, 0, tzinfo=NY))
    assert big.overall == "PARAR" and big.accounts[0].loss_budget_left == -100
    other_day = guard_status([_trade(9, 30, -600)], rules, now=datetime(2026, 12, 3, 9, 0, tzinfo=NY))
    assert other_day.overall == "OK" and not other_day.accounts


def test_accounts_are_guarded_separately():
    rules = GuardRules()
    trades = [_trade(9, 30, -300, account="A"), _trade(9, 31, -300, account="A", side="long"), _trade(9, 30, 50, account="B")]
    status = guard_status(trades, rules, now=datetime(2026, 12, 2, 12, 0, tzinfo=NY))
    by_account = {a.account_id: a.status for a in status.accounts}
    assert by_account == {"A": "PARAR", "B": "OK"} and status.overall == "PARAR"


def test_replay_skips_decisions_after_the_guard_stops_the_day():
    rules = GuardRules(max_consecutive_losses=2, cooldown_minutes=0)
    trades = [_trade(9, 30, -50), _trade(9, 40, -50, side="long"), _trade(9, 50, 300), _trade(10, 0, -80, side="long")]
    taken, skipped = replay(group_decisions(trades), rules)
    assert [d.pnl for d in taken] == [-50, -50] and len(skipped) == 2
    history = guard_history(trades, rules)
    assert history.replay.actual_total == 120 and history.replay.guarded_total == -100
    after_streak = next(s for s in history.situations if s.situation.startswith("tras"))
    assert after_streak.decisions == 1 and after_streak.total_pnl == 300  # the win resets the streak


def test_rules_round_trip_and_endpoints():
    save_rules(GuardRules(daily_loss_limit=300, max_consecutive_losses=3, cooldown_minutes=5, max_decisions=6))
    assert load_rules().daily_loss_limit == 300
    client = TestClient(api_main.app)
    assert client.get("/api/guard/rules").json()["max_decisions"] == 6
    assert client.post("/api/guard/rules", json={"daily_loss_limit": 0}).status_code == 422
    saved = client.post("/api/guard/rules", json={"daily_loss_limit": 500, "max_consecutive_losses": 2,
                                                  "cooldown_minutes": 15, "max_decisions": 4}).json()
    assert saved["cooldown_minutes"] == 15
    today = client.get("/api/guard/today").json()
    assert today["overall"] == "OK" and today["refreshed_from_atas"] is None
    assert "replay" in client.get("/api/guard/history").json()


def test_stop_alert_is_sent_once_per_account_and_day(monkeypatch):
    import asyncio

    from app.quant import session_guard, trade_journal

    save_rules(GuardRules())
    trades = [_trade(9, 30, -300), _trade(9, 50, -250, side="long"), _trade(9, 30, 40, account="B")]
    monkeypatch.setattr(trade_journal, "load_saved_items", lambda: [])
    monkeypatch.setattr(trade_journal, "normalize", lambda items: trades)
    sent = []

    async def broken_fetch():
        raise ConnectionError("ATAS cerrado")

    watcher = session_guard.GuardWatcher(sender=sent.append, fetcher=broken_fetch)
    now = datetime(2026, 12, 2, 10, 30, tzinfo=NY)
    first = asyncio.run(watcher.check_once(now))
    assert len(first) == 1 and "PARAR" in first[0] and "…" in first[0] and sent == first
    assert watcher.last_error and "ATAS" in watcher.last_error
    # A new watcher (API restart) does not repeat the alert the same day.
    again = asyncio.run(session_guard.GuardWatcher(sender=sent.append).check_once(now))
    assert again == [] and len(sent) == 1
    # Next day with a new stop: alerted again.
    next_day = [_trade(9, 30, -600)]
    monkeypatch.setattr(trade_journal, "normalize", lambda items: [
        JournalTrade("A", t.open_time + timedelta(days=1), t.close_time + timedelta(days=1), 7000, 7000, 1,
                     t.side, t.pnl, 0, "MESZ6", "ES", 180) for t in next_day])
    assert len(asyncio.run(watcher.check_once(now + timedelta(days=1)))) == 1


def test_alerts_can_be_disabled(monkeypatch):
    from app.quant.session_guard import alerts_enabled

    monkeypatch.setenv("GUARD_TELEGRAM", "0")
    assert not alerts_enabled()
    monkeypatch.setenv("GUARD_TELEGRAM", "1")
    assert alerts_enabled()


def test_today_reports_telegram_alert_state(monkeypatch):
    from app.quant.session_guard import telegram_alert_state

    assert telegram_alert_state() == "desactivadas"  # disabled in tests
    monkeypatch.setenv("GUARD_TELEGRAM", "1")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert telegram_alert_state() in ("sin configurar", "activas")
    data = TestClient(api_main.app).get("/api/guard/today").json()
    assert data["telegram_alerts"] in ("sin configurar", "activas")


def test_pause_after_a_loss_is_one_message_for_both_copier_accounts(monkeypatch):
    import asyncio

    from app.quant import session_guard, trade_journal

    save_rules(GuardRules(cooldown_minutes=15))
    trades = [_trade(9, 30, -60), _trade(9, 30, -55, account="B")]  # same loss copied to two accounts
    monkeypatch.setattr(trade_journal, "load_saved_items", lambda: [])
    monkeypatch.setattr(trade_journal, "normalize", lambda items: trades)
    sent = []
    watcher = session_guard.GuardWatcher(sender=sent.append)
    now = datetime(2026, 12, 2, 9, 35, tzinfo=NY)
    first = asyncio.run(watcher.check_once(now))
    assert len(first) == 1 and first[0].startswith("⏸ PAUSA hasta las 09:48 NY")
    assert "R-H" in first[0] and "…A" in first[0] and "…B" in first[0]
    # The next minutes of the same pause: nothing new.
    assert asyncio.run(watcher.check_once(now + timedelta(minutes=1))) == []
    # After the pause: no message.
    assert asyncio.run(session_guard.GuardWatcher(sender=sent.append).check_once(now + timedelta(minutes=20))) == []
    # A second loss later: a new pause.
    trades.append(_trade(10, 0, 30))
    trades.append(_trade(10, 10, -20))
    later = asyncio.run(watcher.check_once(datetime(2026, 12, 2, 10, 14, tzinfo=NY)))
    assert len(later) == 1 and "10:28" in later[0]
