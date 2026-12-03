from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from app.ops import watchdog
from app.quant import regime_studies as rs
from app.quant.auction import Bar
from app.quant.entry_framework import Level
from app.quant.live_signals import LiveSignals, SetupSignal, screen_setup
from app.quant.signal_alerts import SignalAlerter, format_alert, is_fresh

NY = ZoneInfo("America/New_York")


def ny(h, m, day=3):
    return datetime(2026, 12, day, h, m, tzinfo=NY)


def setup(risk=10.0, reward=15.0, level="candidata", time_="11:00", direction="largo"):
    return SetupSignal("A1_regla_80", "Regla del 80 %", direction, "disparada hoy", time_, 7400.0,
                       7400.0 - risk, 7400.0 + reward, risk, reward, "H8 …", level)


# ---------------------------------------------------------------- screening

def test_screen_setup_rules():
    assert screen_setup(setup()).operable and setup().reward_risk is None
    assert screen_setup(setup()).reward_risk == 1.5
    assert "beneficio/riesgo 0.18" in screen_setup(setup(64.5, 11.75)).hidden_reason
    assert "rechazada" in screen_setup(setup(level="rechazada")).hidden_reason
    assert "sin ventaja" in screen_setup(setup(level="sin_ventaja")).hidden_reason
    assert "ya está más allá" in screen_setup(setup(reward=-1)).hidden_reason
    assert "ruido" in screen_setup(setup(risk=3, reward=6), noise_stop=5).hidden_reason


# ---------------------------------------------------------------- alerts

def test_is_fresh():
    s = setup(time_="11:00")
    assert is_fresh(s, ny(11, 10)) and not is_fresh(s, ny(11, 30))


def test_format_alert_warns_r5_and_guard():
    s = screen_setup(setup())
    text = format_alert("ES", s, ny(11, 5), {"blocked": "largos", "message": "no abras LARGOS"}, "PARAR")
    assert text.startswith("⚡ SEÑAL ES · ▲ LARGO") and "B/R 1,50" in text
    assert "⚠ R5: no abras LARGOS" in text and "⛔ Guardián: PARAR" in text
    assert "CANDIDATA (no validada)" in text


def test_process_sends_each_operable_fresh_setup_once(tmp_path, monkeypatch):
    sent = []
    alerter = SignalAlerter(store=tmp_path / "sent.json", send=lambda t: sent.append(t) or 1)
    signals = LiveSignals("ES", ny(11, 5).isoformat(), 7400.0, "regular",
                          setups=[screen_setup(setup()), screen_setup(setup(64.5, 11.75, direction="corto"))])
    monkeypatch.setattr(alerter, "build", lambda symbol, dashboard, now=None: signals)
    monkeypatch.setattr(alerter, "_guard", lambda: "OK")
    assert len(alerter.process("ES", {}, ny(11, 5), record=False)) == 1
    assert alerter.process("ES", {}, ny(11, 6), record=False) == []
    assert len(sent) == 1


# ---------------------------------------------------------------- watchdog

def test_watchdog_problems_and_recovery(tmp_path):
    folder = tmp_path
    (folder / "brief_last_sent.txt").write_text("2026-12-02", encoding="utf-8")
    now = ny(10, 0).astimezone(timezone.utc)
    problems = watchdog.schedule_problems(now, folder, recorder_age=12, local_now=ny(10, 0))
    assert set(problems) == {"recorder", "brief"}
    tasks = [watchdog.TaskInfo("TradingQuant - Narrativa del dia", "Ready", 1, ny(12, 30)),
             watchdog.TaskInfo("TradingQuant - Grabador sesion NY", "Running", 267009, ny(9, 15))]
    assert list(watchdog.task_problems(tasks)) == ["task:Narrativa del dia"]

    sent = []
    store = folder / "state.json"
    message, _ = watchdog.run(now, send=lambda t: sent.append(t) or 1, store=store, problems=problems)
    assert message.startswith("🚨 VIGILANTE") and len(sent) == 1
    assert watchdog.run(now, send=lambda t: sent.append(t) or 1, store=store, problems=problems)[0] == ""
    message, _ = watchdog.run(now, send=lambda t: sent.append(t) or 1, store=store, problems={"brief": problems["brief"]})
    assert message.startswith("✅ Resuelto") and "grabador" in message


def test_watchdog_weekend_is_quiet(tmp_path):
    saturday = datetime(2026, 12, 5, 12, 0, tzinfo=NY).astimezone(timezone.utc)
    assert watchdog.schedule_problems(saturday, tmp_path, recorder_age=999) == {}


# ---------------------------------------------------------------- H10

def _bars(day, n=390, start=7000.0, step=0.1):
    out, price = [], start
    for i in range(n):
        t = datetime(day.year, day.month, day.day, 9, 30, tzinfo=NY) + __import__("datetime").timedelta(minutes=i)
        out.append(Bar(t, price, price + 1, price - 1, price + step, 100))
        price += step
    return out


def test_h10_first_snapshot_and_days():
    rows = [("ES", datetime(2026, 12, 3, 14, 40), "positive", "robust", 20.0),   # 09:40 NY
            ("ES", datetime(2026, 12, 3, 14, 50), "negative", "robust", 30.0),   # later: ignored
            ("ES", datetime(2026, 12, 4, 16, 0), "negative", "robust", 30.0)]    # 11:00 NY: outside 09:30-10:00
    snaps = rs.first_snapshots(rows)
    assert snaps == {("ES", date(2026, 12, 3)): ("positive", "robust", 20.0)}
    days = rs.regime_days(snaps, {"ES": {date(2026, 12, 3): _bars(date(2026, 12, 3))}})
    assert abs(days[0].range_ratio - (7000 + 389 * 0.1 + 1 - 6999) / 40) < 0.002
    report = rs.evaluate_h10(days)
    assert report.cells[0].verdict.startswith("acumulando: 1/20")


def test_h10_tests_when_enough_days():
    days = [rs.RegimeDay("ES", date(2026, 1, 1), "positive", None, 20, 0.5 + i * 0.001, 0.2) for i in range(20)]
    days += [rs.RegimeDay("ES", date(2026, 1, 2), "negative", None, 20, 1.5 + i * 0.001, 0.6) for i in range(20)]
    cell = rs.evaluate_h10(days).cells[0]
    assert cell.p_value < 0.001 and cell.verdict.startswith("APRUEBA")


# ---------------------------------------------------------------- H11

def test_zone_paths_add_ib_levels_after_1030():
    day = date(2026, 3, 2)
    rth = [Bar(datetime(2026, 3, 2, 9, 30, tzinfo=NY) + __import__("datetime").timedelta(minutes=15 * i),
               100, 101, 99, 100, 10) for i in range(26)]
    at_open = [Level(110.0, "estructura", "Máx. ayer"), Level(111.0, "volumen", "VAH ayer")]
    ib = [Level(105.0, "estructura", "IB alto"), Level(95.0, "estructura", "IB bajo")]
    paths = rs.zone_paths(rth, at_open, ib, tolerance=2.0)
    scores = sorted(score for score, _ in paths)
    assert scores == [1, 1, 2]
    ib_path = next(p for s, p in paths if s == 1 and np.nanmax(p) == 105.0)
    assert np.isnan(ib_path[:4]).all() and not np.isnan(ib_path[4:]).any()
    assert day.weekday() == 0
