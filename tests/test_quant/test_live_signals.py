from datetime import date, datetime, timedelta, timezone

import pytest

from app.quant.auction import NEW_YORK, Bar
from app.quant.live_signals import (
    build_live_signals,
    evaluate_ledger,
    ledger_summary,
    no_chase,
    record_signals,
    to_15m,
)
from app.quant.vwap_hvn import (
    active_levels,
    hvn_blocks,
    hvn_clusters,
    levels_with_touches,
    session_vwap,
)

DAY = date(2026, 12, 2)


def _minutes(prices, start=(9, 30), day=DAY, volume=100.0, spread=0.5):
    t0 = datetime(day.year, day.month, day.day, *start, tzinfo=NEW_YORK)
    return [Bar(t0 + timedelta(minutes=i), p, p + spread, p - spread, p, volume) for i, p in enumerate(prices)]


def test_vwap_is_volume_weighted_with_bands():
    bars = [Bar(datetime(2026, 12, 2, 9, 30, tzinfo=NEW_YORK), 100, 100, 100, 100, 100),
            Bar(datetime(2026, 12, 2, 9, 31, tzinfo=NEW_YORK), 110, 110, 110, 110, 300)]
    point = session_vwap(bars)[-1]
    assert point.vwap == pytest.approx(107.5)
    assert point.sd == pytest.approx(((100 * 7.5**2 + 300 * 2.5**2) / 400) ** 0.5)


def test_hvn_clusters_need_width_and_bridge_small_gaps():
    import numpy as np

    prices = np.arange(100, 130, 0.25)
    volume = np.zeros(len(prices))
    volume[40:52] = 100  # 12 ticks of high volume -> one cluster
    volume[46] = 60  # a dip is smoothed / bridged
    volume[100:102] = 100  # 2 ticks only -> too narrow
    clusters = hvn_clusters(prices, volume, 0.25)
    # Smoothing trims one tick at each edge; the cluster stays inside the raw range and >= 5 ticks wide.
    assert len(clusters) == 1 and 110.0 <= clusters[0][0] <= 110.5 and 112.5 <= clusters[0][1] <= 112.75


def test_naked_poc_and_hvn_stay_active_until_touched():
    first = _minutes([100.0] * 30)  # 09:30-10:00 block centred on 100
    later = _minutes([105.0] * 30 + [99.5] * 5, start=(10, 0))  # back to the old POC at 10:30
    bars = first + later
    levels = levels_with_touches(hvn_blocks(bars, 0.25), bars)
    poc = next(lv for lv in levels if lv.kind == "naked_poc" and lv.block_start == first[0].start)
    assert poc.touched_at == later[30].start
    assert poc in active_levels(levels, later[29].start)  # before the touch
    assert poc not in active_levels(levels, later[31].start)


def test_no_chase_blocks_the_chasing_side():
    down = _minutes([100 - 0.1 * i for i in range(40)])
    assert no_chase(down)["blocked"] == "cortos"
    up = _minutes([100 + 0.1 * i for i in range(40)])
    assert no_chase(up)["blocked"] == "largos"
    assert no_chase(down[:10]) is None


def _dashboard(bars):
    return {"bars": [{"time": b.start.timestamp(), "open": b.open, "high": b.high, "low": b.low,
                      "close": b.close, "volume": b.volume} for b in bars]}


def test_live_signals_ib_breakout_with_evidence_and_ledger(tmp_path):
    prior_day = DAY - timedelta(days=1)
    prior = {prior_day: to_15m(_minutes([95 + (i % 10) for i in range(390)], day=prior_day))}
    ib = [100 + (i % 8) * 0.5 for i in range(60)]  # IB 99.5-104
    breakout = [106 + 0.05 * i for i in range(45)]  # closes above the IB
    bars = _minutes(ib + breakout)
    now = bars[-1].start + timedelta(minutes=1)

    class Cell:  # minimal H8-like report
        def __init__(self, setup):
            self.setup, self.symbol, self.passed, self.holdout_passed = setup, "ES", False, None
            self.development = type("D", (), {"trades": 430, "mean_points": -0.02, "hit_rate": 0.47,
                                              "profit_factor": 1.0, "p_value": 0.51, "t": -0.02})()

    report = type("R", (), {"cells": [Cell("A3_ruptura_IB")]})()
    signals = build_live_signals("ES", _dashboard(bars), prior, h8=report, now=now)
    a3 = [s for s in signals.setups if s.setup == "A3_ruptura_IB"]
    assert a3 and a3[0].direction == "largo" and a3[0].evidence_level == "sin_ventaja"
    assert "H8 430 ops" in a3[0].evidence
    assert signals.vwap and signals.vwap["side"] == "por encima"
    assert signals.auction["today"]["ib_complete"]

    path = tmp_path / "ledger.duckdb"
    assert record_signals(signals, path) >= 1
    assert record_signals(signals, path) == 0  # once per day/setup/direction
    later = bars + _minutes([120.0] * 300, start=(11, 15))
    assert evaluate_ledger({"ES": later}, path, now=datetime(2026, 12, 2, 16, 30, tzinfo=NEW_YORK)) >= 1
    summary = [r for r in ledger_summary(path) if r["setup"] == "A3_ruptura_IB"]
    assert summary[0]["closed"] == 1 and summary[0]["mean_points"] > 0


def test_ledger_summary_without_file(tmp_path):
    assert ledger_summary(tmp_path / "none.duckdb") == []


def test_live_signals_endpoint_runs_without_data():
    from fastapi.testclient import TestClient

    from app.api import main as api_main

    data = TestClient(api_main.app).get("/api/signals/live?symbol=ES").json()
    assert data["symbol"] == "ES" and "setups" in data and data["ledger"] == []
    assert datetime.fromisoformat(data["as_of"]).tzinfo is not None
    _ = timezone  # keep import used for clarity of tz-aware checks
