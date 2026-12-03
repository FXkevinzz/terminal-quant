import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import duckdb
import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ingest.atas_live_provider import (
    AtasLiveProvider,
    AtasReadOnlyViolation,
    parse_big_trades,
    parse_option_chain,
)
from app.quant.atas_live import AtasLiveService, build_dashboard, session_stats
from app.quant.options_exposure import black76_price

NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)
EXPIRY = (NOW + timedelta(days=5)).date().isoformat()


def _bars_payload(count=30, price=7300.0):
    start = NOW - timedelta(minutes=count - 1)
    rows = [
        [(start + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%S.1234567"),
         price, price + 1, price - 1, price + 0.25, 100.0, 10.0 if i % 2 else -4.0]
        for i in range(count)
    ]
    return {
        "columns": ["time", "open", "high", "low", "close", "volume", "delta"],
        "bars": rows,
        "instrument": {"code": "ES", "securityId": "#ESZ6@CME"},
        "dataSource": {"type": "Rithmic", "isDelayed": False},
    }


def _chain_payload(forward=7300.25):
    t = 5 / 365
    rows = []
    for strike in range(7200, 7405, 25):
        call = black76_price(forward, strike, t, 0.17, True)
        put = black76_price(forward, strike, t, 0.17, False)
        rows.append([float(strike), None, None, call, 10.0, 900.0 if strike >= 7350 else 100.0,
                     None, None, put, 12.0, 900.0 if strike <= 7250 else 100.0])
    columns = ["strike", "callBid", "callAsk", "callLast", "callVolume", "callOi",
               "putBid", "putAsk", "putLast", "putVolume", "putOi"]
    return {
        "series": [
            {"code": "ESZ6 W", "expiration": EXPIRY, "type": "Weekly", "underlyingContract": "ESZ6",
             "withheld": {"fields": ["callIv", "underlying"]}, "columns": columns, "rows": rows},
            {"code": "ESH7 W", "expiration": EXPIRY, "type": "Weekly", "underlyingContract": "ESH7",
             "columns": columns, "rows": rows},
        ]
    }


RESPONSES = {
    "workspace_get_overview": {
        "modules": [
            {"id": "chart1", "typeKey": "Chart", "timeFrame": "1m", "instrument": {"code": "ES"}},
            {"id": "chart30", "typeKey": "Chart", "timeFrame": "30m", "instrument": {"code": "ES"}},
            {"id": "board", "typeKey": "OptionsBoard", "instrument": {"code": "ES"}},
        ]
    },
    ("module_get_details", "chart1"): {"indicators": [{"id": "i1", "typeKey": "BigTrades"}]},
    ("module_get_details", "chart30"): {
        "indicators": [
            {"id": "i2", "typeKey": "HedgePressure"},
            {"id": "i3", "typeKey": "MarketProfiliesSettings"},
        ]
    },
    "chart_get_bars": _bars_payload(),
    ("indicators_get_values", "i1"): {
        "bars": [{"time": NOW.strftime("%Y-%m-%dT%H:%M:%S"), "Price selections": [
            {"minPrice": 7300.0, "maxPrice": 7300.5, "value": 150.0, "tooltip": "BigTrades\r\n[buy] 150 lots"},
            {"minPrice": 7299.0, "maxPrice": 7299.0, "value": 90.0, "tooltip": "[sell] 90 lots"},
        ]}]
    },
    ("indicators_get_values", "i2"): {
        "columns": ["time", "MM delta change", "Moving average", "Part from price moves",
                    "Part from client trades and time", "Zero line"],
        "bars": [[NOW.strftime("%Y-%m-%dT%H:%M:%S"), 500.0, 100.0, -200.0, 700.0, 0.0]],
    },
    ("indicators_get_values", "i3"): {
        "profiles": [{"from": "a", "to": "b", "isComplete": False, "volume": 10.0, "delta": 2.0,
                      "poc": {"price": 7301.0}, "valueArea": {"high": 7310.0, "low": 7290.0},
                      "levels": [{"price": 7301.0, "volume": 5.0, "delta": 1.0}]}]
    },
    "options_get_chain": _chain_payload(),
}


class FakeClient:
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        key = (name, arguments.get("moduleId")) if name == "module_get_details" else (
            (name, arguments.get("indicatorId")) if name == "indicators_get_values" else name
        )
        return SimpleNamespace(is_error=False, structured_content=RESPONSES[key], content=[])


class FakeMcp:
    def __init__(self):
        self.client = FakeClient()

    @asynccontextmanager
    async def _connected_client(self):
        yield self.client


def _collect(symbol="ES"):
    mcp = FakeMcp()
    snapshot = asyncio.run(AtasLiveProvider(mcp).collect(symbol))
    return snapshot, mcp.client.calls


def test_collect_reads_every_section_with_read_only_tools():
    snapshot, calls = _collect()

    assert snapshot["connected"] is True
    assert snapshot["errors"] == {}
    assert len(snapshot["bars"]) == 30
    assert snapshot["hedge_pressure"][-1]["from_flow"] == 700.0
    assert snapshot["volume_profile"]["poc"] == 7301.0
    assert [trade["side"] for trade in snapshot["big_trades"]] == ["buy", "sell"]
    # Only the ESZ6 series (the chart's contract) is used; ESH7 is skipped.
    assert snapshot["options_meta"]["skipped_series"] == ["ESH7 W"]
    assert len(snapshot["option_quotes"]) == 18
    assert set(calls) <= {
        "workspace_get_overview", "module_get_details", "chart_get_bars",
        "indicators_get_values", "options_get_chain",
    }


def test_read_only_guard_refuses_trading_tools():
    with pytest.raises(AtasReadOnlyViolation):
        asyncio.run(AtasLiveProvider._call(FakeClient(), "orders_place", {}))


def test_missing_board_and_indicators_are_reported_not_fatal():
    saved = RESPONSES["workspace_get_overview"]
    RESPONSES["workspace_get_overview"] = {"modules": [saved["modules"][0]]}
    try:
        snapshot, _ = _collect()
    finally:
        RESPONSES["workspace_get_overview"] = saved
    assert snapshot["bars"]
    assert "options" in snapshot["errors"]
    assert "hedge_pressure" in snapshot["errors"]


def test_dashboard_builds_exposure_session_and_warnings():
    snapshot, _ = _collect()
    dashboard = build_dashboard(snapshot)

    exposure = dashboard["exposure"]
    assert exposure is not None
    assert exposure["call_wall_oi"] >= 7350 and exposure["put_wall_oi"] <= 7250
    assert exposure["options_used"] == 18
    assert dashboard["session"]["volume"] > 0
    assert dashboard["big_trades_summary"] == {"buy_volume": 150.0, "sell_volume": 90.0, "count": 2}
    assert any("Black-76" in warning for warning in dashboard["warnings"])
    assert dashboard["stale"] is False


def test_session_stats_start_at_globex_open():
    # 17:30 and 18:30 New York in December (UTC-5): only the second is in the new session.
    before = int(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc).timestamp())
    after = int(datetime(2026, 12, 1, 23, 30, tzinfo=timezone.utc).timestamp())
    bars = [
        {"time": before, "open": 1, "high": 2, "low": 1, "close": 2, "volume": 10, "delta": 5},
        {"time": after, "open": 2, "high": 3, "low": 2, "close": 3, "volume": 20, "delta": -3},
    ]
    stats = session_stats(bars)
    assert stats["cvd"] == -3
    assert stats["volume"] == 20


def test_service_records_once_per_bar(tmp_path):
    service = AtasLiveService(AtasLiveProvider(FakeMcp()), db_path=tmp_path / "live.duckdb")

    first = asyncio.run(service.get("ES", force=True))
    asyncio.run(service.get("ES", force=True))  # same last bar: not recorded twice

    with duckdb.connect(str(tmp_path / "live.duckdb"), read_only=True) as connection:
        flow = connection.execute("SELECT symbol, last_price, hedge_from_flow FROM atas_flow").fetchall()
        levels = connection.execute("SELECT COUNT(*), MAX(regime) FROM atas_gex_levels").fetchone()
        strikes = connection.execute("SELECT COUNT(*) FROM atas_gex_strikes").fetchone()[0]
    assert flow == [("ES", first["last_price"], 700.0)]
    assert levels[0] == 1 and levels[1] in ("positive", "negative")
    assert strikes == len(first["exposure"]["strikes"])


def test_option_chain_parser_converts_iv_percent():
    payload = {"series": [{"code": "X", "expiration": EXPIRY, "underlyingContract": "ESZ6",
                           "columns": ["strike", "callOi", "callIv"], "rows": [[7300.0, 5.0, 18.5]]}]}
    quotes, meta = parse_option_chain(payload, "ESZ6")
    assert quotes[0].iv == pytest.approx(0.185)
    assert meta["series"][0]["expiration"] == EXPIRY


def test_big_trades_without_side_keep_none():
    payload = {"bars": [{"time": "2026-11-27T18:12:00", "Price selections": [
        {"minPrice": 1.0, "maxPrice": 3.0, "value": 5.0, "tooltip": "no side"}]}]}
    assert parse_big_trades(payload) == [
        {"time": int(datetime(2026, 11, 27, 18, 12, tzinfo=timezone.utc).timestamp()),
         "price": 2.0, "size": 5.0, "side": None}
    ]


def test_live_dashboard_endpoint(monkeypatch, tmp_path):
    service = AtasLiveService(AtasLiveProvider(FakeMcp()), record=False)
    monkeypatch.setattr(api_main, "atas_live_service", service)
    client = TestClient(api_main.app)

    response = client.get("/api/atas/live-dashboard?symbol=ES")

    assert response.status_code == 200
    data = response.json()
    assert data["symbol"] == "ES"
    assert data["exposure"]["gamma_flip"] is None or data["exposure"]["gamma_flip"] > 0
    assert client.get("/api/atas/live-dashboard?symbol=BTC").status_code == 422


def test_recorder_archives_raw_chain_and_v2_levels(tmp_path):
    service = AtasLiveService(AtasLiveProvider(FakeMcp()), db_path=tmp_path / "live.duckdb")
    asyncio.run(service.get("ES", force=True))
    with duckdb.connect(str(tmp_path / "live.duckdb"), read_only=True) as connection:
        chain = connection.execute("SELECT COUNT(*), MIN(open_interest) FROM atas_option_chain").fetchone()
        level = connection.execute(
            "SELECT regime_confidence, snapshot_kind, front_expiry_share FROM atas_gex_levels"
        ).fetchone()
    assert chain[0] > 0 and chain[1] > 0
    assert level[0] in ("robust", "ambiguous", "unknown") and level[1] == "live"
    assert level[2] == pytest.approx(1.0)


def test_daily_snapshot_records_even_when_stale(tmp_path):
    from app.quant.atas_live import record_daily_snapshot

    result = asyncio.run(record_daily_snapshot("ES", AtasLiveProvider(FakeMcp()), tmp_path / "d.duckdb"))
    assert result["recorded"] and result["options"] > 0
    with duckdb.connect(str(tmp_path / "d.duckdb"), read_only=True) as connection:
        assert connection.execute("SELECT snapshot_kind FROM atas_gex_levels").fetchone() == ("daily",)


def test_board_matches_continuous_and_dated_contract_codes():
    from app.ingest.atas_live_provider import _is_symbol

    assert _is_symbol("NQ", "NQ") and _is_symbol("NQZ6", "NQ") and _is_symbol("NQH27", "NQ")
    assert not _is_symbol("MNQZ6", "NQ") and not _is_symbol("ESZ6", "NQ") and not _is_symbol("NQZ6X", "NQ")
