from datetime import date

import duckdb
from fastapi.testclient import TestClient

from app.api import main as api_main
from tests.fixtures.sample_briefing_context import (
    get_golden_briefing_context_20261106,
)


client = TestClient(api_main.app)


def test_price_chart_returns_explicit_spx_demo_bars(monkeypatch):
    context = get_golden_briefing_context_20261106()
    spx = context.instruments["SPX"]
    context.instruments["SPX"] = spx.model_copy(
        update={
            "max_pain": 7620.0,
            "max_pain_expiry": date(2026, 11, 20),
        }
    )
    monkeypatch.setattr(api_main, "CURRENT_CONTEXT", context)

    response = client.get(
        "/api/price-chart?symbol=SPX&interval_seconds=900&limit=102&demo=true"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "synthetic_demo"
    assert len(payload["bars"]) == 102
    assert payload["bars"] == sorted(payload["bars"], key=lambda bar: bar["time"])
    assert payload["levels"]["call_wall"] == 7475.0
    assert payload["levels"]["put_wall"] == 7350.0
    assert payload["levels"]["gamma_flip"] == 7439.0
    assert payload["levels"]["max_pain"] == 7620.0
    assert all(
        bar["high"] >= max(bar["open"], bar["close"])
        and bar["low"] <= min(bar["open"], bar["close"])
        for bar in payload["bars"]
    )


def test_price_chart_loads_ohlc_from_duckdb(tmp_path, monkeypatch):
    database_path = tmp_path / "historical.duckdb"
    connection = duckdb.connect(str(database_path))
    try:
        connection.execute(
            """
            CREATE TABLE market_bars (
                symbol VARCHAR,
                bar_timestamp TIMESTAMP,
                bar_interval_seconds INTEGER,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE
            )
            """
        )
        connection.execute(
            """
            INSERT INTO market_bars VALUES
            ('SPX', '2026-11-13 14:30:00', 900, 7366, 7370, 7360, 7368),
            ('SPX', '2026-11-13 14:45:00', 900, 7368, 7375, 7365, 7372)
            """
        )
    finally:
        connection.close()

    monkeypatch.setattr(api_main, "DUCKDB_PATH", database_path)
    monkeypatch.setattr(
        api_main, "CURRENT_CONTEXT", get_golden_briefing_context_20261106()
    )

    response = client.get(
        "/api/price-chart?symbol=SPX&interval_seconds=900&limit=2"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "duckdb"
    assert [bar["close"] for bar in payload["bars"]] == [7368.0, 7372.0]


def test_price_chart_accepts_reference_price_for_spy_demo():
    response = client.get(
        "/api/price-chart?symbol=SPY&interval_seconds=900&limit=1"
        "&reference_price=500&demo=true"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["symbol"] == "SPY"
    assert payload["source"] == "synthetic_demo"
    assert payload["bars"][0]["open"] == 500.0
