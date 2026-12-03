import asyncio
import logging
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ingest.atas_mcp_provider import (
    AtasMcpAuthenticationError,
    AtasMcpUnavailableError,
)
from app.quant.atas_analyzer import evaluate_order_flow_bias
from app.quant.strategies import (
    StrategySignal,
    apply_atas_confirmation,
    generate_live_order_flow_signal,
)


client = TestClient(api_main.app)


def _signal(
    *,
    strategy="seasonality",
    direction="long",
    symbol="ES",
):
    return StrategySignal(
        strategy=strategy,
        direction=direction,
        title="Historical setup",
        message="Context from DuckDB.",
        symbol=symbol,
        updated_at=datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc),
    )


def _snapshot(symbol, *, cvd, bid_size, ask_size):
    return {
        "symbol": symbol,
        "quote": {"symbol": symbol, "last": 100.0},
        "dom": {
            "symbol": symbol,
            "bids": [{"price": 99.75, "size": bid_size}],
            "asks": [{"price": 100.0, "size": ask_size}],
        },
        "cvd": {"symbol": symbol, "cvd": cvd},
        "symbol_scoped": {"quote": True, "dom": True, "cvd": True},
        "errors": {},
    }


def _install_fake_provider(monkeypatch, *, snapshots=None, quote=None, error=None):
    calls = {}

    class FakeProvider:
        async def get_market_snapshots(self, symbols):
            calls["symbols"] = symbols
            if error is not None:
                raise error
            return snapshots or {}

        async def get_quote(self, symbol=None):
            calls["quote_symbol"] = symbol
            if error is not None:
                raise error
            return quote

    latest_snapshots = dict(snapshots or {})
    if quote is not None:
        symbol = str(quote.get("symbol", "ES")).upper()
        latest_snapshots[symbol] = {
            "symbol": symbol,
            "quote": quote,
            "dom": None,
            "cvd": None,
            "errors": {},
            "symbol_scoped": {},
        }

    class FakeAnalyzer:
        def __init__(self):
            self.latest_snapshots = latest_snapshots
            self.connection_error = str(error) if error is not None else None

        def summary(self):
            symbols = {}
            for symbol in ("ES", "NQ"):
                snapshot = self.latest_snapshots.get(symbol)
                symbols[symbol] = {
                    "quote": snapshot.get("quote") if snapshot else None,
                    "dom": snapshot.get("dom") if snapshot else None,
                    "cvd": snapshot.get("cvd") if snapshot else None,
                    "bias": evaluate_order_flow_bias(snapshot),
                    "error": None if snapshot else f"No hay lectura para {symbol}.",
                }
            return {
                "connected": self.connection_error is None,
                "checked_at": None,
                "error": self.connection_error,
                "symbols": symbols,
            }

    monkeypatch.setattr(api_main, "AtasMcpProvider", FakeProvider)
    monkeypatch.setattr(api_main, "atas_analyzer", FakeAnalyzer())
    return calls


def test_atas_status_returns_connection_and_quote(monkeypatch):
    calls = _install_fake_provider(
        monkeypatch,
        quote={"symbol": "NQ", "last": 21000.0},
    )

    response = client.get("/api/atas/status?symbol=NQ")

    assert response.status_code == 200
    assert response.json()["connected"] is True
    assert response.json()["status"] == "connected"
    assert response.json()["quote"] == {"symbol": "NQ", "last": 21000.0}
    assert calls["quote_symbol"] == "NQ"


def test_atas_live_returns_normalized_quote(monkeypatch):
    _install_fake_provider(
        monkeypatch,
        quote={
            "symbol": "ES",
            "last": 6000.0,
            "best_bid": 5999.75,
            "best_ask": 6000.0,
            "cumulative_bids_volume": 120,
            "cumulative_asks_volume": 145,
            "cvd": 25,
        },
    )

    response = client.get("/api/atas/live?symbol=ES")

    assert response.status_code == 200
    assert response.json()["connected"] is True
    assert response.json()["symbol"] == "ES"
    assert response.json()["last"] == 6000.0
    assert response.json()["best_bid"] == 5999.75
    assert response.json()["best_ask"] == 6000.0
    assert response.json()["cvd"] == 25


def test_atas_status_reports_authentication_failure_without_token(monkeypatch):
    _install_fake_provider(
        monkeypatch,
        error=AtasMcpAuthenticationError("ATAS MCP rechazó el token."),
    )

    response = client.get("/api/atas/status")

    assert response.status_code == 200
    assert response.json()["connected"] is False
    assert response.json()["error"]["code"] == "authentication_error"
    assert "token" in response.json()["error"]["message"]


def test_startup_logs_token_presence_without_logging_token(monkeypatch, caplog):
    monkeypatch.setattr(api_main, "load_atas_mcp_environment", lambda: True)

    async def idle_analyzer():
        await asyncio.Future()

    monkeypatch.setattr(api_main.atas_analyzer, "run", idle_analyzer)
    with caplog.at_level(logging.INFO):
        with TestClient(api_main.app):
            pass

    assert "ATAS_MCP_TOKEN disponible" in caplog.text
    assert "ATAS_MCP_TOKEN=" not in caplog.text


def test_historical_signal_stays_directional_when_live_gate_confirms(monkeypatch):
    signal = _signal()
    _install_fake_provider(
        monkeypatch,
        snapshots={"ES": _snapshot("ES", cvd=15, bid_size=8, ask_size=3)},
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [signal])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    returned = response.json()["signals"][0]
    assert returned["direction"] == "long"
    assert "Confirmación ATAS MCP" in returned["message"]


def test_live_order_flow_uses_rithmic_fields_without_historical_setup(monkeypatch):
    snapshot = {
        "symbol": "ES",
        "quote": {
            "instrument": {"code": "ES"},
            "lastTrade": {"price": 6000.0},
            "bestBid": {"price": 5999.75, "volume": 8},
            "bestAsk": {"price": 6000.0, "volume": 5},
            "cumulativeBidsVolume": 120,
            "cumulativeAsksVolume": 145,
        },
        "dom": {
            "instrument": {"code": "ES"},
            "bids": [{"price": 5999.75, "volume": 8}],
            "asks": [{"price": 6000.0, "volume": 5}],
        },
        "symbol_scoped": {"quote": True, "dom": True},
        "errors": {},
    }
    _install_fake_provider(monkeypatch, snapshots={"ES": snapshot})
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    returned = response.json()["signals"]
    assert len(returned) == 1
    assert returned[0]["strategy"] == "order_flow"
    assert returned[0]["direction"] == "alert"
    assert returned[0]["symbol"] == "ES"
    assert "CVD +25" in returned[0]["message"]
    assert "DOM comprador" in returned[0]["message"]


def test_live_order_flow_is_absent_when_cvd_and_dom_are_balanced():
    signal = generate_live_order_flow_signal(
        "ES",
        _snapshot("ES", cvd=0, bid_size=5, ask_size=5),
    )

    assert signal is None


def test_strict_gate_accepts_rithmic_quote_and_dom_fields():
    signal = _signal(direction="long")
    snapshot = {
        "quote": {
            "instrument": {"code": "ES"},
            "lastTrade": {"price": 6000.0},
            "bestBid": {"price": 5999.75, "volume": 8},
            "bestAsk": {"price": 6000.0, "volume": 5},
        },
        "cvd": {
            "symbol": "ES",
            "cvd": 25,
            "source": "cumulative_volume_difference",
        },
        "dom": {
            "instrument": {"code": "ES"},
            "bids": [{"price": 5999.75, "volume": 8}],
            "asks": [{"price": 6000.0, "volume": 5}],
        },
        "symbol_scoped": {"quote": True, "cvd": True, "dom": True},
        "errors": {},
    }

    confirmed = apply_atas_confirmation([signal], {"ES": snapshot})

    assert confirmed[0].direction == "long"
    assert "Confirmación ATAS MCP" in confirmed[0].message


def test_quiet_market_returns_no_live_signal(monkeypatch):
    _install_fake_provider(
        monkeypatch,
        snapshots={"ES": _snapshot("ES", cvd=0, bid_size=5, ask_size=5)},
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    assert response.json()["signals"] == []
    assert response.json()["market_data_error"] is None


def test_missing_nq_snapshot_does_not_make_es_market_data_error(monkeypatch):
    _install_fake_provider(
        monkeypatch,
        snapshots={"ES": _snapshot("ES", cvd=15, bid_size=8, ask_size=3)},
    )
    signal = _signal(symbol="NQ")
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [signal])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    result = response.json()
    assert result["market_data_error"] is None
    assert result["symbol_errors"]["NQ"] == ["No hay lectura para NQ."]
    assert result["signals"][0]["direction"] == "alert"


def test_live_market_error_is_exposed_even_without_historical_signals(monkeypatch):
    _install_fake_provider(
        monkeypatch,
        error=AtasMcpUnavailableError("ATAS MCP no está accesible."),
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    assert response.json()["signals"] == []
    assert response.json()["market_data_error"] == "ATAS MCP no está accesible."


def test_historical_signal_becomes_yellow_alert_if_cvd_or_dom_disagrees(monkeypatch):
    signal = _signal()
    _install_fake_provider(
        monkeypatch,
        snapshots={"ES": _snapshot("ES", cvd=-15, bid_size=3, ask_size=8)},
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [signal])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    returned = response.json()["signals"][0]
    assert returned["direction"] == "alert"
    assert "Esperando Confirmación" in returned["title"]
    assert "CVD no confirma LONG" in returned["message"]
    assert "DOM no confirma LONG" in returned["message"]


def test_pairs_signal_requires_live_confirmation_for_both_legs(monkeypatch):
    signal = _signal(strategy="pairs_trading", symbol="NQ/ES")
    _install_fake_provider(
        monkeypatch,
        snapshots={
            "NQ": _snapshot("NQ", cvd=15, bid_size=8, ask_size=3),
            "ES": _snapshot("ES", cvd=-12, bid_size=3, ask_size=8),
        },
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [signal])

    confirmed_response = client.get("/api/strategies/signals")
    assert confirmed_response.json()["signals"][0]["direction"] == "long"

    _install_fake_provider(
        monkeypatch,
        snapshots={"NQ": _snapshot("NQ", cvd=15, bid_size=8, ask_size=3)},
    )
    waiting_response = client.get("/api/strategies/signals")
    returned = waiting_response.json()["signals"][0]
    assert returned["direction"] == "alert"
    assert "ES: snapshot MCP no disponible" in returned["message"]


def test_unavailable_mcp_keeps_setup_as_alert(monkeypatch):
    signal = _signal()
    _install_fake_provider(
        monkeypatch,
        error=AtasMcpUnavailableError("ATAS MCP no está accesible."),
    )
    monkeypatch.setattr(api_main.strategy_engine, "generate_signals", lambda: [signal])

    response = client.get("/api/strategies/signals")

    assert response.status_code == 200
    returned = response.json()["signals"][0]
    assert returned["direction"] == "alert"
    assert "ATAS MCP no está accesible" in returned["message"]
