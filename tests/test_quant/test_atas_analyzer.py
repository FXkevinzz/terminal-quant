import asyncio

from app.ingest.atas_mcp_provider import AtasMcpUnavailableError
from app.quant.atas_analyzer import AtasAnalyzer, evaluate_order_flow_bias


def test_order_flow_bias_requires_cvd_and_dom_alignment():
    bullish = evaluate_order_flow_bias(
        {
            "cvd": {"cvd": 25},
            "dom": {"bid_size": 8, "ask_size": 3},
        }
    )
    divergent = evaluate_order_flow_bias(
        {
            "cvd": {"cvd": 25},
            "dom": {"bid_size": 3, "ask_size": 8},
        }
    )
    missing = evaluate_order_flow_bias({"cvd": {"cvd": 25}})

    assert bullish["status"] == "aligned"
    assert bullish["label"] == "Sesgo Comprador Fuerte"
    assert bullish["direction"] == "bullish"
    assert divergent["status"] == "divergent"
    assert divergent["label"] == "Indecisión"
    assert missing["status"] == "unavailable"


def test_analyzer_preserves_es_when_nq_snapshot_is_missing():
    es_snapshot = {
        "symbol": "ES",
        "quote": {"symbol": "ES", "last": 6000.0},
        "dom": {"bid_size": 8, "ask_size": 3},
        "cvd": {"cvd": 25},
        "errors": {},
    }

    class FakeProvider:
        async def get_market_snapshots(self, symbols):
            assert symbols == ("ES", "NQ")
            return {
                "ES": es_snapshot,
                "NQ": {
                    "symbol": "NQ",
                    "quote": None,
                    "dom": None,
                    "cvd": None,
                    "errors": {"quote": "NQ quote is unavailable"},
                },
            }

    analyzer = AtasAnalyzer(provider_factory=FakeProvider)
    asyncio.run(analyzer.poll_once())

    assert analyzer.latest_snapshots["ES"] == es_snapshot
    assert analyzer.latest_snapshots["NQ"] is None
    assert analyzer.summary()["symbols"]["ES"]["bias"]["direction"] == "bullish"
    assert "NQ quote is unavailable" in analyzer.summary()["symbols"]["NQ"]["error"]


def test_analyzer_marks_all_symbols_unavailable_after_mcp_disconnect():
    class FakeProvider:
        async def get_market_snapshots(self, _symbols):
            raise AtasMcpUnavailableError("ATAS desconectado.")

    analyzer = AtasAnalyzer(provider_factory=FakeProvider)
    asyncio.run(analyzer.poll_once())

    summary = analyzer.summary()
    assert summary["connected"] is False
    assert summary["symbols"]["ES"]["quote"] is None
    assert summary["symbols"]["NQ"]["quote"] is None
    assert summary["error"] == "ATAS desconectado."
