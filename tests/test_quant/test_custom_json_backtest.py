from app.backtest.custom_json_parser import CustomJsonBacktestEngine
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_custom_json_parser_array():
    sample_trades = [
        {"date": "2026-11-01", "symbol": "ES", "side": "BUY", "entry": 7350, "exit": 7380, "pnl": 1500},
        {"date": "2026-11-02", "symbol": "ES", "side": "SELL", "entry": 7400, "exit": 7420, "pnl": -1000},
        {"date": "2026-11-03", "symbol": "ES", "side": "BUY", "entry": 7360, "exit": 7410, "pnl": 2500},
    ]
    res = CustomJsonBacktestEngine.parse_and_evaluate(sample_trades)
    assert res.total_trades == 3
    assert res.winning_trades == 2
    assert res.losing_trades == 1
    assert res.total_net_pnl == 3000
    assert res.win_rate_pct == 66.7
    assert len(res.equity_curve) == 4


def test_custom_json_parser_object_wrapper():
    sample_obj = {
        "platform": "TradingView",
        "trades": [
            {"date": "2026-11-04", "symbol": "NQ", "action": "Long", "pnl": 800},
            {"date": "2026-11-05", "symbol": "NQ", "action": "Short", "pnl": 1200},
        ]
    }
    res = CustomJsonBacktestEngine.parse_and_evaluate(sample_obj)
    assert res.total_trades == 2
    assert res.win_rate_pct == 100.0
    assert res.total_net_pnl == 2000


def test_api_custom_json_backtest():
    payload = {
        "raw_json": '[{"date": "2026-11-06", "symbol": "SPX", "side": "BUY", "pnl": 500}]'
    }
    resp = client.post("/api/backtest/custom-json", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_trades"] == 1
    assert data["total_net_pnl"] == 500
