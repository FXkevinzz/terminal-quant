"""Tests for Point-in-Time Backtest Engine."""
from datetime import date, timedelta
import pandas as pd

from app.backtest.engine import BacktestEngine, BacktestConfig


def _make_sample_session_data(n: int = 50) -> pd.DataFrame:
    base = date(2026, 9, 1)
    rows = []
    price = 7000.0
    for i in range(n):
        d = base + timedelta(days=i)
        is_bullish = (i % 2 == 0)
        open_p = price
        if is_bullish:
            high_p = open_p + 30.0
            low_p = open_p - 10.0
            close_p = open_p + 20.0
            bias = 40.0
            entry = open_p + 2.0
            stop = open_p - 15.0
            target = open_p + 25.0
        else:
            high_p = open_p + 10.0
            low_p = open_p - 30.0
            close_p = open_p - 20.0
            bias = -40.0
            entry = open_p - 2.0
            stop = open_p + 15.0
            target = open_p - 25.0

        rows.append({
            "date": d.isoformat(),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "bias_score": bias,
            "entry_level": entry,
            "stop_level": stop,
            "target_level": target,
            "gamma_regime": "positive" if i % 2 == 0 else "negative",
            "vix": 20.0 + (i % 10),
        })
        price = close_p
    return pd.DataFrame(rows)


class TestBacktestEngine:
    def test_empty_dataset(self):
        engine = BacktestEngine()
        result = engine.run(pd.DataFrame())
        assert result.total_trades == 0
        assert result.win_rate == 0.0

    def test_basic_backtest_execution(self):
        df = _make_sample_session_data(40)
        config = BacktestConfig(slippage_pts=0.5, commission_per_trade=1.25)
        engine = BacktestEngine(config)
        result = engine.run(df)

        assert result.total_trades > 0
        assert 0.0 <= result.win_rate <= 1.0
        assert len(result.equity_curve) == result.total_trades + 1
        assert result.in_sample_trades > 0
        assert result.out_of_sample_trades > 0
        assert result.in_sample_trades + result.out_of_sample_trades == result.total_trades

    def test_holdout_ratio_split(self):
        df = _make_sample_session_data(50)
        config = BacktestConfig(holdout_ratio=0.20)
        engine = BacktestEngine(config)
        result = engine.run(df)

        # ~20% should be out of sample
        oos_ratio = result.out_of_sample_trades / result.total_trades
        assert 0.15 <= oos_ratio <= 0.25

    def test_regime_filtering(self):
        df = _make_sample_session_data(40)
        config = BacktestConfig(regime_filter="negative")
        engine = BacktestEngine(config)
        result = engine.run(df)

        assert result.total_trades > 0
        for t in result.trades:
            assert t.regime == "negative"

    def test_slippage_reduces_pnl(self):
        df = _make_sample_session_data(20)
        res_no_slip = BacktestEngine(BacktestConfig(slippage_pts=0.0)).run(df)
        res_with_slip = BacktestEngine(BacktestConfig(slippage_pts=2.0)).run(df)

        assert res_with_slip.total_net_pnl_pts < res_no_slip.total_net_pnl_pts
