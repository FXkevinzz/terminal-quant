from datetime import datetime, timedelta, timezone

import pytest

from app.quant import signal_journal
from app.quant.strategies import MarketBar, StrategySignal
from app.quant.strategy_backtest import (
    CostModel,
    _BarIndex,
    run_strategy_backtest,
    simulate_trade,
    summarize,
)
from app.storage import db

START = datetime(2026, 11, 2, 14, 30, tzinfo=timezone.utc)
STEP = timedelta(minutes=15)


def _bars(symbol, closes, start=START):
    bars = []
    previous = closes[0]
    for index, close in enumerate(closes):
        open_price = previous
        bars.append(
            MarketBar(
                symbol=symbol,
                timestamp=start + STEP * index,
                open=open_price,
                high=max(open_price, close) + 0.5,
                low=min(open_price, close) - 0.5,
                close=close,
            )
        )
        previous = close
    return bars


def _signal(direction="long", symbol="NQ", strategy="breakout", metrics=None):
    return StrategySignal(
        strategy=strategy,
        direction=direction,
        title="t",
        message="m",
        symbol=symbol,
        updated_at=START,
        metrics=metrics,
    )


def test_cost_model_round_trip_in_points():
    costs = CostModel(slippage_ticks_per_side=1, commission_usd_per_side=2.0)
    # 2 sides x 1 tick x 0.25 + 2 x $2 / $20 per point.
    assert costs.round_trip_points("NQ") == pytest.approx(0.5 + 0.2)
    assert costs.round_trip_points("ES") == pytest.approx(0.5 + 0.08)


def test_trade_fills_at_next_bar_open_without_look_ahead():
    closes = [100.0, 101.0, 105.0, 106.0, 110.0, 111.0]
    index = _BarIndex(_bars("NQ", closes))
    costs = CostModel(slippage_ticks_per_side=0, commission_usd_per_side=0)

    trade = simulate_trade(index, _signal(), START, holding_bars=2, costs=costs)

    assert trade is not None
    # Signal on bar 0 -> entry at bar 1 open (=100, bar 0 close), exit bar 2 close.
    assert trade.entry_time == START + STEP
    assert trade.net_points == pytest.approx(105.0 - 100.0)
    assert trade.gross_bps == pytest.approx(500.0)

    short = simulate_trade(index, _signal("short"), START, holding_bars=2, costs=costs)
    assert short.net_points == pytest.approx(-5.0)


def test_trade_is_skipped_when_holding_period_is_incomplete():
    index = _BarIndex(_bars("NQ", [100.0, 101.0, 102.0]))
    assert simulate_trade(index, _signal(), START + STEP, 4, CostModel()) is None


def test_pairs_trade_is_beta_weighted_spread():
    nq = _bars("NQ", [100.0, 100.0, 110.0])
    es = _bars("ES", [100.0, 100.0, 104.0])
    index = _BarIndex(nq + es)
    costs = CostModel(slippage_ticks_per_side=0, commission_usd_per_side=0)
    signal = _signal("long", "NQ/ES", "pairs_trading", {"beta": 1.5})

    trade = simulate_trade(index, signal, START, holding_bars=2, costs=costs)

    # Long NQ +10% (1000 bps) minus 1.5 x ES +4% (600 bps).
    assert trade.gross_bps == pytest.approx(1000 - 600)
    assert trade.net_points is None


def test_replay_does_not_overlap_positions_and_counts_costs():
    # A steady uptrend with range expansion triggers the breakout repeatedly.
    closes = [100.0 + index * 0.1 for index in range(30)]
    for index in range(21, 30):
        closes[index] = closes[index - 1] + 5
    bars = _bars("NQ", closes)

    result = run_strategy_backtest(bars, holding_bars=3, strategies=("breakout",))

    trades = result.trades
    assert trades
    for previous, current in zip(trades, trades[1:]):
        assert current.entry_time >= previous.exit_time
    assert all(trade.cost_bps > 0 for trade in trades)
    assert all(trade.net_bps == pytest.approx(trade.gross_bps - trade.cost_bps) for trade in trades)
    assert result.stats["breakout"].trades == len(trades)


def test_summary_flags_small_samples_and_reports_intervals():
    closes = [100.0 + index * 0.1 for index in range(30)]
    for index in range(21, 30):
        closes[index] = closes[index - 1] + 5
    result = run_strategy_backtest(_bars("NQ", closes), holding_bars=1, strategies=("breakout",))

    stats = result.stats["breakout"]
    assert "muestra insuficiente" in stats.verdict
    low, high = stats.hit_rate_ci_95
    assert low <= stats.hit_rate <= high

    empty = summarize("x", [])
    assert empty.trades == 0 and empty.verdict == "sin operaciones"


def test_replay_warns_when_data_is_missing():
    result = run_strategy_backtest([], strategies=("breakout",))
    assert result.trades == []
    assert any("No hay barras" in warning for warning in result.warnings)


def test_signal_journal_records_once_and_evaluates_by_confirmation(tmp_path):
    sqlite_path = tmp_path / "app.db"
    bars = _bars("NQ", [100.0, 100.0, 104.0, 108.0, 112.0, 116.0])
    history = bars[:2]  # the live engine saw only the first two bars
    long_setup = _signal("long")
    unconfirmed = long_setup.model_copy(update={"direction": "alert"})

    assert signal_journal.record_signals([long_setup], [unconfirmed], history, path=sqlite_path) == 1
    # Same bar seen again: no duplicate; a later confirmation upgrades it.
    assert signal_journal.record_signals([long_setup], [unconfirmed], history, path=sqlite_path) == 0
    assert signal_journal.record_signals([long_setup], [long_setup], history, path=sqlite_path) == 1

    report = signal_journal.evaluate_journal(
        bars,
        holding_bars=2,
        costs=CostModel(slippage_ticks_per_side=0, commission_usd_per_side=0),
        path=sqlite_path,
    )

    assert len(report["entries"]) == 1
    entry = report["entries"][0]
    assert entry["confirmed"] is True
    assert entry["status"] == "evaluated"
    # Signal bar = bar 1 -> entry bar 2 open (100), exit bar 3 close (108).
    assert entry["net_points"] == pytest.approx(8.0)
    summary = report["summary"]["breakout"]
    assert summary["confirmed"].trades == 1
    assert summary["unconfirmed"].trades == 0


def test_init_storage_creates_signal_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "SQLITE_DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(db, "DUCKDB_PATH", tmp_path / "h.duckdb")
    monkeypatch.setattr(db, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(db, "CLEAN_DIR", tmp_path / "clean")
    db.init_storage()
    report = signal_journal.evaluate_journal([], path=tmp_path / "app.db")
    assert report["entries"] == [] and report["pending"] == 0
