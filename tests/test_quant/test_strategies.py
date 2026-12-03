from datetime import datetime, timedelta, timezone
import math

import duckdb
import numpy as np
import pytest

from app.quant.strategies import (
    MarketBar,
    QuantStrategyEngine,
    StrategySignal,
    _globex_session_bounds,
    generate_globex_reversal_signal,
    generate_intraday_seasonality_signal,
    generate_order_flow_signal,
    generate_pairs_trading_signal,
    generate_volatility_breakout_signal,
)


def _bar(
    symbol: str,
    timestamp: datetime,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> MarketBar:
    return MarketBar(
        symbol=symbol,
        timestamp=timestamp,
        open=open_price,
        high=high,
        low=low,
        close=close,
    )


def test_globex_strategy_has_no_backend_hourly_pause():
    bounds = _globex_session_bounds(
        datetime(2026, 11, 24, 22, 30, tzinfo=timezone.utc)
    )

    assert bounds[0] < bounds[1]


def test_strategy_engine_handles_empty_or_uninitialized_market_bars(tmp_path):
    db_path = tmp_path / "empty.duckdb"
    with duckdb.connect(str(db_path)) as connection:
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

    assert QuantStrategyEngine(db_path).generate_signals() == []

    uninitialized_db = tmp_path / "uninitialized.duckdb"
    with duckdb.connect(str(uninitialized_db)):
        pass
    assert QuantStrategyEngine(uninitialized_db).generate_signals() == []


def _pair_bars(log_es, log_nq):
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    bars = []
    for index, (es_log, nq_log) in enumerate(zip(log_es, log_nq)):
        timestamp = start + timedelta(minutes=15 * index)
        for symbol, value in (("ES", math.exp(es_log)), ("NQ", math.exp(nq_log))):
            bars.append(
                _bar(
                    symbol,
                    timestamp,
                    open_price=value,
                    high=value * 1.0005,
                    low=value * 0.9995,
                    close=value,
                )
            )
    return bars


def _cointegrated_logs(size=300, seed=11):
    rng = np.random.default_rng(seed)
    log_es = np.log(6800) + np.cumsum(rng.normal(0, 0.001, size))
    noise = [0.0]
    for _ in range(size - 1):
        noise.append(0.6 * noise[-1] + rng.normal(0, 0.0004))
    log_nq = 0.25 + 1.15 * log_es + np.array(noise)
    return log_es, log_nq


def test_pairs_trading_emits_short_spread_signal_when_spread_is_extended():
    log_es, log_nq = _cointegrated_logs()
    log_nq[-1] += 0.004  # ~6 sigma rich NQ versus the fitted spread

    signal = generate_pairs_trading_signal(_pair_bars(log_es, log_nq))

    assert isinstance(signal, StrategySignal)
    assert signal.strategy == "pairs_trading"
    assert signal.direction == "short"
    assert "vende NQ y compra ES" in signal.message
    assert "Engle-Granger" in signal.message
    assert signal.metrics["beta"] == pytest.approx(1.15, abs=0.05)
    assert signal.metrics["z_score"] > 2
    assert signal.metrics["adf_statistic"] < signal.metrics["adf_critical_5pct"]


def test_pairs_trading_stays_silent_without_cointegration():
    rng = np.random.default_rng(5)
    log_es = np.log(6800) + np.cumsum(rng.normal(0, 0.001, 300))
    log_nq = np.log(24000) + np.cumsum(rng.normal(0, 0.0012, 300))
    log_nq[-1] += 0.02

    assert generate_pairs_trading_signal(_pair_bars(log_es, log_nq)) is None


def test_pairs_trading_needs_minimum_sample():
    log_es, log_nq = _cointegrated_logs(size=60)
    log_nq[-1] += 0.004
    assert generate_pairs_trading_signal(_pair_bars(log_es, log_nq)) is None


def test_intraday_seasonality_uses_same_weekday_and_time_slot():
    now = datetime(2027, 1, 26, 15, 7, tzinfo=timezone.utc)
    bars = []
    for weeks_ago in range(1, 10):
        timestamp = now - timedelta(days=7 * weeks_ago)
        bars.append(
            _bar(
                "ES",
                timestamp,
                open_price=100,
                high=100.2,
                low=99.9,
                close=100.1,
            )
        )

    signal = generate_intraday_seasonality_signal(bars, now=now)

    assert signal is not None
    assert signal.strategy == "seasonality"
    assert signal.direction == "long"
    assert signal.metrics["q_value"] <= 0.10


def test_intraday_seasonality_rejects_noise_after_fdr_correction():
    now = datetime(2027, 1, 26, 15, 7, tzinfo=timezone.utc)
    rng = np.random.default_rng(2)
    bars = []
    # 12 weeks of pure noise in every 15-minute slot of the same weekday.
    for weeks_ago in range(1, 13):
        day = now - timedelta(days=7 * weeks_ago)
        session_start = day.replace(hour=0, minute=0, second=0, microsecond=0)
        for slot in range(96):
            timestamp = session_start + timedelta(minutes=15 * slot)
            change = float(rng.normal(0, 0.001))
            bars.append(
                _bar(
                    "ES",
                    timestamp,
                    open_price=100,
                    high=100 + abs(change) * 100 + 0.01,
                    low=100 - abs(change) * 100 - 0.01,
                    close=100 * (1 + change),
                )
            )

    current_slot_hits = 0
    for minute in range(0, 24 * 60, 15):
        probe = now.replace(hour=0, minute=0) + timedelta(minutes=minute)
        if generate_intraday_seasonality_signal(bars, now=probe) is not None:
            current_slot_hits += 1
    # Uncorrected 5% tests would flag ~5 of 96 noise slots; FDR keeps it near 0.
    assert current_slot_hits <= 1


def test_globex_reversal_and_volatility_breakout_require_confirming_bars():
    now = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
    globex_start = datetime(2026, 11, 23, 23, 0, tzinfo=timezone.utc)
    globex_bars = [
        _bar(
            "ES",
            globex_start,
            open_price=100,
            high=102,
            low=99,
            close=100.5,
        ),
        _bar(
            "ES",
            globex_start + timedelta(minutes=15),
            open_price=99,
            high=100,
            low=95,
            close=96,
        ),
        _bar(
            "ES",
            globex_start + timedelta(minutes=30),
            open_price=96,
            high=98,
            low=95.5,
            close=97,
        ),
        _bar(
            "ES",
            globex_start + timedelta(minutes=45),
            open_price=97,
            high=98,
            low=96,
            close=97.5,
        ),
    ]
    globex_signal = generate_globex_reversal_signal(globex_bars, now=now)

    breakout_start = datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc)
    nq_bars = [
        _bar(
            "NQ",
            breakout_start + timedelta(minutes=15 * index),
            open_price=100,
            high=101,
            low=99,
            close=100,
        )
        for index in range(20)
    ]
    nq_bars.append(
        _bar(
            "NQ",
            breakout_start + timedelta(minutes=15 * 20),
            open_price=100,
            high=104,
            low=99.5,
            close=103.5,
        )
    )
    breakout_signal = generate_volatility_breakout_signal(nq_bars)

    assert globex_signal is not None
    assert globex_signal.direction == "long"
    assert breakout_signal is not None
    assert breakout_signal.strategy == "breakout"
    assert breakout_signal.direction == "long"


def test_order_flow_signal_is_contextual_and_requires_minimum_sample():
    timestamp = datetime(2026, 11, 24, 19, 0)
    ticks = [
        {"timestamp_utc": timestamp + timedelta(seconds=index), "source": "mock"}
        for index in range(5)
    ]

    signal = generate_order_flow_signal(
        "ES",
        ticks,
        50,
        {"bid": 7500.0, "ask": 7500.25},
    )

    assert signal is not None
    assert signal.strategy == "order_flow"
    assert signal.direction == "alert"
    assert "no gatillo de entrada" in signal.message
    assert "ticks simulados (mock)" in signal.message
    assert "Último DOM" in signal.message
    assert generate_order_flow_signal("ES", ticks[:4], 50) is None
    assert generate_order_flow_signal("ES", ticks, 0) is None
