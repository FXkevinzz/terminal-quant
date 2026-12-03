"""Journal of emitted strategy setups and their realized outcomes.

Every historical setup the engine produces is stored once (deduplicated by
strategy, symbol, direction and signal bar), together with whether live ATAS
confirmation was present. Outcomes are evaluated later with the exact same
fill and cost model as the strategy backtest, which answers the question the
backtest cannot: how the signals did *as shown live*, and whether the ATAS
confirmation filter adds anything.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from app.quant.strategies import MarketBar, StrategySignal
from app.quant.strategy_backtest import (
    CostModel,
    StrategyTrade,
    _BarIndex,
    simulate_trade,
    summarize,
)
from app.storage import db

SCHEMA = db.SIGNAL_JOURNAL_SCHEMA


def _sqlite_path(path: Optional[Path]) -> Path:
    return path or db.SQLITE_DB_PATH


def ensure_schema(path: Optional[Path] = None) -> None:
    with sqlite3.connect(_sqlite_path(path)) as conn:
        conn.execute(SCHEMA)


def _latest_bar_time(bars: Sequence[MarketBar], symbol: str) -> Optional[datetime]:
    symbols = {"NQ", "ES"} if symbol == "NQ/ES" else {symbol}
    times = [bar.timestamp for bar in bars if bar.symbol in symbols]
    if not times:
        return None
    if symbol == "NQ/ES":
        # Both legs must have the bar; use the latest common timestamp.
        nq = {bar.timestamp for bar in bars if bar.symbol == "NQ"}
        es = {bar.timestamp for bar in bars if bar.symbol == "ES"}
        common = nq & es
        return max(common) if common else None
    return max(times)


def record_signals(
    historical: Sequence[StrategySignal],
    confirmed: Sequence[StrategySignal],
    bars: Sequence[MarketBar],
    *,
    path: Optional[Path] = None,
) -> int:
    """Store new long/short setups; returns how many rows were inserted or upgraded.

    ``historical`` are the raw setups and ``confirmed`` the same list after
    ATAS confirmation (same order): a setup counts as confirmed when its
    direction survived the confirmation step. A setup first seen unconfirmed
    is upgraded if ATAS confirms it later on the same signal bar.
    """
    ensure_schema(path)
    inserted = 0
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(_sqlite_path(path)) as conn:
        for setup, after in zip(historical, confirmed):
            if setup.direction not in ("long", "short") or not setup.symbol:
                continue
            bar_time = _latest_bar_time(bars, setup.symbol)
            if bar_time is None:
                continue
            cursor = conn.execute(
                """
                INSERT INTO signal_journal (
                    recorded_at, strategy, symbol, direction, signal_bar_time,
                    confirmed, message, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (strategy, symbol, direction, signal_bar_time)
                DO UPDATE SET confirmed = MAX(confirmed, excluded.confirmed)
                WHERE excluded.confirmed > confirmed
                """,
                (
                    now,
                    setup.strategy,
                    setup.symbol,
                    setup.direction,
                    bar_time.astimezone(timezone.utc).isoformat(),
                    int(after.direction == setup.direction),
                    setup.message,
                    json.dumps(setup.metrics) if setup.metrics else None,
                ),
            )
            inserted += cursor.rowcount
    return inserted


def evaluate_journal(
    bars: Sequence[MarketBar],
    *,
    holding_bars: int = 4,
    costs: CostModel = CostModel(),
    path: Optional[Path] = None,
) -> dict:
    """Realized outcome of every journaled setup whose holding period has elapsed."""
    ensure_schema(path)
    with sqlite3.connect(_sqlite_path(path)) as conn:
        rows = conn.execute(
            """
            SELECT strategy, symbol, direction, signal_bar_time, confirmed,
                   message, metrics_json, recorded_at
            FROM signal_journal
            ORDER BY signal_bar_time
            """
        ).fetchall()

    index = _BarIndex(bars)
    entries = []
    evaluated: dict[tuple[str, bool], list[StrategyTrade]] = {}
    for strategy, symbol, direction, bar_time, confirmed, message, metrics_json, recorded_at in rows:
        signal_bar_time = datetime.fromisoformat(bar_time)
        signal = StrategySignal(
            strategy=strategy,
            direction=direction,
            title=strategy,
            message=message,
            symbol=symbol,
            updated_at=signal_bar_time,
            metrics=json.loads(metrics_json) if metrics_json else None,
        )
        trade = simulate_trade(index, signal, signal_bar_time, holding_bars, costs)
        entries.append(
            {
                "strategy": strategy,
                "symbol": symbol,
                "direction": direction,
                "signal_bar_time": bar_time,
                "recorded_at": recorded_at,
                "confirmed": bool(confirmed),
                "status": "evaluated" if trade else "pending",
                "net_bps": trade.net_bps if trade else None,
                "net_points": trade.net_points if trade else None,
            }
        )
        if trade is not None:
            evaluated.setdefault((strategy, bool(confirmed)), []).append(trade)

    summary = {}
    for strategy in sorted({strategy for strategy, _ in evaluated} | {row[0] for row in rows}):
        confirmed_trades = evaluated.get((strategy, True), [])
        unconfirmed_trades = evaluated.get((strategy, False), [])
        summary[strategy] = {
            "all": summarize(strategy, confirmed_trades + unconfirmed_trades),
            "confirmed": summarize(strategy, confirmed_trades),
            "unconfirmed": summarize(strategy, unconfirmed_trades),
        }
    return {
        "holding_bars": holding_bars,
        "entries": entries,
        "summary": summary,
        "pending": sum(1 for entry in entries if entry["status"] == "pending"),
    }
