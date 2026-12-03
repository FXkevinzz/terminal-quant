"""Point-in-time replay of the bar-based strategies with realistic costs.

For every bar close the strategy generators are called with exactly the bars
the live engine would have had at that moment (same per-symbol window), so
the backtest measures the signals the dashboard actually shows.

Execution model (deliberately conservative and simple):

* entry at the *next* bar's open after the signal bar closes (no look-ahead);
* exit at the close of the ``holding_bars``-th bar after entry;
* one open position per strategy (no pyramiding), so trades are not
  overlapping and the per-trade t-test is not inflated by autocorrelation;
* costs per leg and side: slippage in ticks + commission, converted to price;
* pairs trades are the beta-weighted spread return of both legs.

Results are reported in basis points of notional (comparable across ES, NQ
and the pair) together with the statistics needed to judge them: sample size,
Wilson interval on the hit rate, t-test and bootstrap interval on the mean,
and a walk-forward stability check across chronological folds.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence

import duckdb

from app.quant.stats import bootstrap_ci, one_sample_t_test, wilson_interval
from app.quant.strategies import (
    BAR_INTERVAL_SECONDS,
    MAX_BARS_PER_SYMBOL,
    MarketBar,
    StrategySignal,
    _read_market_bars,
    generate_globex_reversal_signal,
    generate_intraday_seasonality_signal,
    generate_pairs_trading_signal,
    generate_volatility_breakout_signal,
)
from app.storage.db import DUCKDB_PATH

BAR_DURATION = timedelta(seconds=BAR_INTERVAL_SECONDS)
MIN_TRADES_FOR_INFERENCE = 30


@dataclass(frozen=True)
class InstrumentSpec:
    tick_size: float
    point_value_usd: float


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "ES": InstrumentSpec(tick_size=0.25, point_value_usd=50.0),
    "NQ": InstrumentSpec(tick_size=0.25, point_value_usd=20.0),
}


@dataclass(frozen=True)
class CostModel:
    """Per-leg, per-side execution costs."""

    slippage_ticks_per_side: float = 1.0
    commission_usd_per_side: float = 2.25

    def round_trip_points(self, symbol: str) -> float:
        spec = INSTRUMENTS[symbol]
        slippage = 2 * self.slippage_ticks_per_side * spec.tick_size
        commission = 2 * self.commission_usd_per_side / spec.point_value_usd
        return slippage + commission


@dataclass(frozen=True)
class StrategyTrade:
    strategy: str
    symbol: str
    direction: str
    signal_time: datetime
    entry_time: datetime
    exit_time: datetime
    gross_bps: float
    cost_bps: float
    net_bps: float
    net_points: Optional[float]
    regime: Optional[str] = None


@dataclass(frozen=True)
class FoldStats:
    start: datetime
    end: datetime
    trades: int
    mean_net_bps: Optional[float]


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    trades: int
    hit_rate: Optional[float]
    hit_rate_ci_95: Optional[tuple[float, float]]
    mean_net_bps: Optional[float]
    mean_net_bps_ci_95: Optional[tuple[float, float]]
    t_statistic: Optional[float]
    p_value: Optional[float]
    profit_factor: Optional[float]
    sharpe_per_trade: Optional[float]
    total_net_bps: float
    max_drawdown_bps: float
    folds: list[FoldStats]
    positive_fold_ratio: Optional[float]
    verdict: str


@dataclass
class StrategyBacktestResult:
    holding_bars: int
    cost_model: CostModel
    bars_loaded: dict[str, int]
    first_bar: Optional[datetime]
    last_bar: Optional[datetime]
    evaluations: int
    trades: list[StrategyTrade]
    stats: dict[str, StrategyStats]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["trades"] = [asdict(trade) for trade in self.trades]
        return payload


SignalGenerator = Callable[[list[MarketBar], datetime], Optional[StrategySignal]]

STRATEGY_GENERATORS: dict[str, SignalGenerator] = {
    "pairs_trading": lambda bars, now: generate_pairs_trading_signal(bars, now=now),
    "seasonality": lambda bars, now: generate_intraday_seasonality_signal(bars, now=now),
    "globex": lambda bars, now: generate_globex_reversal_signal(bars, now=now),
    "breakout": lambda bars, now: generate_volatility_breakout_signal(bars),
}


class _BarIndex:
    """Per-symbol chronological bars with O(log n) time lookups."""

    def __init__(self, bars: Iterable[MarketBar]):
        self.by_symbol: dict[str, list[MarketBar]] = {}
        for bar in sorted(bars, key=lambda item: item.timestamp):
            self.by_symbol.setdefault(bar.symbol, []).append(bar)
        self.times = {
            symbol: [bar.timestamp for bar in series]
            for symbol, series in self.by_symbol.items()
        }

    def window(self, until: datetime, size: int) -> list[MarketBar]:
        """Bars with timestamp <= ``until``, last ``size`` per symbol."""
        bars: list[MarketBar] = []
        for symbol, times in self.times.items():
            end = bisect.bisect_right(times, until)
            bars.extend(self.by_symbol[symbol][max(0, end - size):end])
        return bars

    def position_after(self, symbol: str, timestamp: datetime) -> Optional[int]:
        times = self.times.get(symbol)
        if not times:
            return None
        index = bisect.bisect_right(times, timestamp)
        return index if index < len(times) else None


def _legs(signal: StrategySignal) -> list[tuple[str, int, float]]:
    """(symbol, sign, weight) per leg; sign +1 long, -1 short."""
    sign = 1 if signal.direction == "long" else -1
    if signal.strategy == "pairs_trading":
        beta = float((signal.metrics or {}).get("beta", 1.0))
        return [("NQ", sign, 1.0), ("ES", -sign, beta)]
    if signal.symbol in INSTRUMENTS:
        return [(signal.symbol, sign, 1.0)]
    return []


def simulate_trade(
    index: _BarIndex,
    signal: StrategySignal,
    signal_bar_time: datetime,
    holding_bars: int,
    costs: CostModel,
) -> Optional[StrategyTrade]:
    """Fill at the next bar open, exit ``holding_bars`` later at the close."""
    legs = _legs(signal)
    if not legs or signal.direction not in ("long", "short"):
        return None

    gross_bps = 0.0
    cost_bps = 0.0
    net_points: Optional[float] = 0.0 if len(legs) == 1 else None
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    for symbol, sign, weight in legs:
        start = index.position_after(symbol, signal_bar_time)
        if start is None:
            return None
        series = index.by_symbol[symbol]
        end = start + holding_bars - 1
        if end >= len(series):
            return None
        entry_bar, exit_bar = series[start], series[end]
        # Refuse fills across data gaps longer than the holding period.
        if exit_bar.timestamp - entry_bar.timestamp > BAR_DURATION * holding_bars * 2:
            return None
        if entry_time is None:
            entry_time, exit_time = entry_bar.timestamp, exit_bar.timestamp + BAR_DURATION
        move = sign * (exit_bar.close - entry_bar.open)
        cost = costs.round_trip_points(symbol)
        gross_bps += weight * move / entry_bar.open * 10_000
        cost_bps += weight * cost / entry_bar.open * 10_000
        if net_points is not None:
            net_points = move - cost

    assert entry_time is not None and exit_time is not None
    return StrategyTrade(
        strategy=signal.strategy,
        symbol=signal.symbol or "",
        direction=signal.direction,
        signal_time=signal_bar_time + BAR_DURATION,
        entry_time=entry_time,
        exit_time=exit_time,
        gross_bps=round(gross_bps, 4),
        cost_bps=round(cost_bps, 4),
        net_bps=round(gross_bps - cost_bps, 4),
        net_points=None if net_points is None else round(net_points, 4),
    )


def _max_drawdown(values: Sequence[float]) -> float:
    peak = equity = drawdown = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return drawdown


def _folds(trades: Sequence[StrategyTrade], count: int) -> list[FoldStats]:
    if not trades:
        return []
    ordered = sorted(trades, key=lambda trade: trade.entry_time)
    size = max(1, math.ceil(len(ordered) / count))
    folds = []
    for start in range(0, len(ordered), size):
        chunk = ordered[start:start + size]
        folds.append(
            FoldStats(
                start=chunk[0].entry_time,
                end=chunk[-1].exit_time,
                trades=len(chunk),
                mean_net_bps=sum(trade.net_bps for trade in chunk) / len(chunk),
            )
        )
    return folds


def summarize(strategy: str, trades: Sequence[StrategyTrade], folds: int = 4) -> StrategyStats:
    returns = [trade.net_bps for trade in trades]
    n = len(returns)
    if n == 0:
        return StrategyStats(
            strategy=strategy, trades=0, hit_rate=None, hit_rate_ci_95=None,
            mean_net_bps=None, mean_net_bps_ci_95=None, t_statistic=None,
            p_value=None, profit_factor=None, sharpe_per_trade=None,
            total_net_bps=0.0, max_drawdown_bps=0.0, folds=[],
            positive_fold_ratio=None, verdict="sin operaciones",
        )

    wins = sum(1 for value in returns if value > 0)
    mean = sum(returns) / n
    gains = sum(value for value in returns if value > 0)
    losses = -sum(value for value in returns if value < 0)
    deviation = (
        math.sqrt(sum((value - mean) ** 2 for value in returns) / (n - 1)) if n > 1 else 0.0
    )
    t_statistic, p_value = one_sample_t_test(returns)
    fold_stats = _folds(trades, folds)
    positive_folds = [
        fold for fold in fold_stats if fold.mean_net_bps is not None and fold.mean_net_bps > 0
    ]

    if n < MIN_TRADES_FOR_INFERENCE:
        verdict = (
            f"muestra insuficiente ({n} < {MIN_TRADES_FOR_INFERENCE} operaciones): "
            "sin conclusión estadística"
        )
    elif p_value < 0.05 and mean > 0:
        verdict = "edge positivo neto de costes (p < 0,05)"
    elif p_value < 0.05 and mean < 0:
        verdict = "pierde de forma significativa neto de costes (p < 0,05)"
    else:
        verdict = "sin evidencia de edge neto de costes"

    return StrategyStats(
        strategy=strategy,
        trades=n,
        hit_rate=wins / n,
        hit_rate_ci_95=wilson_interval(wins, n),
        mean_net_bps=mean,
        mean_net_bps_ci_95=bootstrap_ci(returns),
        t_statistic=t_statistic if math.isfinite(t_statistic) else None,
        p_value=p_value,
        profit_factor=(gains / losses) if losses > 0 else None,
        sharpe_per_trade=(mean / deviation) if deviation > 0 else None,
        total_net_bps=sum(returns),
        max_drawdown_bps=_max_drawdown(returns),
        folds=fold_stats,
        positive_fold_ratio=len(positive_folds) / len(fold_stats) if fold_stats else None,
        verdict=verdict,
    )


RegimeLookup = Callable[[str, datetime], Optional[str]]


def build_regime_lookup(db_path: str | Path = DUCKDB_PATH) -> RegimeLookup:
    """Latest GEX regime *received* at or before a time, per unit (point-in-time)."""
    path = Path(db_path)
    history: dict[str, tuple[list[datetime], list[str]]] = {}
    if path.exists():
        connection = duckdb.connect(str(path), read_only=True)
        try:
            rows = connection.execute(
                """
                SELECT UPPER(unit), GREATEST(timestamp, received_at), regime
                FROM gex_snapshots
                WHERE regime IS NOT NULL
                ORDER BY 2
                """
            ).fetchall()
        except duckdb.Error:
            rows = []
        finally:
            connection.close()
        for unit, available_at, regime in rows:
            times, regimes = history.setdefault(unit, ([], []))
            times.append(available_at.replace(tzinfo=timezone.utc))
            regimes.append(_normalize_regime(regime))

    def lookup(symbol: str, at: datetime) -> Optional[str]:
        entry = history.get(symbol.upper())
        if not entry:
            return None
        times, regimes = entry
        index = bisect.bisect_right(times, at) - 1
        return regimes[index] if index >= 0 else None

    return lookup


def _normalize_regime(value: str) -> str:
    text = str(value).lower()
    if "neg" in text:
        return "negative"
    if "pos" in text:
        return "positive"
    return "neutral"


def run_strategy_backtest(
    bars: Sequence[MarketBar],
    *,
    holding_bars: int = 4,
    costs: CostModel = CostModel(),
    strategies: Sequence[str] = tuple(STRATEGY_GENERATORS),
    history_window: int = MAX_BARS_PER_SYMBOL,
    regime_lookup: Optional[RegimeLookup] = None,
    folds: int = 4,
) -> StrategyBacktestResult:
    if holding_bars < 1:
        raise ValueError("holding_bars must be at least 1.")
    unknown = set(strategies) - set(STRATEGY_GENERATORS)
    if unknown:
        raise ValueError(f"Unknown strategies: {', '.join(sorted(unknown))}")

    index = _BarIndex(bars)
    timeline = sorted({bar.timestamp for bar in bars})
    busy_until: dict[str, datetime] = {}
    trades: list[StrategyTrade] = []
    evaluations = 0

    for bar_time in timeline:
        now = bar_time + BAR_DURATION  # the signal is known at the bar close
        flat = [
            name for name in strategies
            if busy_until.get(name) is None or busy_until[name] <= now
        ]
        if not flat:
            continue
        history = index.window(bar_time, history_window)
        for name in flat:
            evaluations += 1
            signal = STRATEGY_GENERATORS[name](history, now)
            if signal is None or signal.direction not in ("long", "short"):
                continue
            trade = simulate_trade(index, signal, bar_time, holding_bars, costs)
            if trade is None:
                continue
            if regime_lookup is not None:
                regime_symbol = "NQ" if name == "pairs_trading" else trade.symbol
                trade = replace(
                    trade, regime=regime_lookup(regime_symbol, trade.entry_time)
                )
            trades.append(trade)
            busy_until[name] = trade.exit_time

    stats = {
        name: summarize(name, [trade for trade in trades if trade.strategy == name], folds)
        for name in strategies
    }
    warnings = []
    bars_loaded = {symbol: len(series) for symbol, series in index.by_symbol.items()}
    if not bars:
        warnings.append("No hay barras en market_bars: importa histórico real antes de evaluar.")
    for symbol in ("ES", "NQ"):
        if bars_loaded.get(symbol, 0) == 0:
            warnings.append(
                f"Sin barras de {symbol}: las estrategias que lo usan no pueden operar."
            )
    if trades and len(trades) < MIN_TRADES_FOR_INFERENCE:
        warnings.append(
            f"Solo {len(trades)} operaciones en total: cualquier métrica es ruido estadístico."
        )
    return StrategyBacktestResult(
        holding_bars=holding_bars,
        cost_model=costs,
        bars_loaded=bars_loaded,
        first_bar=timeline[0] if timeline else None,
        last_bar=timeline[-1] if timeline else None,
        evaluations=evaluations,
        trades=trades,
        stats=stats,
        warnings=warnings,
    )


def load_backtest_bars(
    db_path: str | Path = DUCKDB_PATH, limit_per_symbol: int = 50_000
) -> list[MarketBar]:
    return _read_market_bars(db_path, limit_per_symbol=limit_per_symbol)


def regime_breakdown(trades: Sequence[StrategyTrade]) -> dict[str, dict[str, float]]:
    """Per GEX regime: trades, hit rate and mean net bps."""
    groups: dict[str, list[float]] = {}
    for trade in trades:
        groups.setdefault(trade.regime or "unknown", []).append(trade.net_bps)
    return {
        regime: {
            "trades": len(values),
            "hit_rate": sum(1 for value in values if value > 0) / len(values),
            "mean_net_bps": sum(values) / len(values),
        }
        for regime, values in groups.items()
    }


def equity_curve(trades: Sequence[StrategyTrade]) -> list[float]:
    total = 0.0
    curve = [0.0]
    for trade in sorted(trades, key=lambda item: item.exit_time):
        total += trade.net_bps
        curve.append(round(total, 2))
    return curve


def bars_from_mapping(rows: Iterable[Mapping[str, object]]) -> list[MarketBar]:
    """Helper for tests and importers."""
    return [
        MarketBar(
            symbol=str(row["symbol"]).upper(),
            timestamp=row["timestamp"],  # type: ignore[arg-type]
            open=float(row["open"]),  # type: ignore[arg-type]
            high=float(row["high"]),  # type: ignore[arg-type]
            low=float(row["low"]),  # type: ignore[arg-type]
            close=float(row["close"]),  # type: ignore[arg-type]
        )
        for row in rows
    ]
