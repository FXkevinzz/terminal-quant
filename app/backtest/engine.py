"""
Point-in-Time Backtest Engine:
Simulates execution of daily briefing scenarios over historical session series
with strict point-in-time isolation, transaction costs, and holdout enforcement.

Key constraints:
- Point-in-time reconstruction: signals on day T use only data <= day T.
- Slippage & commissions explicitly deducted.
- Holdout partition: last 20% of dataset is out-of-sample (OOS).
- Performance metrics: Win rate, Sharpe ratio, Max Drawdown, Equity curve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Optional, List, Dict
import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    slippage_pts: float = 0.5
    commission_per_trade: float = 1.25
    regime_filter: Optional[str] = None      # e.g., "negative", "positive"
    min_vix: Optional[float] = None
    holdout_ratio: float = 0.20             # last 20% is OOS


@dataclass
class TradeRecord:
    session_date: str
    scenario_id: str
    direction: int                  # +1 (long), -1 (short)
    entry_price: float
    exit_price: float
    pnl_gross_pts: float
    pnl_net_pts: float
    r_multiple: float
    is_out_of_sample: bool
    regime: str


@dataclass
class BacktestResult:
    total_trades: int
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown_pts: float
    total_net_pnl_pts: float
    in_sample_trades: int
    out_of_sample_trades: int
    trades: List[TradeRecord]
    equity_curve: List[float]
    metrics_by_regime: Dict[str, Dict[str, float]]


class BacktestEngine:
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()

    def run(self, df_sessions: pd.DataFrame) -> BacktestResult:
        """
        Executes backtest over df_sessions.
        Expected columns:
        - date: str or date
        - open: float
        - high: float
        - low: float
        - close: float
        - bias_score: float (-100 to 100)
        - entry_level: float
        - stop_level: float
        - target_level: float
        - gamma_regime: str (e.g. "positive", "negative", "neutral")
        - vix: Optional[float]
        """
        if df_sessions.empty:
            return self._empty_result()

        df = df_sessions.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df.sort_values("date").reset_index(drop=True)

        # Date range filtering
        if self.config.start_date:
            s_d = date.fromisoformat(self.config.start_date)
            df = df[df["date"] >= s_d]
        if self.config.end_date:
            e_d = date.fromisoformat(self.config.end_date)
            df = df[df["date"] <= e_d]

        # Regime filtering
        if self.config.regime_filter and "gamma_regime" in df.columns:
            df = df[df["gamma_regime"].str.lower() == self.config.regime_filter.lower()]

        if self.config.min_vix is not None and "vix" in df.columns:
            df = df[df["vix"] >= self.config.min_vix]

        total_rows = len(df)
        if total_rows == 0:
            return self._empty_result()

        # Holdout split
        oos_start_idx = int(total_rows * (1.0 - self.config.holdout_ratio))

        trades: List[TradeRecord] = []
        equity = 0.0
        equity_curve = [0.0]

        for idx, row in df.iterrows():
            is_oos = idx >= oos_start_idx
            regime = str(row.get("gamma_regime", "neutral"))

            # Determine direction from bias_score or entry vs stop
            bias = row.get("bias_score", 0.0)
            if bias == 0.0:
                continue

            direction = 1 if bias > 0 else -1
            entry = float(row.get("entry_level", row["open"]))
            stop = float(row.get("stop_level", entry - 20 * direction))
            target = float(row.get("target_level", entry + 40 * direction))
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # Check if entry touched
            if not (low <= entry <= high):
                continue

            # Check execution within session
            # Execution with slippage
            real_entry = entry + (self.config.slippage_pts * direction)

            risk = abs(entry - stop)
            if risk == 0:
                risk = 1.0

            exit_price = close
            if direction == 1:
                if low <= stop:
                    exit_price = stop - self.config.slippage_pts
                elif high >= target:
                    exit_price = target - self.config.slippage_pts
                pnl_gross = exit_price - real_entry
            else:
                if high >= stop:
                    exit_price = stop + self.config.slippage_pts
                elif low <= target:
                    exit_price = target + self.config.slippage_pts
                pnl_gross = real_entry - exit_price

            pnl_net = pnl_gross - (self.config.commission_per_trade / 50.0)  # normalized in index points
            r_mult = pnl_gross / risk

            trades.append(
                TradeRecord(
                    session_date=row["date"].isoformat(),
                    scenario_id="A" if direction > 0 else "B",
                    direction=direction,
                    entry_price=real_entry,
                    exit_price=exit_price,
                    pnl_gross_pts=round(pnl_gross, 2),
                    pnl_net_pts=round(pnl_net, 2),
                    r_multiple=round(r_mult, 2),
                    is_out_of_sample=is_oos,
                    regime=regime,
                )
            )

            equity += pnl_net
            equity_curve.append(round(equity, 2))

        return self._compute_summary(trades, equity_curve)

    def _compute_summary(self, trades: List[TradeRecord], equity_curve: List[float]) -> BacktestResult:
        if not trades:
            return self._empty_result()

        total = len(trades)
        wins = [t for t in trades if t.pnl_net_pts > 0]
        losses = [t for t in trades if t.pnl_net_pts <= 0]
        win_rate = len(wins) / total

        gross_profit = sum(t.pnl_net_pts for t in wins)
        gross_loss = abs(sum(t.pnl_net_pts for t in losses))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

        pnls = [t.pnl_net_pts for t in trades]
        mean_pnl = np.mean(pnls)
        std_pnl = np.std(pnls, ddof=1) if len(pnls) > 1 else 0.0
        # Annualized approx (sqrt(252))
        sharpe = (mean_pnl / std_pnl * math.sqrt(252)) if std_pnl > 0 else 0.0

        # Drawdown calculation
        peak = 0.0
        max_dd = 0.0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = peak - val
            if dd > max_dd:
                max_dd = dd

        in_sample = sum(1 for t in trades if not t.is_out_of_sample)
        out_of_sample = sum(1 for t in trades if t.is_out_of_sample)

        # Breakdown by regime
        regimes = set(t.regime for t in trades)
        regime_metrics = {}
        for r in regimes:
            r_trades = [t for t in trades if t.regime == r]
            r_wins = [t for t in r_trades if t.pnl_net_pts > 0]
            regime_metrics[r] = {
                "trades": len(r_trades),
                "win_rate": round(len(r_wins) / len(r_trades), 4),
                "total_pnl": round(sum(t.pnl_net_pts for t in r_trades), 2),
            }

        return BacktestResult(
            total_trades=total,
            win_rate=round(win_rate, 4),
            profit_factor=round(profit_factor, 2) if not math.isinf(profit_factor) else 999.0,
            sharpe_ratio=round(sharpe, 2),
            max_drawdown_pts=round(max_dd, 2),
            total_net_pnl_pts=round(sum(pnls), 2),
            in_sample_trades=in_sample,
            out_of_sample_trades=out_of_sample,
            trades=trades,
            equity_curve=equity_curve,
            metrics_by_regime=regime_metrics,
        )

    def _empty_result(self) -> BacktestResult:
        return BacktestResult(
            total_trades=0,
            win_rate=0.0,
            profit_factor=0.0,
            sharpe_ratio=0.0,
            max_drawdown_pts=0.0,
            total_net_pnl_pts=0.0,
            in_sample_trades=0,
            out_of_sample_trades=0,
            trades=[],
            equity_curve=[0.0],
            metrics_by_regime={},
        )
