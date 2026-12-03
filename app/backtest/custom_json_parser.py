"""
Custom JSON Platform Backtest Ingestion & Analytics Engine.
Allows traders to upload or paste raw JSON backtesting reports from any external platform
(TradingView, Sierra Chart, NinjaTrader, QuantConnect, MenthorQ, Python scripts, etc.).
Auto-detects keys, normalizes trades/sessions, computes institutional risk & performance metrics,
and generates an equity curve and trade log.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Any, Union

logger = logging.getLogger(__name__)


@dataclass
class NormalizedTrade:
    id: str
    date: str
    symbol: str
    side: str            # "LONG" or "SHORT"
    entry_price: float
    exit_price: float
    pnl: float           # In dollars, points, or ticks
    r_multiple: float
    outcome: str         # "WIN", "LOSS", "BE"
    notes: str = ""


@dataclass
class CustomBacktestMetrics:
    total_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    win_rate_pct: float
    profit_factor: float
    total_net_pnl: float
    average_win: float
    average_loss: float
    risk_reward_ratio: float
    expectancy: float
    max_drawdown_value: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    equity_curve: List[float] = field(default_factory=list)
    trades: List[NormalizedTrade] = field(default_factory=list)
    raw_detected_format: str = "generic_json"


class CustomJsonBacktestEngine:
    @staticmethod
    def parse_and_evaluate(raw_json_input: Union[str, dict, list]) -> CustomBacktestMetrics:
        """
        Parses raw JSON input (string or parsed structure), auto-detects schema,
        and computes complete backtest statistics.
        """
        if isinstance(raw_json_input, str):
            try:
                data = json.loads(raw_json_input.strip())
            except Exception as e:
                raise ValueError(f"JSON inválido: {e}")
        else:
            data = raw_json_input

        # Auto-detect list container
        items: List[Dict[str, Any]] = []
        detected_format = "array_of_records"

        if isinstance(data, list):
            items = [x for x in data if isinstance(x, dict)]
        elif isinstance(data, dict):
            for key in ["trades", "sessions", "history", "records", "results", "data", "orders"]:
                if key in data and isinstance(data[key], list):
                    items = [x for x in data[key] if isinstance(x, dict)]
                    detected_format = f"object_with_{key}"
                    break
            if not items:
                # Might be single session or key-value map
                if "pnl" in data or "profit" in data or "win_rate" in data:
                    items = [data]
                    detected_format = "single_summary_object"

        if not items:
            raise ValueError("No se encontraron registros de trades o sesiones en el JSON proporcionado.")

        normalized_trades: List[NormalizedTrade] = []
        cum_pnl = 0.0
        equity_curve: List[float] = [0.0]

        for idx, item in enumerate(items):
            # Extract date
            t_date = str(item.get("date") or item.get("session_date") or item.get("time") or item.get("timestamp") or f"Session {idx+1}")
            if "T" in t_date:
                t_date = t_date.split("T")[0]

            symbol = str(item.get("symbol") or item.get("ticker") or item.get("instrument") or "SPX").upper()
            
            # Extract direction
            raw_side = str(item.get("side") or item.get("action") or item.get("direction") or item.get("type") or "LONG").upper()
            side = "SHORT" if any(w in raw_side for w in ["SHORT", "SELL", "-1", "BEAR"]) else "LONG"

            # Extract prices
            entry = float(item.get("entry") or item.get("entry_price") or item.get("open") or 7400.0)
            exit_p = float(item.get("exit") or item.get("exit_price") or item.get("close") or (entry + (10.0 if side == "LONG" else -10.0)))

            # Extract or compute PnL
            if "pnl" in item:
                pnl = float(item["pnl"])
            elif "profit" in item:
                pnl = float(item["profit"])
            elif "net_pnl" in item:
                pnl = float(item["net_pnl"])
            elif "pnl_pts" in item:
                pnl = float(item["pnl_pts"])
            elif "points" in item:
                pnl = float(item["points"])
            else:
                pnl = (exit_p - entry) if side == "LONG" else (entry - exit_p)

            # R-Multiple
            r_mult = float(item.get("r_multiple") or item.get("r") or item.get("r_pts") or (round(pnl / 10.0, 2) if pnl != 0 else 0.0))

            # Outcome
            if pnl > 0.001:
                outcome = "WIN"
            elif pnl < -0.001:
                outcome = "LOSS"
            else:
                outcome = "BE"

            notes = str(item.get("notes") or item.get("scenario") or item.get("strategy") or item.get("comment") or "")

            normalized_trades.append(
                NormalizedTrade(
                    id=f"TR-{idx+1}",
                    date=t_date,
                    symbol=symbol,
                    side=side,
                    entry_price=round(entry, 2),
                    exit_price=round(exit_p, 2),
                    pnl=round(pnl, 2),
                    r_multiple=round(r_mult, 2),
                    outcome=outcome,
                    notes=notes,
                )
            )

            cum_pnl += pnl
            equity_curve.append(round(cum_pnl, 2))

        # Metrics computation
        total_t = len(normalized_trades)
        wins = [t.pnl for t in normalized_trades if t.outcome == "WIN"]
        losses = [abs(t.pnl) for t in normalized_trades if t.outcome == "LOSS"]
        be_trades = len([t for t in normalized_trades if t.outcome == "BE"])

        win_count = len(wins)
        loss_count = len(losses)
        win_rate = round((win_count / total_t) * 100.0, 1) if total_t > 0 else 0.0

        sum_wins = sum(wins)
        sum_losses = sum(losses)
        profit_factor = round(sum_wins / sum_losses, 2) if sum_losses > 0 else (99.9 if sum_wins > 0 else 0.0)

        avg_win = round(sum_wins / win_count, 2) if win_count > 0 else 0.0
        avg_loss = round(sum_losses / loss_count, 2) if loss_count > 0 else 0.0
        rr_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0

        win_prob = win_count / total_t if total_t > 0 else 0.0
        loss_prob = loss_count / total_t if total_t > 0 else 0.0
        expectancy = round((win_prob * avg_win) - (loss_prob * avg_loss), 2)

        # Max Drawdown calculation
        peak = equity_curve[0]
        max_dd_val = 0.0
        max_dd_pct = 0.0

        for val in equity_curve:
            if val > peak:
                peak = val
            dd = peak - val
            if dd > max_dd_val:
                max_dd_val = dd
                if peak > 0:
                    pct = (dd / peak) * 100.0
                    if pct > max_dd_pct:
                        max_dd_pct = pct

        # Sharpe & Sortino calculation
        pnls = [t.pnl for t in normalized_trades]
        if len(pnls) > 1:
            mean_pnl = sum(pnls) / len(pnls)
            variance = sum((x - mean_pnl) ** 2 for x in pnls) / (len(pnls) - 1)
            std_dev = math.sqrt(variance)
            sharpe = round((mean_pnl / std_dev) * math.sqrt(252), 2) if std_dev > 0 else 0.0

            downside_losses = [min(0.0, x) ** 2 for x in pnls]
            downside_dev = math.sqrt(sum(downside_losses) / len(pnls))
            sortino = round((mean_pnl / downside_dev) * math.sqrt(252), 2) if downside_dev > 0 else 0.0
        else:
            sharpe = 0.0
            sortino = 0.0

        # Streak calculation
        max_cw = 0
        max_cl = 0
        curr_cw = 0
        curr_cl = 0
        for t in normalized_trades:
            if t.outcome == "WIN":
                curr_cw += 1
                curr_cl = 0
                if curr_cw > max_cw:
                    max_cw = curr_cw
            elif t.outcome == "LOSS":
                curr_cl += 1
                curr_cw = 0
                if curr_cl > max_cl:
                    max_cl = curr_cl
            else:
                curr_cw = 0
                curr_cl = 0

        return CustomBacktestMetrics(
            total_trades=total_t,
            winning_trades=win_count,
            losing_trades=loss_count,
            breakeven_trades=be_trades,
            win_rate_pct=win_rate,
            profit_factor=profit_factor,
            total_net_pnl=round(cum_pnl, 2),
            average_win=avg_win,
            average_loss=avg_loss,
            risk_reward_ratio=rr_ratio,
            expectancy=expectancy,
            max_drawdown_value=round(max_dd_val, 2),
            max_drawdown_pct=round(max_dd_pct, 1),
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_consecutive_wins=max_cw,
            max_consecutive_losses=max_cl,
            equity_curve=equity_curve,
            trades=normalized_trades,
            raw_detected_format=detected_format,
        )
