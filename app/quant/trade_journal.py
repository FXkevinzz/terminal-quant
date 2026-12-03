"""Analysis of the trader's own closed trades (ATAS journal) against 1m order flow.

Each round trip is enriched with what the market did around it, using the
1-minute ATAS bars (``atas_bars``):

* MAE / MFE: worst and best excursion in points while the trade was open;
* efficiency: captured points / MFE (how much of the move was kept);
* context at entry: New York hour, side of session VWAP, sign of session CVD
  and of the last 15 minutes of delta, trend of the previous 30 minutes.

Groups are summarized with sample size, hit rate (Wilson interval) and mean
P&L in ticks, so the trader can see which conditions pay and which do not,
with the honest caveat of how small each sample is.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb

from app.quant.stats import bootstrap_ci, wilson_interval
from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")
TICK_SIZE = 0.25
# Dollar value of one tick: identifies the contract when the journal omits it.
TICK_VALUES = {"ES": 12.5, "MES": 1.25, "NQ": 5.0, "MNQ": 0.5}
ROOT = {"ES": "ES", "MES": "ES", "NQ": "NQ", "MNQ": "NQ"}

JOURNAL_SCHEMA = """
    CREATE TABLE IF NOT EXISTS atas_journal_trades (
        account_id TEXT NOT NULL,
        open_time TEXT NOT NULL,
        close_time TEXT NOT NULL,
        open_price REAL NOT NULL,
        close_price REAL NOT NULL,
        open_volume REAL NOT NULL,
        pnl REAL,
        ticks_pnl REAL,
        imported_at TEXT NOT NULL,
        PRIMARY KEY (account_id, open_time, close_time, open_price, close_price)
    )
"""


@dataclass
class JournalTrade:
    account_id: str
    open_time: datetime
    close_time: datetime
    open_price: float
    close_price: float
    quantity: float
    side: str  # "long" | "short"
    pnl: float
    ticks: float
    instrument: Optional[str] = None
    root: Optional[str] = None
    duration_seconds: float = 0.0
    mae_points: Optional[float] = None
    mfe_points: Optional[float] = None
    efficiency: Optional[float] = None
    hour_ny: Optional[int] = None
    vs_vwap: Optional[str] = None
    session_cvd_sign: Optional[str] = None
    delta_15m_sign: Optional[str] = None
    trend_30m: Optional[str] = None
    with_flow: Optional[bool] = None


def infer_instrument(trade: Mapping[str, Any]) -> Optional[str]:
    """Contract from the dollar value per tick (and the price level as a check)."""
    ticks = trade.get("ticksPnL") or 0.0
    volume = abs(trade.get("openVolume") or 0.0)
    pnl = trade.get("pnl") or 0.0
    price = trade.get("openPrice") or 0.0
    # Plausible index-futures ranges; anything else (crypto, FX...) is out of scope.
    root_by_price = "NQ" if 15000 < price < 45000 else "ES" if 3000 < price < 15000 else None
    if root_by_price is None:
        return None
    if ticks and volume:
        tick_value = abs(pnl / (ticks * volume))
        candidates = [code for code in TICK_VALUES if ROOT[code] == root_by_price]
        best = min(candidates, key=lambda code: abs(TICK_VALUES[code] - tick_value))
        if abs(TICK_VALUES[best] - tick_value) / TICK_VALUES[best] < 0.35:
            return best
    return root_by_price


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _second(value: str) -> str:
    """ISO time cut to whole seconds in UTC: ATAS sends the same trade with and without milliseconds."""
    return _parse(value).astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _trade_key(item: Mapping[str, Any]) -> tuple:
    return (str(item.get("accountId") or ""), _second(item["openTime"]), _second(item["closeTime"]),
            float(item.get("openPrice") or 0), float(item.get("closePrice") or 0), float(item.get("openVolume") or 0))


def normalize(items: Iterable[Mapping[str, Any]]) -> list[JournalTrade]:
    trades = []
    seen: set[tuple] = set()
    for item in items:
        if not item.get("openTime") or not item.get("closeTime"):
            continue
        key = _trade_key(item)
        if key in seen:  # the same fill imported twice (with and without milliseconds)
            continue
        seen.add(key)
        instrument = infer_instrument(item)
        if instrument is None:  # crypto or other markets: outside this analysis
            continue
        volume = float(item.get("openVolume") or 0.0)
        open_time, close_time = _parse(item["openTime"]), _parse(item["closeTime"])
        trades.append(
            JournalTrade(
                account_id=str(item.get("accountId") or ""),
                open_time=open_time,
                close_time=close_time,
                open_price=float(item["openPrice"]),
                close_price=float(item["closePrice"]),
                quantity=abs(volume),
                side="long" if volume > 0 else "short",
                pnl=float(item.get("pnl") or 0.0),
                ticks=float(item.get("ticksPnL") or 0.0),
                instrument=instrument,
                root=ROOT.get(instrument, instrument),
                duration_seconds=(close_time - open_time).total_seconds(),
            )
        )
    return trades


def _bars(connection: Any, root: str, start: datetime, end: datetime) -> list[tuple]:
    return connection.execute(
        """
        SELECT bar_timestamp, open, high, low, close, volume, delta
        FROM atas_bars
        WHERE symbol = ? AND bar_interval_seconds = 60 AND bar_timestamp >= ? AND bar_timestamp <= ?
        ORDER BY bar_timestamp
        """,
        [root, start.astimezone(timezone.utc).replace(tzinfo=None), end.astimezone(timezone.utc).replace(tzinfo=None)],
    ).fetchall()


def _session_start(moment: datetime) -> datetime:
    local = moment.astimezone(NEW_YORK)
    start = local.replace(hour=18, minute=0, second=0, microsecond=0)
    if local.hour < 18:
        start -= timedelta(days=1)
    return start


def _sign(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    return "positivo" if value > 0 else "negativo" if value < 0 else "neutral"


def enrich(trades: Sequence[JournalTrade], duckdb_path: Optional[Path] = None) -> list[JournalTrade]:
    path = duckdb_path or db.DUCKDB_PATH
    if not Path(path).exists():
        return list(trades)
    with duckdb.connect(str(path), read_only=True) as connection:
        tables = {row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if "atas_bars" not in tables:
            return list(trades)
        for trade in trades:
            trade.hour_ny = trade.open_time.astimezone(NEW_YORK).hour
            entry_minute = trade.open_time.replace(second=0, microsecond=0)
            during = _bars(connection, trade.root, entry_minute, trade.close_time)
            if during:
                highs = max(bar[2] for bar in during)
                lows = min(bar[3] for bar in during)
                if trade.side == "long":
                    trade.mfe_points = max(highs - trade.open_price, 0.0)
                    trade.mae_points = max(trade.open_price - lows, 0.0)
                    captured = trade.close_price - trade.open_price
                else:
                    trade.mfe_points = max(trade.open_price - lows, 0.0)
                    trade.mae_points = max(highs - trade.open_price, 0.0)
                    captured = trade.open_price - trade.close_price
                if trade.mfe_points:
                    trade.efficiency = captured / trade.mfe_points

            # Context strictly before entry (bars that closed before the fill).
            session = _bars(connection, trade.root, _session_start(trade.open_time), entry_minute - timedelta(minutes=1))
            if session:
                volume = sum(bar[5] or 0 for bar in session)
                if volume:
                    vwap = sum((bar[2] + bar[3] + bar[4]) / 3 * (bar[5] or 0) for bar in session) / volume
                    trade.vs_vwap = "sobre VWAP" if trade.open_price >= vwap else "bajo VWAP"
                session_cvd = sum(bar[6] or 0 for bar in session)
                trade.session_cvd_sign = _sign(session_cvd)
                last_15 = session[-15:]
                trade.delta_15m_sign = _sign(sum(bar[6] or 0 for bar in last_15))
                last_30 = session[-30:]
                move = last_30[-1][4] - last_30[0][1]
                trade.trend_30m = "alcista" if move > 0 else "bajista" if move < 0 else "lateral"
                flow = sum(bar[6] or 0 for bar in last_15)
                if flow:
                    trade.with_flow = (flow > 0) == (trade.side == "long")
    return list(trades)


@dataclass
class GroupStats:
    group: str
    trades: int
    hit_rate: float
    hit_rate_ci_95: tuple[float, float]
    mean_ticks: float
    mean_ticks_ci_95: tuple[float, float]
    total_pnl: float
    profit_factor: Optional[float]


def group_stats(name: str, trades: Sequence[JournalTrade]) -> Optional[GroupStats]:
    if not trades:
        return None
    wins = sum(1 for trade in trades if trade.pnl > 0)
    ticks = [trade.ticks for trade in trades]
    gains = sum(trade.pnl for trade in trades if trade.pnl > 0)
    losses = -sum(trade.pnl for trade in trades if trade.pnl < 0)
    return GroupStats(
        group=name,
        trades=len(trades),
        hit_rate=wins / len(trades),
        hit_rate_ci_95=wilson_interval(wins, len(trades)),
        mean_ticks=sum(ticks) / len(ticks),
        mean_ticks_ci_95=bootstrap_ci(ticks),
        total_pnl=sum(trade.pnl for trade in trades),
        profit_factor=(gains / losses) if losses else None,
    )


def _breakdown(trades: Sequence[JournalTrade], key: str, label: str) -> list[dict[str, Any]]:
    groups: dict[str, list[JournalTrade]] = {}
    for trade in trades:
        value = getattr(trade, key)
        if value is None:
            continue
        groups.setdefault(str(value), []).append(trade)
    return [
        {"dimension": label, **asdict(stats)}
        for value, members in sorted(groups.items())
        if (stats := group_stats(value, members)) is not None
    ]


def _hour_bucket(hour: Optional[int]) -> Optional[str]:
    if hour is None:
        return None
    if 9 <= hour < 11:
        return "09-11 apertura"
    if 11 <= hour < 14:
        return "11-14 mediodía"
    if 14 <= hour < 16:
        return "14-16 cierre"
    return "fuera de RTH"


def analyze(trades: Sequence[JournalTrade]) -> dict[str, Any]:
    for trade in trades:
        trade.__dict__["hour_bucket"] = _hour_bucket(trade.hour_ny)
        trade.__dict__["duration_bucket"] = (
            "<1 min" if trade.duration_seconds < 60
            else "1-5 min" if trade.duration_seconds < 300
            else "5-30 min" if trade.duration_seconds < 1800 else ">30 min"
        )
    overall = group_stats("total", trades)
    winners = [trade for trade in trades if trade.pnl > 0]
    losers = [trade for trade in trades if trade.pnl < 0]

    def avg(values: list[float]) -> Optional[float]:
        values = [value for value in values if value is not None]
        return sum(values) / len(values) if values else None

    excursions = {
        "winners_mae_points": avg([trade.mae_points for trade in winners]),
        "winners_mfe_points": avg([trade.mfe_points for trade in winners]),
        "losers_mae_points": avg([trade.mae_points for trade in losers]),
        "losers_mfe_points": avg([trade.mfe_points for trade in losers]),
        "avg_efficiency": avg([trade.efficiency for trade in trades]),
        "losers_that_were_green_points": sum(
            1 for trade in losers if trade.mfe_points is not None and trade.mfe_points >= 2.0
        ),
    }
    breakdowns = []
    for key, label in (
        ("root", "Instrumento"),
        ("side", "Dirección"),
        ("hour_bucket", "Franja horaria (NY)"),
        ("duration_bucket", "Duración"),
        ("vs_vwap", "Entrada vs VWAP"),
        ("with_flow", "A favor del delta 15 min"),
        ("trend_30m", "Tendencia 30 min previa"),
        ("account_id", "Cuenta"),
    ):
        breakdowns.extend(_breakdown(trades, key, label))
    return {
        "overall": asdict(overall) if overall else None,
        "excursions": excursions,
        "breakdowns": breakdowns,
        "trades": [
            {
                **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(trade).items()},
                "hour_bucket": trade.__dict__.get("hour_bucket"),
                "duration_bucket": trade.__dict__.get("duration_bucket"),
            }
            for trade in sorted(trades, key=lambda trade: trade.open_time, reverse=True)
        ],
        "sample_warning": (
            f"Solo {len(trades)} operaciones: los grupos son orientativos; con menos de ~30 por grupo "
            "ninguna diferencia es estadísticamente fiable."
            if len(trades) < 100 else None
        ),
    }


def save_trades(items: Iterable[Mapping[str, Any]], path: Optional[Path] = None) -> int:
    target = path or db.SQLITE_DB_PATH
    now = datetime.now(timezone.utc).isoformat()
    inserted = 0
    with sqlite3.connect(target) as connection:
        connection.execute(JOURNAL_SCHEMA)
        for item in items:
            if not item.get("openTime") or not item.get("closeTime"):
                continue
            cursor = connection.execute(
                "INSERT OR IGNORE INTO atas_journal_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(item.get("accountId") or ""), _second(item["openTime"]), _second(item["closeTime"]),
                    float(item.get("openPrice") or 0), float(item.get("closePrice") or 0),
                    float(item.get("openVolume") or 0), item.get("pnl"), item.get("ticksPnL"), now,
                ),
            )
            inserted += cursor.rowcount
    return inserted


def load_saved_items(path: Optional[Path] = None) -> list[dict[str, Any]]:
    target = path or db.SQLITE_DB_PATH
    with sqlite3.connect(target) as connection:
        connection.execute(JOURNAL_SCHEMA)
        rows = connection.execute(
            "SELECT account_id, open_time, close_time, open_price, close_price, open_volume, pnl, ticks_pnl "
            "FROM atas_journal_trades"
        ).fetchall()
    return [
        {
            "accountId": account, "openTime": open_time, "closeTime": close_time,
            "openPrice": open_price, "closePrice": close_price, "openVolume": volume,
            "pnl": pnl, "ticksPnL": ticks,
        }
        for account, open_time, close_time, open_price, close_price, volume, pnl, ticks in rows
    ]
