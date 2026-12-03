"""Import 1-minute bars with order flow from ATAS (MCP) into DuckDB.

ATAS only serves the bars a chart has loaded, so the importer reads from a
1-minute chart of the symbol (the one with the most history). With
``--open-chart`` it first opens a dedicated chart in a new ATAS tab with
``--days`` of history; nothing else in the workspace is touched.

Each bar keeps its order-flow summary (bid/ask volume, delta, max/min delta,
ticks) in ``atas_bars``; complete 15-minute buckets are also written to
``market_bars`` for the strategy backtest.

Examples:
    python -m scripts.import_atas_history --symbol ES NQ --open-chart --days 120
    python -m scripts.import_atas_history --symbol ES NQ --open-chart --days 120 --apply
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingest.atas_live_provider import _parse_time, _table_rows  # noqa: E402
from app.ingest.atas_mcp_provider import AtasMcpProvider  # noqa: E402
from app.storage import db  # noqa: E402

FIELDS = [
    "time", "open", "high", "low", "close", "volume",
    "bidVolume", "askVolume", "delta", "maxDelta", "minDelta", "ticks",
]
PAGE = 2000
ALLOWED_TOOLS = {"workspace_get_overview", "chart_get_bars"}
OPEN_TOOL = "modules_open"
CLOSE_TOOL = "modules_close"  # only ever used on a chart this importer opened

ATAS_BARS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS atas_bars (
        symbol VARCHAR NOT NULL,
        bar_timestamp TIMESTAMP NOT NULL,
        bar_interval_seconds INTEGER NOT NULL,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume DOUBLE, bid_volume DOUBLE, ask_volume DOUBLE,
        delta DOUBLE, max_delta DOUBLE, min_delta DOUBLE, ticks DOUBLE,
        contract VARCHAR,
        PRIMARY KEY (symbol, bar_timestamp, bar_interval_seconds)
    )
"""


async def _call(client: Any, tool: str, arguments: dict[str, Any], *, allow_open: bool = False) -> Any:
    if tool not in ALLOWED_TOOLS and not (allow_open and tool in (OPEN_TOOL, CLOSE_TOOL)):
        raise RuntimeError(f"Tool not allowed in the importer: {tool}")
    result = await client.call_tool(tool, arguments)
    if getattr(result, "is_error", False):
        text = " ".join(getattr(block, "text", "") for block in result.content)
        raise RuntimeError(f"ATAS {tool}: {text[:300]}")
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    return json.loads("\n".join(getattr(block, "text", "") for block in result.content))


def parse_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    bars = []
    for row in _table_rows(payload):
        timestamp = _parse_time(row.get("time"))
        if timestamp is None or row.get("close") is None:
            continue
        bars.append({"time": timestamp, **{key: row.get(key) for key in FIELDS if key != "time"}})
    return bars


async def _find_chart(client: Any, symbol: str) -> tuple[str | None, int, int | None]:
    """The 1m chart of ``symbol`` with the most bars, and its contract id."""
    overview = await _call(client, "workspace_get_overview", {})
    best: tuple[str | None, int, int | None] = (None, 0, None)
    contract_id = None
    for module in overview.get("modules", []):
        if (
            module.get("typeKey") == "Chart"
            and (module.get("instrument") or {}).get("code") == symbol
        ):
            probe = await _call(client, "chart_get_bars", {
                "moduleId": module["id"], "count": 1, "format": "table", "fields": ["time"],
            })
            contract_id = contract_id or (probe.get("instrument") or {}).get("contractId")
            total = int(probe.get("totalBars") or 0)
            if module.get("timeFrame") == "1m" and total > best[1]:
                best = (module["id"], total, contract_id)
    return best[0], best[1], contract_id


async def _open_chart(client: Any, symbol: str, days: int, contract_id: int | None) -> str:
    opened = await _call(client, OPEN_TOOL, {
        "typeKey": "Chart",
        "instrument": {"contractId": contract_id} if contract_id else symbol,
        "timeFrame": {"minutes": 1, "daysToLoad": days},
        "placement": "newTab",
        "tabName": f"Data {symbol}",
    }, allow_open=True)
    module_id = opened["module"]["id"]
    # Wait until ATAS has finished loading history (bar count stops growing).
    previous, stable = -1, 0
    for _ in range(90):
        probe = await _call(client, "chart_get_bars", {
            "moduleId": module_id, "count": 1, "format": "table", "fields": ["time"],
        })
        total = int(probe.get("totalBars") or 0)
        stable = stable + 1 if total == previous and total > 0 else 0
        if stable >= 3:
            break
        previous = total
        await asyncio.sleep(2)
    return module_id


async def fetch_history(
    symbol: str, *, open_chart: bool, days: int, close_after: bool = True
) -> tuple[list[dict[str, Any]], str | None]:
    provider = AtasMcpProvider()
    async with provider._connected_client() as client:
        module_id, total, contract_id = await _find_chart(client, symbol)
        opened_here = False
        if open_chart and total < days * 900:  # far fewer bars than the history asked for
            module_id = await _open_chart(client, symbol, days, contract_id)
            opened_here = True
        if module_id is None:
            raise SystemExit(f"No 1-minute {symbol} chart is open in ATAS (use --open-chart).")
        try:
            return await _page_bars(client, module_id)
        finally:
            if opened_here and close_after:
                await _call(client, CLOSE_TOOL, {"moduleId": module_id}, allow_open=True)


async def _page_bars(client: Any, module_id: str) -> tuple[list[dict[str, Any]], str | None]:
    """Every loaded bar of a chart, newest page first, paging back with ``to``."""
    bars: dict[datetime, dict[str, Any]] = {}
    contract = None
    last_forming = False
    to: str | None = None
    while True:
        arguments = {"moduleId": module_id, "count": PAGE, "format": "table", "fields": FIELDS}
        if to:
            arguments["to"] = to
        payload = await _call(client, "chart_get_bars", arguments)
        if "error" in payload and not payload.get("bars"):
            raise RuntimeError(f"ATAS chart_get_bars: {payload['error']}")
        if to is None:  # first (newest) page
            security = str((payload.get("instrument") or {}).get("securityId") or "")
            contract = security.strip("#").split("@")[0] or None
            last_forming = bool(payload.get("lastBarIsForming"))
        page = parse_rows(payload)
        new = [bar for bar in page if bar["time"] not in bars]
        for bar in page:
            bars[bar["time"]] = bar
        if not new or len(page) < 2:
            break
        to = (min(bar["time"] for bar in page) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ordered = [bars[key] for key in sorted(bars)]
    if ordered and last_forming:
        ordered = ordered[:-1]  # the newest bar is still forming
    return ordered, contract


ROLLS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS futures_rolls (
        symbol VARCHAR NOT NULL,
        expiration_old DATE NOT NULL,
        switch_at TIMESTAMP NOT NULL,
        observed_gap DOUBLE,
        carry DOUBLE,
        residual DOUBLE,
        cumulative_adjustment DOUBLE,
        PRIMARY KEY (symbol, expiration_old)
    )
"""


async def fetch_continuous(symbol: str, minutes: int, days: int) -> tuple[list[dict[str, Any]], str | None]:
    """Native ``minutes`` bars of the continuous instrument from a temporary chart."""
    provider = AtasMcpProvider()
    async with provider._connected_client() as client:
        _, _, contract_id = await _find_chart(client, symbol)
        opened = await _call(client, OPEN_TOOL, {
            "typeKey": "Chart",
            "instrument": {"contractId": contract_id} if contract_id else symbol,
            "timeFrame": {"minutes": minutes, "daysToLoad": days},
            "placement": "newTab",
            "tabName": f"Data {symbol} {minutes}m",
        }, allow_open=True)
        module_id = opened["module"]["id"]
        # ATAS loads history in chunks: wait until the bar count is stable AND close to
        # what the requested days should contain (5 trading days of 23 h per week).
        expected = int(days * 5 / 7 * 23 * 60 / minutes * 0.8)
        try:
            previous, stable = -1, 0
            for _ in range(150):
                probe = await _call(client, "chart_get_bars", {
                    "moduleId": module_id, "count": 1, "format": "table", "fields": ["time"],
                })
                total = int(probe.get("totalBars") or 0)
                stable = stable + 1 if total == previous and total > 0 else 0
                if stable >= 3 and total >= expected:
                    break
                if stable >= 15:  # stable for 30 s: ATAS has no more history to give
                    break
                previous = total
                await asyncio.sleep(2)
            return await _page_bars(client, module_id)
        finally:
            await _call(client, CLOSE_TOOL, {"moduleId": module_id}, allow_open=True)


def store_continuous(symbol: str, minutes: int, bars: list[dict[str, Any]], contract: str | None, path: Path) -> tuple[int, list]:
    """Back-adjust and store native bars (and the 15m ones in market_bars)."""
    import pandas as pd

    from app.ingest.continuous_futures import back_adjust

    adjusted, rolls = back_adjust(bars, symbol)
    interval = minutes * 60
    frame = pd.DataFrame(
        [
            (symbol, bar["time"].replace(tzinfo=None), interval, bar["open"], bar["high"], bar["low"], bar["close"],
             bar.get("volume"), bar.get("bidVolume"), bar.get("askVolume"), bar.get("delta"),
             bar.get("maxDelta"), bar.get("minDelta"), bar.get("ticks"), f"{contract or symbol}:continuous")
            for bar in adjusted
        ],
        columns=["symbol", "bar_timestamp", "bar_interval_seconds", "open", "high", "low", "close",
                 "volume", "bid_volume", "ask_volume", "delta", "max_delta", "min_delta", "ticks", "contract"],
    )
    db.init_duckdb_storage(path)
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        connection.execute(ROLLS_SCHEMA)
        connection.register("new_bars", frame)
        connection.execute("INSERT OR REPLACE INTO atas_bars SELECT * FROM new_bars")
        if interval == 900:
            connection.execute(
                "INSERT OR REPLACE INTO market_bars (symbol, bar_timestamp, bar_interval_seconds, open, high, low, close) "
                "SELECT symbol, bar_timestamp, bar_interval_seconds, open, high, low, close FROM new_bars"
            )
        for roll in rolls:
            connection.execute(
                "INSERT OR REPLACE INTO futures_rolls VALUES (?, ?, ?, ?, ?, ?, ?)",
                [symbol, roll.expiration_old, roll.switch_at.replace(tzinfo=None), roll.observed_gap,
                 roll.carry, roll.residual, roll.adjustment],
            )
    return len(frame), rolls


def resample_15m(bars: list[dict[str, Any]]) -> list[tuple]:
    """Complete 15-minute OHLC buckets (all 15 minutes present)."""
    buckets: dict[datetime, list[dict[str, Any]]] = {}
    for bar in bars:
        start = bar["time"].replace(minute=bar["time"].minute - bar["time"].minute % 15, second=0, microsecond=0)
        buckets.setdefault(start, []).append(bar)
    rows = []
    for start, group in sorted(buckets.items()):
        if len(group) != 15:
            continue
        group.sort(key=lambda bar: bar["time"])
        rows.append((
            start.replace(tzinfo=None), 900,
            float(group[0]["open"]), max(float(b["high"]) for b in group),
            min(float(b["low"]) for b in group), float(group[-1]["close"]),
        ))
    return rows


def store(symbol: str, bars: list[dict[str, Any]], contract: str | None, path: Path) -> tuple[int, int]:
    import pandas as pd

    db.init_duckdb_storage(path)
    one_minute = pd.DataFrame(
        [
            (symbol, bar["time"].replace(tzinfo=None), 60, bar["open"], bar["high"], bar["low"], bar["close"],
             bar.get("volume"), bar.get("bidVolume"), bar.get("askVolume"), bar.get("delta"),
             bar.get("maxDelta"), bar.get("minDelta"), bar.get("ticks"), contract)
            for bar in bars
        ],
        columns=["symbol", "bar_timestamp", "bar_interval_seconds", "open", "high", "low", "close",
                 "volume", "bid_volume", "ask_volume", "delta", "max_delta", "min_delta", "ticks", "contract"],
    )
    fifteen = pd.DataFrame(
        [(symbol, *row) for row in resample_15m(bars)],
        columns=["symbol", "bar_timestamp", "bar_interval_seconds", "open", "high", "low", "close"],
    )
    with duckdb.connect(str(path)) as connection:
        connection.execute(ATAS_BARS_SCHEMA)
        count_sql = "SELECT COUNT(*) FROM atas_bars WHERE symbol = ?"
        before = connection.execute(count_sql, [symbol]).fetchall()[0][0]
        # Bulk insert from DataFrames (row-by-row executemany is ~100x slower).
        connection.register("new_1m", one_minute)
        connection.execute("INSERT OR REPLACE INTO atas_bars SELECT * FROM new_1m")
        after = connection.execute(count_sql, [symbol]).fetchall()[0][0]
        connection.register("new_15m", fifteen)
        connection.execute(
            "INSERT OR REPLACE INTO market_bars (symbol, bar_timestamp, bar_interval_seconds, open, high, low, close) "
            "SELECT * FROM new_15m"
        )
    return after - before, len(fifteen)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", nargs="+", default=["ES", "NQ"])
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--open-chart", action="store_true", help="Open a dedicated 1m chart with --days history")
    parser.add_argument("--duckdb", type=Path, default=db.DUCKDB_PATH)
    parser.add_argument("--apply", action="store_true", help="Write to DuckDB (default: dry run)")
    parser.add_argument(
        "--continuous-minutes", type=int, default=None,
        help="Import native N-minute bars of the continuous instrument (back-adjusted at rolls)",
    )
    args = parser.parse_args(argv)

    if args.continuous_minutes:
        for symbol in (s.upper() for s in args.symbol):
            bars, contract = asyncio.run(fetch_continuous(symbol, args.continuous_minutes, args.days))
            if not bars:
                print(f"{symbol}: no bars returned.")
                continue
            print(f"{symbol} ({contract}) {args.continuous_minutes}m: {len(bars)} bars, "
                  f"{bars[0]['time']} -> {bars[-1]['time']} UTC")
            if args.apply:
                stored, rolls = store_continuous(symbol, args.continuous_minutes, bars, contract, args.duckdb)
                print(f"  stored {stored} back-adjusted bars; rolls:")
                for roll in rolls:
                    print(f"    {roll.switch_at:%Y-%m-%d %H:%M} UTC  gap {roll.observed_gap:+8.2f}  "
                          f"carry {roll.carry:+7.2f}  residual {roll.residual:+8.2f}  cumulative {roll.adjustment:+8.2f}")
        if not args.apply:
            print("Dry run: pass --apply to write into", args.duckdb)
        return 0

    for symbol in (s.upper() for s in args.symbol):
        bars, contract = asyncio.run(fetch_history(symbol, open_chart=args.open_chart, days=args.days))
        if not bars:
            print(f"{symbol}: no bars returned.")
            continue
        span_days = (bars[-1]["time"] - bars[0]["time"]).total_seconds() / 86400
        print(f"{symbol} ({contract}): {len(bars)} 1m bars, {bars[0]['time']} -> {bars[-1]['time']} UTC ({span_days:.1f} days)")
        if args.apply:
            new_bars, buckets = store(symbol, bars, contract, args.duckdb)
            print(f"  stored: {new_bars} new 1m bars in atas_bars, {buckets} complete 15m bars in market_bars")
    if not args.apply:
        print("Dry run: pass --apply to write into", args.duckdb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
