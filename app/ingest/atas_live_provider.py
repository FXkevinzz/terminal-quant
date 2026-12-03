"""Real-time ATAS data over MCP: bars, order flow, X-Ray hedge pressure and
implied volatility, volume profile, the chart's VWAP bands, Unfinished
Auction levels, big trades (if the classic indicator is on a chart) and the
option chain of an Options Board.

Only read tools are ever called (see ``READ_ONLY_TOOLS``): this module cannot
place orders, change settings or open modules. Modules and indicators are
discovered on every session by type, because their ids are only valid for
the running ATAS session. Each section fails independently: a missing
indicator or board yields an entry in ``errors`` and the rest still loads.
"""

from __future__ import annotations

import json
import logging
import re
import time as clock
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from app.ingest.atas_mcp_provider import AtasMcpError, AtasMcpProvider
from app.quant.options_exposure import OptionQuote, expiration_datetime

logger = logging.getLogger(__name__)

READ_ONLY_TOOLS = frozenset(
    {
        "workspace_get_overview",
        "module_get_details",
        "chart_get_bars",
        "indicators_get_values",
        "options_get_board",
        "options_get_chain",
    }
)
BAR_FIELDS = ["time", "open", "high", "low", "close", "volume", "delta"]
DISCOVERY_TTL_SECONDS = 120


class AtasReadOnlyViolation(RuntimeError):
    """Raised if code tries to call an ATAS tool outside the read-only list."""


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    text = value.rstrip("Z")
    # ATAS sends up to 7 fractional digits; Python accepts 6.
    text = re.sub(r"(\.\d{6})\d+", r"\1", text)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _table_rows(payload: Mapping[str, Any], rows_key: str = "bars") -> list[dict[str, Any]]:
    rows = payload.get(rows_key) or []
    columns = payload.get("columns")
    if columns and rows and isinstance(rows[0], list):
        return [dict(zip(columns, row)) for row in rows]
    return [row for row in rows if isinstance(row, dict)]


def _contract_code(instrument: Mapping[str, Any] | None) -> Optional[str]:
    """'#ESZ6@CME' -> 'ESZ6'."""
    if not isinstance(instrument, Mapping):
        return None
    security = str(instrument.get("securityId") or "")
    match = re.match(r"#?([A-Z0-9]+)@", security)
    return match.group(1) if match else None


def parse_bars(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    bars = []
    for row in _table_rows(payload):
        timestamp = _parse_time(row.get("time"))
        values = {key: _number(row.get(key)) for key in ("open", "high", "low", "close")}
        if timestamp is None or any(value is None for value in values.values()):
            continue
        bars.append(
            {
                "time": int(timestamp.timestamp()),
                **values,
                "volume": _number(row.get("volume")) or 0.0,
                "delta": _number(row.get("delta")) or 0.0,
            }
        )
    return bars


def parse_hedge_pressure(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    names = {
        "MM delta change": "mm_delta_change",
        "Moving average": "moving_average",
        "Part from price moves": "from_price",
        "Part from client trades and time": "from_flow",
    }
    series = []
    for row in _table_rows(payload):
        timestamp = _parse_time(row.get("time"))
        if timestamp is None:
            continue
        point = {"time": int(timestamp.timestamp())}
        for source, target in names.items():
            point[target] = _number(row.get(source))
        series.append(point)
    return series


def parse_volume_profile(payload: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    profiles = [profile for profile in payload.get("profiles") or [] if isinstance(profile, Mapping)]
    if not profiles:
        return None
    latest = profiles[-1]
    poc = latest.get("poc") or {}
    value_area = latest.get("valueArea") or {}
    return {
        "from": latest.get("from"),
        "to": latest.get("to"),
        "complete": bool(latest.get("isComplete")),
        "volume": _number(latest.get("volume")),
        "delta": _number(latest.get("delta")),
        "poc": _number(poc.get("price")),
        "vah": _number(value_area.get("high")),
        "val": _number(value_area.get("low")),
        "levels": [
            {
                "price": _number(level.get("price")),
                "volume": _number(level.get("volume")),
                "delta": _number(level.get("delta")),
            }
            for level in latest.get("levels") or []
            if isinstance(level, Mapping) and _number(level.get("price")) is not None
        ],
    }


_VWAP_SERIES = {
    "VWAP|TWAP": "vwap",
    "Upper Deviation 1": "upper_1",
    "Lower Deviation 1": "lower_1",
    "Upper Deviation 2": "upper_2",
    "Lower Deviation 2": "lower_2",
}


def parse_vwap_bands(payload: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Last value of the chart's VWAP/TWAP indicator and its ±1σ/±2σ deviation bands."""
    rows = _table_rows(payload)
    for row in reversed(rows):
        values = {target: _number(row.get(source)) for source, target in _VWAP_SERIES.items()}
        if values["vwap"] is not None:
            timestamp = _parse_time(row.get("time"))
            return {"time": int(timestamp.timestamp()) if timestamp else None, **values}
    return None


def parse_unfinished_auctions(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Untouched Unfinished Auction levels (``levelsTillTouch`` with isTouched false), oldest first."""
    levels = []
    for level in payload.get("levelsTillTouch") or []:
        if not isinstance(level, Mapping) or level.get("isTouched"):
            continue
        price = _number(level.get("price"))
        since = _parse_time(level.get("fromTime"))
        if price is None:
            continue
        levels.append({"price": price, "since": int(since.timestamp()) if since else None})
    return levels


def parse_xray_iv(payload: Mapping[str, Any]) -> Optional[float]:
    """Last value of the Options X-Ray Implied Volatility line (percent)."""
    for row in reversed(_table_rows(payload)):
        value = _number(row.get("Options X-Ray: Implied Volatility"))
        if value is not None:
            return value
    return None


_BIG_TRADE_SIDE = re.compile(r"\[(buy|sell)\]", re.IGNORECASE)


def parse_big_trades(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    trades = []
    for row in _table_rows(payload):
        timestamp = _parse_time(row.get("time"))
        selections = row.get("Price selections") or []
        if timestamp is None or not isinstance(selections, list):
            continue
        for selection in selections:
            if not isinstance(selection, Mapping):
                continue
            side_match = _BIG_TRADE_SIDE.search(str(selection.get("tooltip") or ""))
            low, high = _number(selection.get("minPrice")), _number(selection.get("maxPrice"))
            if low is None or high is None:
                continue
            trades.append(
                {
                    "time": int(timestamp.timestamp()),
                    "price": (low + high) / 2,
                    "size": _number(selection.get("value")),
                    "side": side_match.group(1).lower() if side_match else None,
                }
            )
    return trades


def parse_option_chain(payload: Mapping[str, Any], contract: Optional[str]) -> tuple[list[OptionQuote], dict[str, Any]]:
    """Option quotes of the series whose underlying is ``contract``."""
    quotes: list[OptionQuote] = []
    meta: dict[str, Any] = {"series": [], "withheld": set(), "skipped_series": []}
    for series in payload.get("series") or []:
        if not isinstance(series, Mapping):
            continue
        underlying = series.get("underlyingContract")
        if contract and underlying and underlying != contract:
            meta["skipped_series"].append(series.get("code"))
            continue
        expiration = series.get("expiration")
        if not expiration:
            continue
        withheld = (series.get("withheld") or {}).get("fields") or []
        meta["withheld"].update(withheld)
        meta["series"].append(
            {
                "code": series.get("code"),
                "expiration": expiration,
                "type": series.get("type"),
                "strikes_shown": series.get("strikesShown"),
                "strikes_total": series.get("strikesTotal"),
            }
        )
        expires_at = expiration_datetime(expiration)
        for row in _table_rows(series, "rows"):
            strike = _number(row.get("strike"))
            if strike is None:
                continue
            for prefix, is_call in (("call", True), ("put", False)):
                oi = _number(row.get(f"{prefix}Oi")) or 0.0
                if oi <= 0:
                    continue
                iv_percent = _number(row.get(f"{prefix}Iv"))
                quotes.append(
                    OptionQuote(
                        expiration=expires_at,
                        strike=strike,
                        is_call=is_call,
                        open_interest=oi,
                        bid=_number(row.get(f"{prefix}Bid")),
                        ask=_number(row.get(f"{prefix}Ask")),
                        last=_number(row.get(f"{prefix}Last")),
                        volume=_number(row.get(f"{prefix}Volume")),
                        iv=iv_percent / 100 if iv_percent else None,
                        series=str(series.get("code") or ""),
                    )
                )
    meta["withheld"] = sorted(meta["withheld"])
    return quotes, meta


def _is_symbol(code: str, symbol: str) -> bool:
    """'NQ' (continuous) or a dated contract of it such as 'NQZ6' / 'NQH27'."""
    return code == symbol or re.fullmatch(rf"{re.escape(symbol)}[FGHJKMNQUVXZ]\d{{1,2}}", code) is not None


class AtasLiveProvider:
    def __init__(self, mcp: Optional[AtasMcpProvider] = None) -> None:
        self._mcp = mcp
        self._discovery: dict[str, tuple[float, dict[str, Any]]] = {}

    def _provider(self) -> AtasMcpProvider:
        if self._mcp is None:
            self._mcp = AtasMcpProvider()
        return self._mcp

    @staticmethod
    async def _call(client: Any, tool: str, arguments: dict[str, Any]) -> Any:
        if tool not in READ_ONLY_TOOLS:
            raise AtasReadOnlyViolation(f"Herramienta ATAS no permitida: {tool}")
        result = await client.call_tool(tool, arguments)
        if getattr(result, "is_error", False):
            text = " ".join(getattr(block, "text", "") for block in result.content)
            raise AtasMcpError(f"ATAS {tool}: {text[:300]}")
        if getattr(result, "structured_content", None) is not None:
            return result.structured_content
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        return json.loads(text) if text else {}

    async def _discover(self, client: Any, symbol: str) -> dict[str, Any]:
        cached = self._discovery.get(symbol)
        if cached and clock.monotonic() - cached[0] < DISCOVERY_TTL_SECONDS:
            return cached[1]
        overview = await self._call(client, "workspace_get_overview", {})
        modules = [module for module in overview.get("modules", []) if isinstance(module, Mapping)]
        charts = [
            module for module in modules
            if module.get("typeKey") == "Chart"
            and (module.get("instrument") or {}).get("code") == symbol
        ]
        bar_chart = next((chart for chart in charts if chart.get("timeFrame") == "1m"), charts[0] if charts else None)
        indicators: dict[str, tuple[str, str]] = {}
        for chart in charts:
            details = await self._call(client, "module_get_details", {"moduleId": chart["id"]})
            for indicator in details.get("indicators", []):
                type_key = indicator.get("typeKey")
                # Prefer the instance on the 1m chart when the same type is on several.
                if type_key and (type_key not in indicators or chart is bar_chart):
                    indicators[type_key] = (chart["id"], indicator["id"])
        board = next(
            (
                module for module in modules
                if module.get("typeKey") == "OptionsBoard"
                and _is_symbol(str((module.get("instrument") or {}).get("code") or ""), symbol)
            ),
            None,
        )
        found = {
            "bar_chart": bar_chart["id"] if bar_chart else None,
            "bar_chart_period": bar_chart.get("timeFrame") if bar_chart else None,
            "indicators": indicators,
            "options_board": board["id"] if board else None,
        }
        self._discovery[symbol] = (clock.monotonic(), found)
        return found

    async def collect(self, symbol: str = "ES", *, bar_count: int = 390) -> dict[str, Any]:
        symbol = symbol.upper()
        snapshot: dict[str, Any] = {
            "symbol": symbol,
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "connected": False,
            "errors": {},
        }
        errors: dict[str, str] = snapshot["errors"]
        try:
            async with self._provider()._connected_client() as client:
                snapshot["connected"] = True
                found = await self._discover(client, symbol)
                snapshot["sources"] = {
                    "bar_chart_period": found["bar_chart_period"],
                    "indicators": sorted(found["indicators"]),
                    "options_board": bool(found["options_board"]),
                }
                indicators = found["indicators"]
                contract = None

                if found["bar_chart"]:
                    try:
                        payload = await self._call(client, "chart_get_bars", {
                            "moduleId": found["bar_chart"], "count": bar_count,
                            "format": "table", "fields": BAR_FIELDS,
                        })
                        snapshot["bars"] = parse_bars(payload)
                        snapshot["instrument"] = payload.get("instrument")
                        snapshot["data_source"] = payload.get("dataSource")
                        contract = _contract_code(payload.get("instrument"))
                    except (AtasMcpError, KeyError, ValueError) as exc:
                        errors["bars"] = str(exc)
                else:
                    errors["bars"] = f"No hay un gráfico de {symbol} abierto en ATAS."

                async def indicator(type_key: str, label: str, **arguments: Any) -> Optional[Any]:
                    location = indicators.get(type_key)
                    if location is None:
                        errors[label] = f"Indicador {type_key} no está en ningún gráfico de {symbol}."
                        return None
                    try:
                        return await self._call(client, "indicators_get_values", {
                            "moduleId": location[0], "indicatorId": location[1], **arguments,
                        })
                    except (AtasMcpError, ValueError) as exc:
                        errors[label] = str(exc)
                        return None

                payload = await indicator("HedgePressure", "hedge_pressure", count=96, format="table")
                if payload is not None:
                    snapshot["hedge_pressure"] = parse_hedge_pressure(payload)
                payload = await indicator("MarketProfiliesSettings", "volume_profile", count=1, levels=80)
                if payload is not None:
                    snapshot["volume_profile"] = parse_volume_profile(payload)
                # Indicators of the trader's template that expose values. Optional: a chart
                # without them is a template choice, not an error (Adaptive Big Trades,
                # Key Levels or Expected Move draw themselves and expose nothing).
                optional = {
                    "VWAP": ("vwap_bands", parse_vwap_bands, {"count": 1, "format": "table"}),
                    "UnfinishedAuctionMod": ("unfinished_auctions", parse_unfinished_auctions, {"count": 1}),
                    "OptionsImpliedVolatility": ("xray_iv", parse_xray_iv, {"count": 3, "format": "table"}),
                    "BigTrades": ("big_trades", parse_big_trades, {"count": 120}),
                }
                for type_key, (label, parser, arguments) in optional.items():
                    if type_key not in indicators:
                        continue
                    payload = await indicator(type_key, label, **arguments)
                    if payload is not None:
                        snapshot[label] = parser(payload)

                if found["options_board"]:
                    try:
                        payload = await self._call(client, "options_get_chain", {
                            "moduleId": found["options_board"], "format": "table",
                        })
                        quotes, meta = parse_option_chain(payload, contract)
                        snapshot["option_quotes"] = quotes
                        snapshot["options_meta"] = meta
                    except (AtasMcpError, ValueError) as exc:
                        errors["options"] = str(exc)
                else:
                    errors["options"] = (
                        f"No hay un Options Board de {symbol} abierto en ATAS: ábrelo para "
                        "calcular GEX/DEX/Vanna/Charm desde la cadena."
                    )
        except AtasMcpError as exc:
            snapshot["connected"] = False
            errors["connection"] = str(exc)
        return snapshot
