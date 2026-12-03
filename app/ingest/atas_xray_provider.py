"""Read custom ATAS X-Ray indicator values through the local MCP server."""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

from app.ingest.atas_mcp_provider import (
    AtasMcpProvider,
    AtasMcpToolError,
    AtasMcpToolUnavailableError,
)


INDICATOR_NAMES = {
    "hedge_pressure": "Options X-Ray: Hedge Pressure",
    "expected_move": "Options X-Ray: Expected Move",
    "volume_profile": "Volume Profile & TPO",
}
_FIELD_ALIASES = {
    "module_id": ("moduleid", "module_id", "module"),
    "indicator_id": ("indicatorid", "indicator_id", "indicator"),
    "symbol": ("symbol", "instrument", "ticker"),
    "limit": ("limit", "count", "pagesize", "page_size"),
    "large_only": ("largeonly", "large_only", "onlylarge", "only_large"),
}
_MODULE_ID_FIELDS = ("moduleid", "module_id", "id")
_INDICATOR_ID_FIELDS = ("indicatorid", "indicator_id", "id")
_NAME_FIELDS = ("name", "title", "displayname", "display_name", "indicatorname")
_ACTIVE_FIELDS = ("active", "isactive", "is_active", "selected", "isselected")
_ACTIVE_ID_FIELDS = (
    "activemoduleid",
    "active_module_id",
    "focusedmoduleid",
    "focused_module_id",
    "selectedmoduleid",
    "selected_module_id",
)
_LARGE_FILTER_FIELDS = ("largeonly", "large_only", "onlylarge", "only_large")


def _normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _record_value(record: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    expected = {_normalized_key(name) for name in names}
    for key, value in record.items():
        if isinstance(key, str) and _normalized_key(key) in expected:
            return value
    return None


def _find_indicator_field(value: Any, names: tuple[str, ...]) -> Any:
    for record in _walk_records(value):
        found = _record_value(record, names)
        if found is not None:
            return found
    return None


def _walk_records(value: Any):
    if isinstance(value, Mapping):
        yield value
        for nested in value.values():
            yield from _walk_records(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_records(nested)


def _record_mentions_symbol(record: Mapping[str, Any], symbol: str) -> bool:
    symbol_fields = {
        "symbol",
        "ticker",
        "instrument",
        "instrumentname",
        "instrument_name",
        "code",
        "name",
        "title",
        "displayname",
        "display_name",
    }
    for key, value in record.items():
        if not isinstance(key, str) or _normalized_key(key) not in {
            _normalized_key(field) for field in symbol_fields
        }:
            continue
        if isinstance(value, str) and re.search(
            rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])",
            value.upper(),
        ):
            return True
        if isinstance(value, Mapping) and _record_mentions_symbol(value, symbol):
            return True
    return False


class AtasXRayProvider(AtasMcpProvider):
    """Resolve chart indicator IDs from MCP metadata before reading values."""

    @staticmethod
    def _tool(tools: list[Any], name: str) -> Any:
        for tool in tools:
            if tool.name == name:
                return tool
        raise AtasMcpToolUnavailableError(
            f"ATAS MCP no anuncia la herramienta {name}."
        )

    @classmethod
    def _arguments(
        cls,
        tool: Any,
        *,
        module_id: str | None = None,
        indicator_id: str | None = None,
        symbol: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        schema = tool.input_schema
        properties = schema.get("properties", {})
        aliases = {
            "module_id": module_id,
            "indicator_id": indicator_id,
            "symbol": symbol,
            "limit": limit,
        }
        arguments: dict[str, Any] = {}
        for purpose, value in aliases.items():
            if value is None:
                continue
            expected = {_normalized_key(name) for name in _FIELD_ALIASES[purpose]}
            for name in properties:
                if _normalized_key(name) in expected:
                    arguments[name] = value
                    break

        for name in properties:
            if _normalized_key(name) in _LARGE_FILTER_FIELDS:
                arguments[name] = True
                break

        missing = [
            name for name in schema.get("required", [])
            if name not in arguments
        ]
        if missing:
            raise AtasMcpToolUnavailableError(
                f"ATAS MCP requiere argumentos no reconocidos para {tool.name}."
            )
        return arguments

    async def _invoke(
        self,
        client: Any,
        tools: list[Any],
        name: str,
        *,
        module_id: str | None = None,
        indicator_id: str | None = None,
        symbol: str | None = None,
        limit: int | None = None,
    ) -> Any:
        tool = self._tool(tools, name)
        arguments = self._arguments(
            tool,
            module_id=module_id,
            indicator_id=indicator_id,
            symbol=symbol,
            limit=limit,
        )
        result = await client.call_tool(tool.name, arguments)
        return self._json_result(result, tool.name)

    @staticmethod
    def _active_module_id(overview: Any) -> str | None:
        for record in _walk_records(overview):
            value = _record_value(record, _ACTIVE_ID_FIELDS)
            if value is not None and str(value).strip():
                return str(value).strip()
        return None

    @staticmethod
    def _module_id(record: Mapping[str, Any]) -> str | None:
        value = _record_value(record, _MODULE_ID_FIELDS)
        if value is None or not str(value).strip():
            return None
        return str(value).strip()

    @classmethod
    def _select_active_chart(cls, overview: Any, symbol: str) -> str:
        active_id = cls._active_module_id(overview)
        candidates: list[tuple[str, bool]] = []
        for record in _walk_records(overview):
            module_id = cls._module_id(record)
            if module_id is None or not _record_mentions_symbol(record, symbol):
                continue
            active_value = _record_value(record, _ACTIVE_FIELDS)
            active = (
                active_value is True
                or isinstance(active_value, str)
                and active_value.strip().lower() in {"true", "active", "selected"}
            )
            candidates.append((module_id, active))

        if active_id is not None:
            if any(module_id == active_id for module_id, _ in candidates):
                return active_id
            raise AtasMcpToolError(
                f"El módulo activo de ATAS no corresponde al gráfico {symbol}."
            )

        active_matches = list(
            dict.fromkeys(module_id for module_id, active in candidates if active)
        )
        if len(active_matches) == 1:
            return active_matches[0]
        if len(active_matches) > 1:
            raise AtasMcpToolError(
                f"ATAS MCP reportó varios gráficos activos para {symbol}."
            )
        raise AtasMcpToolError(
            f"No se encontró un gráfico activo de {symbol} en workspace_get_overview."
        )

    @classmethod
    def _indicator_id(cls, details: Any, indicator_name: str) -> str:
        expected_name = " ".join(indicator_name.casefold().split())
        for record in _walk_records(details):
            name = _record_value(record, _NAME_FIELDS)
            indicator_id = _record_value(record, _INDICATOR_ID_FIELDS)
            if (
                isinstance(name, str)
                and " ".join(name.casefold().split()) == expected_name
                and indicator_id is not None
                and str(indicator_id).strip()
            ):
                return str(indicator_id).strip()
        raise AtasMcpToolError(
            f"No se encontró el indicador «{indicator_name}» en el gráfico activo."
        )

    async def _chart_indicators(
        self,
        client: Any,
        tools: list[Any],
        symbol: str,
    ) -> tuple[str, Any]:
        overview = await self._invoke(client, tools, "workspace_get_overview")
        module_id = self._select_active_chart(overview, symbol)
        details = await self._invoke(
            client,
            tools,
            "module_get_details",
            module_id=module_id,
        )
        return module_id, details

    async def _get_indicator_values(
        self,
        client: Any,
        tools: list[Any],
        details: Any,
        indicator_name: str,
    ) -> tuple[str, Any]:
        indicator_id = self._indicator_id(details, indicator_name)
        values = await self._invoke(
            client,
            tools,
            "indicators_get_values",
            indicator_id=indicator_id,
        )
        return indicator_id, values

    @staticmethod
    def _normalize_indicator_values(key: str, values: Any) -> Any:
        if key == "hedge_pressure":
            pressure = _find_indicator_field(
                values,
                ("hedgePressure", "pressure", "value", "current", "latest"),
            )
            if pressure is not None:
                return {"value": pressure, "raw": values}
        elif key == "expected_move":
            move = _find_indicator_field(
                values,
                ("expectedMove", "expected_move", "move", "range"),
            )
            if move is not None:
                return {"value": move, "raw": values}
        elif key == "volume_profile":
            return {
                "poc": _find_indicator_field(
                    values,
                    ("poc", "pointOfControl", "point_of_control"),
                ),
                "vah": _find_indicator_field(
                    values,
                    ("vah", "valueAreaHigh", "value_area_high"),
                ),
                "val": _find_indicator_field(
                    values,
                    ("val", "valueAreaLow", "value_area_low"),
                ),
                "raw": values,
            }
        return values

    async def get_indicator_values(
        self,
        indicator_name: str,
        *,
        symbol: str = "ES",
    ) -> Any:
        """Return raw values for an exact indicator name on the active chart."""
        normalized_symbol = symbol.strip().upper()
        if normalized_symbol not in {"ES", "NQ"}:
            raise ValueError("symbol debe ser ES o NQ.")
        if not indicator_name.strip():
            raise ValueError("indicator_name no puede estar vacío.")

        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            _, details = await self._chart_indicators(
                client,
                tools,
                normalized_symbol,
            )
            _, values = await self._get_indicator_values(
                client,
                tools,
                details,
                indicator_name.strip(),
            )
            return values

    async def get_hedge_pressure(self, *, symbol: str = "ES") -> Any:
        values = await self.get_indicator_values(
            INDICATOR_NAMES["hedge_pressure"],
            symbol=symbol,
        )
        return self._normalize_indicator_values("hedge_pressure", values)

    async def get_expected_move(self, *, symbol: str = "ES") -> Any:
        return await self.get_indicator_values(
            INDICATOR_NAMES["expected_move"],
            symbol=symbol,
        )

    async def get_volume_profile(self, *, symbol: str = "ES") -> Any:
        values = await self.get_indicator_values(
            INDICATOR_NAMES["volume_profile"],
            symbol=symbol,
        )
        return self._normalize_indicator_values("volume_profile", values)

    async def get_big_trades(self, *, symbol: str = "ES", limit: int = 10) -> Any:
        if limit < 1:
            raise ValueError("limit debe ser un entero positivo.")
        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            return await self._invoke(
                client,
                tools,
                "trades_list",
                symbol=symbol.strip().upper(),
                limit=limit,
            )

    async def get_xray_snapshot(
        self,
        *,
        symbol: str = "ES",
        trade_limit: int = 10,
    ) -> dict[str, Any]:
        normalized_symbol = symbol.strip().upper()
        if normalized_symbol not in {"ES", "NQ"}:
            raise ValueError("symbol debe ser ES o NQ.")
        if trade_limit < 1:
            raise ValueError("trade_limit debe ser un entero positivo.")

        indicators: dict[str, Any] = {}
        errors: dict[str, str] = {}
        trades: Any = None
        trades_error: str | None = None
        trades_filter_applied = False

        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            _, details = await self._chart_indicators(
                client,
                tools,
                normalized_symbol,
            )
            for key, indicator_name in INDICATOR_NAMES.items():
                try:
                    indicator_id, values = await self._get_indicator_values(
                        client,
                        tools,
                        details,
                        indicator_name,
                    )
                except AtasMcpToolUnavailableError as exc:
                    errors[key] = str(exc)
                except AtasMcpToolError as exc:
                    errors[key] = str(exc)
                else:
                    indicators[key] = {
                        "indicator_id": indicator_id,
                        "values": self._normalize_indicator_values(key, values),
                    }

            try:
                trade_tool = self._tool(tools, "trades_list")
                trade_arguments = self._arguments(
                    trade_tool,
                    symbol=normalized_symbol,
                    limit=trade_limit,
                )
                trades_filter_applied = any(
                    _normalized_key(name) in _LARGE_FILTER_FIELDS
                    for name in trade_arguments
                )
                result = await client.call_tool(trade_tool.name, trade_arguments)
                trades = self._json_result(result, trade_tool.name)
            except AtasMcpToolUnavailableError as exc:
                trades_error = str(exc)
            except AtasMcpToolError as exc:
                trades_error = str(exc)

        return {
            "symbol": normalized_symbol,
            "indicators": indicators,
            "indicator_errors": errors,
            "trades": trades,
            "trades_error": trades_error,
            "large_trades_filter_applied": trades_filter_applied,
        }
