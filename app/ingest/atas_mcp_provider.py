"""Read-only live market data client for the local ATAS MCP server."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Iterable, Mapping

import httpx2
from dotenv import dotenv_values, load_dotenv
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ATAS_MCP_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_MCP_URL = "http://127.0.0.1:4823/mcp"
logger = logging.getLogger(__name__)
TOOL_ALIASES = {
    "quote": ("atas_quote", "get_quote", "market_get_quote"),
    "dom": ("atas_dom", "get_dom", "market_get_dom"),
    "cvd": (
        "atas_cvd",
        "get_cvd",
        "get_cumulative_delta",
        "atas_cumulative_delta",
        "market_get_cvd",
    ),
}
_SYMBOL_ARGUMENT_NAMES = ("symbol", "instrument", "ticker")


class AtasMcpError(RuntimeError):
    """Base error for ATAS MCP connection and tool failures."""

    code = "atas_mcp_error"


class AtasMcpConfigurationError(AtasMcpError):
    """Raised when the ATAS MCP token is missing."""

    code = "configuration_error"


class AtasMcpAuthenticationError(AtasMcpError):
    """Raised when ATAS MCP rejects the configured token."""

    code = "authentication_error"


class AtasMcpUnavailableError(AtasMcpError):
    """Raised when the local ATAS MCP endpoint cannot be reached."""

    code = "server_unavailable"


class AtasMcpToolUnavailableError(AtasMcpError):
    """Raised when a required read-only MCP tool is not exposed."""

    code = "tool_unavailable"


class AtasMcpToolError(AtasMcpError):
    """Raised when an MCP tool fails or returns non-JSON content."""

    code = "tool_error"


def load_atas_mcp_environment() -> bool:
    """Load the project .env explicitly and report whether a non-empty token exists."""
    load_dotenv(dotenv_path=ATAS_MCP_ENV_PATH, override=False)
    if os.getenv("ATAS_MCP_TOKEN", "").strip():
        return True

    file_token = dotenv_values(dotenv_path=ATAS_MCP_ENV_PATH).get("ATAS_MCP_TOKEN")
    if isinstance(file_token, str) and file_token.strip():
        os.environ["ATAS_MCP_TOKEN"] = file_token.strip()
    return bool(os.getenv("ATAS_MCP_TOKEN", "").strip())


class AtasMcpProvider:
    def __init__(
        self,
        url: str = DEFAULT_MCP_URL,
        *,
        token: str | None = None,
    ) -> None:
        load_atas_mcp_environment()
        resolved_token = (token or os.getenv("ATAS_MCP_TOKEN", "")).strip()
        if not resolved_token:
            raise AtasMcpConfigurationError(
                "Falta ATAS_MCP_TOKEN en el .env de la raíz del proyecto."
            )

        self.url = url
        if resolved_token.lower().startswith("bearer "):
            resolved_token = resolved_token[7:].strip()
        if not resolved_token:
            raise AtasMcpConfigurationError(
                "ATAS_MCP_TOKEN debe contener un valor después de 'Bearer'."
            )
        self._headers = {"Authorization": f"Bearer {resolved_token}"}

    @staticmethod
    def _as_number(value: Any) -> float | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _number_field(cls, payload: Any, *keys: str) -> float | None:
        if not isinstance(payload, Mapping):
            return None
        for key in keys:
            value = payload.get(key)
            number = cls._as_number(value)
            if number is not None:
                return number
            if isinstance(value, Mapping):
                for nested_key in ("price", "value", "last"):
                    number = cls._as_number(value.get(nested_key))
                    if number is not None:
                        return number
        return None

    @staticmethod
    def _instrument_symbol(payload: Mapping[str, Any]) -> str | None:
        symbol = payload.get("symbol") or payload.get("ticker")
        if isinstance(symbol, str) and symbol.strip():
            return symbol.strip().upper()
        instrument = payload.get("instrument")
        if isinstance(instrument, Mapping):
            for key in ("code", "symbol", "name"):
                value = instrument.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().upper()
        return None

    @classmethod
    def _derive_cvd(cls, payload: Any) -> dict[str, Any] | None:
        if not isinstance(payload, Mapping):
            return None
        cumulative_bids = cls._number_field(
            payload,
            "cumulativeBidsVolume",
            "cumulative_bids_volume",
        )
        cumulative_asks = cls._number_field(
            payload,
            "cumulativeAsksVolume",
            "cumulative_asks_volume",
        )
        if cumulative_bids is None or cumulative_asks is None:
            return None
        result: dict[str, Any] = {
            "cvd": cumulative_asks - cumulative_bids,
            "cumulative_bids_volume": cumulative_bids,
            "cumulative_asks_volume": cumulative_asks,
            "source": "cumulative_volume_difference",
        }
        symbol = cls._instrument_symbol(payload)
        if symbol is not None:
            result["symbol"] = symbol
        return result

    @classmethod
    def _normalize_quote(cls, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise AtasMcpToolError(
                "ATAS MCP devolvió una cotización con formato no válido."
            )
        quote = dict(payload)
        symbol = cls._instrument_symbol(payload)
        if symbol is not None:
            quote.setdefault("symbol", symbol)

        fields = {
            "last": cls._number_field(
                payload,
                "lastTrade",
                "last",
                "lastPrice",
                "last_price",
            ),
            "best_bid": cls._number_field(
                payload,
                "bestBid",
                "best_bid",
                "bid",
            ),
            "best_ask": cls._number_field(
                payload,
                "bestAsk",
                "best_ask",
                "ask",
            ),
            "cumulative_bids_volume": cls._number_field(
                payload,
                "cumulativeBidsVolume",
                "cumulative_bids_volume",
            ),
            "cumulative_asks_volume": cls._number_field(
                payload,
                "cumulativeAsksVolume",
                "cumulative_asks_volume",
            ),
        }
        quote.update({key: value for key, value in fields.items() if value is not None})
        cvd = cls._derive_cvd(quote)
        if cvd is not None:
            quote.update(cvd)
        if not any(
            quote.get(key) is not None
            for key in ("last", "best_bid", "best_ask")
        ):
            raise AtasMcpToolError(
                "ATAS MCP devolvió una cotización sin precios utilizables."
            )
        return quote

    @classmethod
    def _normalize_dom(cls, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise AtasMcpToolError(
                "ATAS MCP devolvió un DOM con formato no válido."
            )
        dom = dict(payload)
        symbol = cls._instrument_symbol(payload)
        if symbol is not None:
            dom.setdefault("symbol", symbol)
        for side, field_name in (("bids", "bid_size"), ("asks", "ask_size")):
            levels = payload.get(side)
            if not isinstance(levels, list):
                continue
            sizes = []
            for level in levels:
                if isinstance(level, Mapping):
                    size = cls._number_field(
                        level,
                        "volume",
                        "size",
                        "quantity",
                        "qty",
                    )
                elif isinstance(level, (list, tuple)) and len(level) > 1:
                    size = cls._as_number(level[1])
                else:
                    size = cls._as_number(level)
                if size is not None and size >= 0:
                    sizes.append(size)
            if sizes:
                dom[field_name] = sum(sizes)
        return dom

    @classmethod
    def _normalize_cvd(cls, payload: Any, symbol: str | None) -> dict[str, Any]:
        if isinstance(payload, Mapping):
            result = dict(payload)
            value = cls._number_field(
                payload,
                "cvd",
                "cumulative_delta",
                "cumulativeDelta",
                "delta",
                "net_delta",
            )
            if value is None:
                derived = cls._derive_cvd(payload)
                if derived is not None:
                    result.update(derived)
                    return result
        else:
            result = {}
            value = cls._as_number(payload)
        if value is None:
            raise AtasMcpToolError("ATAS MCP devolvió CVD sin un valor numérico.")
        result["cvd"] = value
        result.setdefault("source", "mcp")
        resolved_symbol = (
            cls._instrument_symbol(payload)
            if isinstance(payload, Mapping)
            else None
        ) or symbol
        if resolved_symbol is not None:
            result.setdefault("symbol", resolved_symbol.upper())
        return result

    def _log_connection_error(self, exc: Exception) -> None:
        message = self._redact_secrets(str(exc))
        logger.error(
            "Error de conexión/handshake MCP (%s): %s",
            type(exc).__name__,
            message,
        )

    def _redact_secrets(self, message: str) -> str:
        authorization = self._headers["Authorization"]
        token = authorization.partition(" ")[2]
        for secret in (authorization, token):
            if secret:
                message = message.replace(secret, "[REDACTED]")
        return message

    @asynccontextmanager
    async def _connected_client(self) -> AsyncGenerator[Client, None]:
        try:
            async with httpx2.AsyncClient(
                headers=self._headers,
                timeout=httpx2.Timeout(
                    connect=30.0,
                    read=300.0,
                    write=30.0,
                    pool=30.0,
                ),
            ) as http_client:
                transport = streamable_http_client(
                    self.url,
                    http_client=http_client,
                )
                async with Client(transport) as client:
                    yield client
        except httpx2.HTTPStatusError as exc:
            self._log_connection_error(exc)
            if exc.response.status_code in (401, 403):
                raise AtasMcpAuthenticationError(
                    "ATAS MCP rechazó el token de autorización."
                ) from exc
            raise AtasMcpUnavailableError(
                f"ATAS MCP respondió HTTP {exc.response.status_code}."
            ) from exc
        except httpx2.TransportError as exc:
            self._log_connection_error(exc)
            raise AtasMcpUnavailableError(
                f"No se pudo conectar con el servidor MCP de ATAS "
                f"({type(exc).__name__})."
            ) from exc
        except MCPError as exc:
            self._log_connection_error(exc)
            raise AtasMcpUnavailableError(
                f"Falló la negociación del protocolo MCP con ATAS "
                f"({type(exc).__name__})."
            ) from exc
        except RuntimeError as exc:
            self._log_connection_error(exc)
            raise AtasMcpUnavailableError(
                f"Falló la conexión MCP con ATAS ({type(exc).__name__})."
            ) from exc
        except ExceptionGroup as exc:
            nested_errors = self._exception_leaves(exc)
            if not nested_errors:
                self._log_connection_error(exc)
            for nested_error in nested_errors:
                self._log_connection_error(nested_error)
                if isinstance(nested_error, AtasMcpError):
                    raise nested_error from exc
                if isinstance(nested_error, httpx2.HTTPStatusError):
                    if nested_error.response.status_code in (401, 403):
                        raise AtasMcpAuthenticationError(
                            "ATAS MCP rechazó el token de autorización."
                        ) from exc
                    raise AtasMcpUnavailableError(
                        f"ATAS MCP respondió HTTP "
                        f"{nested_error.response.status_code}."
                    ) from exc
                if isinstance(nested_error, httpx2.TransportError):
                    raise AtasMcpUnavailableError(
                        f"No se pudo conectar con el servidor MCP de ATAS "
                        f"({type(nested_error).__name__})."
                    ) from exc
                if isinstance(nested_error, MCPError):
                    raise AtasMcpUnavailableError(
                        f"Falló la negociación del protocolo MCP con ATAS "
                        f"({type(nested_error).__name__})."
                    ) from exc
                if isinstance(nested_error, RuntimeError):
                    raise AtasMcpUnavailableError(
                        f"Falló la conexión MCP con ATAS "
                        f"({type(nested_error).__name__})."
                    ) from exc
            raise AtasMcpUnavailableError(
                "La sesión MCP de ATAS terminó con un error agrupado."
            ) from exc

    @staticmethod
    def _exception_leaves(error: ExceptionGroup) -> list[Exception]:
        leaves: list[Exception] = []
        for nested_error in error.exceptions:
            if isinstance(nested_error, ExceptionGroup):
                leaves.extend(AtasMcpProvider._exception_leaves(nested_error))
            elif isinstance(nested_error, Exception):
                leaves.append(nested_error)
        return leaves

    @staticmethod
    def _select_tool(tools: list[Any], category: str) -> Any:
        available = {tool.name: tool for tool in tools}
        for alias in TOOL_ALIASES[category]:
            if alias in available:
                return available[alias]
        raise AtasMcpToolUnavailableError(
            f"ATAS MCP no anuncia una herramienta para {category}."
        )

    @staticmethod
    def _build_arguments(
        tool: Any,
        *,
        symbol: str | None,
        levels: int | None,
    ) -> tuple[dict[str, Any], bool]:
        schema = tool.input_schema
        properties = schema.get("properties", {})
        arguments: dict[str, Any] = {}
        symbol_scoped = False

        if symbol is not None:
            for name in _SYMBOL_ARGUMENT_NAMES:
                if name in properties:
                    arguments[name] = symbol
                    symbol_scoped = True
                    break
        if levels is not None and "levels" in properties:
            arguments["levels"] = levels

        missing = [
            name for name in schema.get("required", [])
            if name not in arguments
        ]
        if missing:
            raise AtasMcpToolUnavailableError(
                f"ATAS MCP requiere argumentos no configurados para {tool.name}."
            )
        return arguments, symbol_scoped

    @staticmethod
    def _json_result(result: Any, tool_name: str) -> Any:
        if result.is_error:
            raise AtasMcpToolError(f"Falló la herramienta ATAS {tool_name}.")
        if result.structured_content is not None:
            return result.structured_content

        text = "\n".join(
            block.text
            for block in result.content
            if isinstance(block, TextContent)
        )
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise AtasMcpToolError(
                f"ATAS MCP devolvió una respuesta no JSON en {tool_name}."
            ) from exc

    async def _call_tool(
        self,
        client: Client,
        tools: list[Any],
        category: str,
        *,
        symbol: str | None = None,
        levels: int | None = None,
    ) -> tuple[Any, bool]:
        tool = self._select_tool(tools, category)
        arguments, symbol_scoped = self._build_arguments(
            tool,
            symbol=symbol,
            levels=levels,
        )
        result = await client.call_tool(tool.name, arguments)
        return self._json_result(result, tool.name), symbol_scoped

    async def get_quote(self, symbol: str | None = None) -> Any:
        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            result, _ = await self._call_tool(
                client,
                tools,
                "quote",
                symbol=symbol,
            )
            return self._normalize_quote(result)

    async def get_dom(
        self,
        symbol: str | None = None,
        *,
        levels: int = 15,
    ) -> Any:
        if levels < 1:
            raise ValueError("levels debe ser un entero positivo.")
        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            result, _ = await self._call_tool(
                client,
                tools,
                "dom",
                symbol=symbol,
                levels=levels,
            )
            return self._normalize_dom(result)

    async def get_cvd(self, symbol: str | None = None) -> Any:
        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            try:
                result, _ = await self._call_tool(
                    client,
                    tools,
                    "cvd",
                    symbol=symbol,
                )
            except AtasMcpToolUnavailableError:
                quote, _ = await self._call_tool(
                    client,
                    tools,
                    "quote",
                    symbol=symbol,
                )
                derived = self._derive_cvd(self._normalize_quote(quote))
                if derived is None:
                    raise AtasMcpToolUnavailableError(
                        "ATAS MCP no expone CVD ni volúmenes acumulados para derivarlo."
                    )
                return derived
            return self._normalize_cvd(result, symbol)

    async def get_market_snapshots(
        self,
        symbols: Iterable[str],
        *,
        dom_levels: int = 15,
    ) -> dict[str, dict[str, Any]]:
        normalized_symbols = tuple(
            dict.fromkeys(symbol.strip().upper() for symbol in symbols if symbol.strip())
        )
        if not normalized_symbols:
            return {}

        snapshots: dict[str, dict[str, Any]] = {}
        async with self._connected_client() as client:
            tools = (await client.list_tools()).tools
            for symbol in normalized_symbols:
                snapshot: dict[str, Any] = {
                    "symbol": symbol,
                    "quote": None,
                    "dom": None,
                    "cvd": None,
                    "symbol_scoped": {},
                    "errors": {},
                }
                for category in ("quote", "dom"):
                    try:
                        result, symbol_scoped = await self._call_tool(
                            client,
                            tools,
                            category,
                            symbol=symbol,
                            levels=dom_levels if category == "dom" else None,
                        )
                        result = (
                            self._normalize_quote(result)
                            if category == "quote"
                            else self._normalize_dom(result)
                        )
                    except (
                        AtasMcpError,
                        httpx2.HTTPStatusError,
                        httpx2.TransportError,
                        MCPError,
                        RuntimeError,
                        ExceptionGroup,
                    ) as exc:
                        snapshot["errors"][category] = self._redact_secrets(str(exc))
                        logger.warning(
                            "ATAS %s read failed for %s (%s).",
                            category,
                            symbol,
                            type(exc).__name__,
                        )
                    else:
                        snapshot[category] = result
                        snapshot["symbol_scoped"][category] = symbol_scoped

                try:
                    cvd, symbol_scoped = await self._call_tool(
                        client,
                        tools,
                        "cvd",
                        symbol=symbol,
                    )
                    cvd = self._normalize_cvd(cvd, symbol)
                except AtasMcpToolUnavailableError:
                    cvd = self._derive_cvd(snapshot.get("quote"))
                    if cvd is None:
                        snapshot["errors"]["cvd"] = (
                            "ATAS MCP no expone CVD ni volúmenes acumulados para derivarlo."
                        )
                    else:
                        snapshot["cvd"] = cvd
                        snapshot["symbol_scoped"]["cvd"] = bool(
                            snapshot["symbol_scoped"].get("quote")
                        )
                except (
                    AtasMcpError,
                    httpx2.HTTPStatusError,
                    httpx2.TransportError,
                    MCPError,
                    RuntimeError,
                    ExceptionGroup,
                ) as exc:
                    snapshot["errors"]["cvd"] = self._redact_secrets(str(exc))
                    logger.warning(
                        "ATAS CVD read failed for %s (%s).",
                        symbol,
                        type(exc).__name__,
                    )
                else:
                    snapshot["cvd"] = cvd
                    snapshot["symbol_scoped"]["cvd"] = symbol_scoped
                snapshots[symbol] = snapshot
        return snapshots
