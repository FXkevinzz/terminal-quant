"""Cached ATAS order-flow analysis shared by the API and dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import logging
import math
from typing import Any

from app.ingest.atas_mcp_provider import AtasMcpError, AtasMcpProvider


logger = logging.getLogger(__name__)
ATAS_SYMBOLS = ("ES", "NQ")
POLL_INTERVAL_SECONDS = 10


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _dom_sizes(dom: Any) -> tuple[float | None, float | None]:
    if not isinstance(dom, Mapping):
        return None, None

    bid_size = _finite_number(dom.get("bid_size"))
    ask_size = _finite_number(dom.get("ask_size"))
    if bid_size is not None and ask_size is not None:
        return bid_size, ask_size

    def total(levels: Any) -> float | None:
        if not isinstance(levels, list):
            return None
        sizes = []
        for level in levels:
            if isinstance(level, Mapping):
                size = next(
                    (
                        _finite_number(level.get(key))
                        for key in ("size", "volume", "quantity", "qty")
                        if _finite_number(level.get(key)) is not None
                    ),
                    None,
                )
            elif isinstance(level, (list, tuple)) and len(level) > 1:
                size = _finite_number(level[1])
            else:
                size = _finite_number(level)
            if size is not None and size >= 0:
                sizes.append(size)
        return sum(sizes) if sizes else None

    return total(dom.get("bids")), total(dom.get("asks"))


def evaluate_order_flow_bias(snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    """Classify CVD and DOM alignment without treating missing data as a signal."""
    if not isinstance(snapshot, Mapping):
        return {
            "status": "unavailable",
            "label": "Datos ATAS no disponibles",
            "direction": None,
            "cvd": None,
            "bid_size": None,
            "ask_size": None,
        }

    cvd_payload = snapshot.get("cvd")
    quote = snapshot.get("quote")
    cvd = None
    if isinstance(cvd_payload, Mapping):
        cvd = _finite_number(cvd_payload.get("cvd"))
    if cvd is None and isinstance(quote, Mapping):
        cvd = _finite_number(quote.get("cvd"))
        if cvd is None:
            asks = _finite_number(quote.get("cumulative_asks_volume"))
            bids = _finite_number(quote.get("cumulative_bids_volume"))
            if asks is not None and bids is not None:
                cvd = asks - bids

    bid_size, ask_size = _dom_sizes(snapshot.get("dom"))
    base = {
        "cvd": cvd,
        "bid_size": bid_size,
        "ask_size": ask_size,
    }
    if cvd is None or bid_size is None or ask_size is None:
        return {
            **base,
            "status": "unavailable",
            "label": "Datos CVD/DOM incompletos",
            "direction": None,
        }

    cvd_direction = 1 if cvd > 0 else -1 if cvd < 0 else 0
    dom_direction = 1 if bid_size > ask_size else -1 if ask_size > bid_size else 0
    if cvd_direction and cvd_direction == dom_direction:
        direction = "bullish" if cvd_direction > 0 else "bearish"
        label = (
            "Sesgo Comprador Fuerte"
            if direction == "bullish"
            else "Sesgo Vendedor Fuerte"
        )
        status = "aligned"
    else:
        direction = None
        label = "Indecisión"
        status = "divergent" if cvd_direction and dom_direction else "balanced"

    return {
        **base,
        "status": status,
        "label": label,
        "direction": direction,
    }


class AtasAnalyzer:
    """Poll ATAS once per interval and retain independent ES/NQ snapshots."""

    def __init__(
        self,
        *,
        provider_factory: Callable[[], AtasMcpProvider] = AtasMcpProvider,
        poll_interval_seconds: float = POLL_INTERVAL_SECONDS,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds debe ser positivo.")
        self._provider_factory = provider_factory
        self.poll_interval_seconds = poll_interval_seconds
        self._snapshots: dict[str, dict[str, Any] | None] = {
            symbol: None for symbol in ATAS_SYMBOLS
        }
        self._symbol_errors: dict[str, str | None] = {
            symbol: None for symbol in ATAS_SYMBOLS
        }
        self._connected = False
        self._checked_at: datetime | None = None
        self._connection_error: str | None = None

    @property
    def latest_snapshots(self) -> dict[str, dict[str, Any] | None]:
        return dict(self._snapshots)

    @property
    def connection_error(self) -> str | None:
        return self._connection_error

    async def poll_once(self) -> None:
        try:
            snapshots = await self._provider_factory().get_market_snapshots(
                ATAS_SYMBOLS
            )
        except AtasMcpError as exc:
            self._snapshots = {symbol: None for symbol in ATAS_SYMBOLS}
            self._symbol_errors = {symbol: str(exc) for symbol in ATAS_SYMBOLS}
            self._connected = False
            self._connection_error = str(exc)
        else:
            next_snapshots: dict[str, dict[str, Any] | None] = {}
            next_errors: dict[str, str | None] = {}
            for symbol in ATAS_SYMBOLS:
                snapshot = snapshots.get(symbol)
                if not isinstance(snapshot, dict):
                    next_snapshots[symbol] = None
                    next_errors[symbol] = "No se recibió una lectura para este símbolo."
                    continue
                errors = snapshot.get("errors", {})
                error_message = (
                    "; ".join(
                        f"{category.upper()}: {message}"
                        for category, message in errors.items()
                        if message
                    )
                    if isinstance(errors, Mapping)
                    else None
                )
                next_snapshots[symbol] = None if error_message else snapshot
                next_errors[symbol] = error_message
            self._snapshots = next_snapshots
            self._symbol_errors = next_errors
            self._connected = True
            self._connection_error = None
        self._checked_at = datetime.now(timezone.utc)

    async def run(self) -> None:
        while True:
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error inesperado durante el sondeo MCP de ATAS.")
                self._snapshots = {symbol: None for symbol in ATAS_SYMBOLS}
                self._symbol_errors = {
                    symbol: "Error interno al consultar ATAS." for symbol in ATAS_SYMBOLS
                }
                self._connected = False
                self._connection_error = "Error interno al consultar ATAS."
                self._checked_at = datetime.now(timezone.utc)
            await asyncio.sleep(self.poll_interval_seconds)

    def summary(self) -> dict[str, Any]:
        symbols: dict[str, dict[str, Any]] = {}
        for symbol in ATAS_SYMBOLS:
            snapshot = self._snapshots[symbol]
            symbols[symbol] = {
                "quote": snapshot.get("quote") if snapshot else None,
                "dom": snapshot.get("dom") if snapshot else None,
                "cvd": snapshot.get("cvd") if snapshot else None,
                "bias": evaluate_order_flow_bias(snapshot),
                "error": self._symbol_errors[symbol],
            }
        return {
            "connected": self._connected,
            "checked_at": self._checked_at.isoformat() if self._checked_at else None,
            "error": self._connection_error,
            "symbols": symbols,
        }
