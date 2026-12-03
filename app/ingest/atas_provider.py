"""Read ATAS tick and depth-of-market data from the local DuckDB database."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import duckdb

from app.storage.db import ORDER_FLOW_DUCKDB_PATH


logger = logging.getLogger(__name__)
ATAS_DUCKDB_PATH = ORDER_FLOW_DUCKDB_PATH
DEFAULT_TICK_LIMIT = 100

_TICK_COLUMNS = (
    "id",
    "source",
    "symbol",
    "msg_type",
    "timestamp_utc",
    "price",
    "volume",
    "side",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "received_at",
)


def _validate_symbol(symbol: str) -> str:
    normalized = symbol.strip().upper()
    if not normalized:
        raise ValueError("El símbolo no puede estar vacío.")
    return normalized


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("El límite debe ser un entero positivo.")


def _read_rows(
    query: str,
    parameters: list[Any],
    db_path: str | Path,
) -> list[tuple[Any, ...]]:
    path = Path(db_path)
    if not path.is_file():
        logger.warning("ATAS DuckDB database not found: %s", path)
        return []

    try:
        with duckdb.connect(str(path), read_only=True) as connection:
            return connection.execute(query, parameters).fetchall()
    except duckdb.CatalogException as exc:
        logger.warning("ATAS order_flow_ticks table is not ready: %s", exc)
        return []


def get_latest_ticks(
    symbol: Optional[str] = None,
    limit: int = DEFAULT_TICK_LIMIT,
    *,
    db_path: str | Path = ATAS_DUCKDB_PATH,
) -> list[dict[str, Any]]:
    """Return recent tick rows, newest first, optionally filtered by symbol."""
    _validate_limit(limit)
    if symbol is None:
        query = f"""
            SELECT {", ".join(_TICK_COLUMNS)}
            FROM order_flow_ticks
            WHERE msg_type = 'tick'
            ORDER BY timestamp_utc DESC, id DESC
            LIMIT ?
        """
        parameters: list[Any] = [limit]
    else:
        normalized_symbol = _validate_symbol(symbol)
        query = f"""
            SELECT {", ".join(_TICK_COLUMNS)}
            FROM order_flow_ticks
            WHERE msg_type = 'tick' AND UPPER(symbol) = ?
            ORDER BY timestamp_utc DESC, id DESC
            LIMIT ?
        """
        parameters = [normalized_symbol, limit]

    rows = _read_rows(query, parameters, db_path)
    return [dict(zip(_TICK_COLUMNS, row)) for row in rows]


def get_cumulative_delta(
    symbol: str,
    limit: int = DEFAULT_TICK_LIMIT,
    *,
    db_path: str | Path = ATAS_DUCKDB_PATH,
) -> int:
    """Return signed volume delta for the most recent tick rows of a symbol."""
    _validate_limit(limit)
    normalized_symbol = _validate_symbol(symbol)
    query = """
        SELECT CAST(
            COALESCE(
                SUM(
                    CASE UPPER(COALESCE(side, ''))
                        WHEN 'BUY' THEN COALESCE(volume, 0)
                        WHEN 'SELL' THEN -COALESCE(volume, 0)
                        ELSE 0
                    END
                ),
                0
            ) AS BIGINT
        )
        FROM (
            SELECT side, volume
            FROM order_flow_ticks
            WHERE msg_type = 'tick' AND UPPER(symbol) = ?
            ORDER BY timestamp_utc DESC, id DESC
            LIMIT ?
        )
    """
    rows = _read_rows(query, [normalized_symbol, limit], db_path)
    return int(rows[0][0]) if rows else 0


def get_order_book_snapshot(
    symbol: str,
    *,
    db_path: str | Path = ATAS_DUCKDB_PATH,
) -> Optional[dict[str, Any]]:
    """Return the latest DOM row for a symbol, or None when no snapshot exists."""
    normalized_symbol = _validate_symbol(symbol)
    columns = (
        "id",
        "source",
        "symbol",
        "timestamp_utc",
        "bid",
        "ask",
        "bid_size",
        "ask_size",
        "received_at",
    )
    query = f"""
        SELECT {", ".join(columns)}
        FROM order_flow_ticks
        WHERE msg_type = 'dom' AND UPPER(symbol) = ?
        ORDER BY timestamp_utc DESC, id DESC
        LIMIT 1
    """
    rows = _read_rows(query, [normalized_symbol], db_path)
    return dict(zip(columns, rows[0])) if rows else None
