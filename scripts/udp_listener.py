"""
UDP listener for ATAS X Ultra tick and DOM data.

Listens on UDP port 9999, parses JSON payloads sent by the ATAS DataBridge
indicator, and persists them into the DuckDB table order_flow_ticks.

Synchronous and simple: one socket recv loop, one DuckDB insert per packet.
"""

from __future__ import annotations

import json
import logging
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Same resolution rule as app.storage.db.ORDER_FLOW_DUCKDB_PATH (kept standalone).
DUCKDB_PATH = PROJECT_ROOT / os.getenv(
    "ORDER_FLOW_DUCKDB_PATH", "data/historical.duckdb"
).strip()

UDP_HOST = "0.0.0.0"
UDP_PORT = 9999
BUFFER_SIZE = 65535

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("atas.udp_listener")

CREATE_SEQUENCE_SQL = """
CREATE SEQUENCE IF NOT EXISTS order_flow_ticks_seq START 1
"""

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS order_flow_ticks (
    id              UBIGINT PRIMARY KEY,
    source          VARCHAR NOT NULL DEFAULT 'atas',
    symbol          VARCHAR NOT NULL,
    msg_type        VARCHAR NOT NULL CHECK (msg_type IN ('tick', 'dom')),
    timestamp_utc   TIMESTAMP NOT NULL,
    price           DOUBLE,
    volume          BIGINT,
    side            VARCHAR CHECK (side IN ('buy', 'sell', 'neutral')),
    bid             DOUBLE,
    ask             DOUBLE,
    bid_size        BIGINT,
    ask_size        BIGINT,
    received_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""

INSERT_SQL = """
INSERT INTO order_flow_ticks (
    id, source, symbol, msg_type, timestamp_utc,
    price, volume, side, bid, ask, bid_size, ask_size
)
VALUES (
    nextval('order_flow_ticks_seq'), 'atas', ?, ?, ?,
    ?, ?, ?, ?, ?, ?, ?
)
"""


def init_duckdb(db_path: Path = DUCKDB_PATH) -> None:
    """Create the order_flow_ticks table and sequence if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(CREATE_SEQUENCE_SQL)
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_order_flow_ticks_symbol_ts
            ON order_flow_ticks (symbol, timestamp_utc)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_order_flow_ticks_received
            ON order_flow_ticks (received_at)
            """
        )
    logger.info("DuckDB initialized at %s (table: order_flow_ticks)", db_path)


def parse_payload(raw: bytes) -> Optional[Dict[str, Any]]:
    """Parse a UDP payload into a normalized dict. Returns None on bad data."""
    try:
        text = raw.decode("utf-8").strip()
        if not text:
            return None
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Invalid UDP payload (%s): %r", exc, raw[:80])
        return None

    if not isinstance(data, dict):
        logger.warning("UDP payload must be a JSON object, dropping: %r", raw[:80])
        return None

    msg_type = data.get("type", "tick")
    if msg_type not in ("tick", "dom"):
        msg_type = "tick"

    symbol = str(data.get("symbol", "")).upper()
    if not symbol:
        logger.warning("Payload missing symbol, dropping: %r", data)
        return None

    ts_raw = data.get("timestamp_utc")
    if ts_raw is None:
        ts = datetime.now(timezone.utc).replace(tzinfo=None)
    else:
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(timezone.utc).replace(tzinfo=None)
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)

    return {
        "symbol": symbol,
        "msg_type": msg_type,
        "timestamp_utc": ts,
        "price": data.get("price"),
        "volume": data.get("volume"),
        "side": data.get("side"),
        "bid": data.get("bid"),
        "ask": data.get("ask"),
        "bid_size": data.get("bid_size"),
        "ask_size": data.get("ask_size"),
    }


def insert_tick(conn: duckdb.DuckDBPyConnection, row: Dict[str, Any]) -> None:
    """Insert a single parsed tick row into DuckDB."""
    conn.execute(
        INSERT_SQL,
        [
            row["symbol"],
            row["msg_type"],
            row["timestamp_utc"],
            row["price"],
            row["volume"],
            row["side"],
            row["bid"],
            row["ask"],
            row["bid_size"],
            row["ask_size"],
        ],
    )


def run(host: str = UDP_HOST, port: int = UDP_PORT, db_path: Path = DUCKDB_PATH) -> None:
    """Bind the UDP socket and insert every received packet into DuckDB.

    Opens and closes a short-lived DuckDB connection per insert so that other
    processes (e.g. atas_provider.py) can read from the database at any time.
    """
    init_duckdb(db_path)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    logger.info("Listening for ATAS ticks/DOM on UDP %s:%d", host, port)

    count = 0
    while True:
        data, _addr = sock.recvfrom(BUFFER_SIZE)
        row = parse_payload(data)
        if row is None:
            continue
        with duckdb.connect(str(db_path)) as conn:
            insert_tick(conn, row)
        count += 1
        if count % 100 == 0:
            logger.info("Inserted %d ticks into order_flow_ticks", count)


def main() -> None:
    """CLI entry point: run the listener until interrupted."""
    try:
        run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")


if __name__ == "__main__":
    main()