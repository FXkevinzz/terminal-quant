"""Insert ten clearly marked ES mock ticks into data/historical.duckdb."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Same resolution rule as app.storage.db.ORDER_FLOW_DUCKDB_PATH (kept standalone).
DUCKDB_PATH = PROJECT_ROOT / os.getenv(
    "ORDER_FLOW_DUCKDB_PATH", "data/historical.duckdb"
).strip()
TICK_COUNT = 10
TICK_INTERVAL_SECONDS = 1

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


def main() -> None:
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(DUCKDB_PATH))
    inserted_ids: list[int] = []
    try:
        connection.execute(CREATE_SEQUENCE_SQL)
        connection.execute(CREATE_TABLE_SQL)
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_order_flow_ticks_symbol_ts
            ON order_flow_ticks (symbol, timestamp_utc)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_order_flow_ticks_received
            ON order_flow_ticks (received_at)
            """
        )

        for index in range(TICK_COUNT):
            price = 7500.0 + index * 0.25
            timestamp = datetime.now(timezone.utc).replace(tzinfo=None)
            row = connection.execute(
                """
                INSERT INTO order_flow_ticks (
                    id, source, symbol, msg_type, timestamp_utc,
                    price, volume, side, bid, ask, bid_size, ask_size
                )
                VALUES (
                    nextval('order_flow_ticks_seq'), 'mock', 'ES', 'tick',
                    ?, ?, 10, 'buy', ?, ?, 20, 10
                )
                RETURNING id
                """,
                [timestamp, price, price - 0.25, price + 0.25],
            ).fetchone()
            if row is None:
                raise RuntimeError("DuckDB did not return the inserted mock tick ID.")
            inserted_ids.append(int(row[0]))
            print(
                f"Inserted mock tick {index + 1}/{TICK_COUNT}: "
                f"ES {price:.2f}, volume=10, side=buy, ts={timestamp.isoformat()}Z"
            )
            if index < TICK_COUNT - 1:
                time.sleep(TICK_INTERVAL_SECONDS)
    finally:
        connection.close()

    placeholders = ", ".join("?" for _ in inserted_ids)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as verification:
        rows = verification.execute(
            f"""
            SELECT id, symbol, msg_type, price, volume, side, timestamp_utc
            FROM order_flow_ticks
            WHERE id IN ({placeholders})
            ORDER BY timestamp_utc
            """,
            inserted_ids,
        ).fetchall()

    if len(rows) != TICK_COUNT:
        raise RuntimeError(
            f"Expected {TICK_COUNT} persisted mock ticks, found {len(rows)}."
        )
    if any(
        symbol != "ES" or msg_type != "tick" or volume != 10 or side != "buy"
        for _, symbol, msg_type, _, volume, side, _ in rows
    ):
        raise RuntimeError("Persisted mock ticks do not match the requested ES tick data.")

    print(
        f"Verified {len(rows)} mock ticks in {DUCKDB_PATH}. "
        "Positive simulated delta is represented by side='buy' and volume=10."
    )


if __name__ == "__main__":
    main()
