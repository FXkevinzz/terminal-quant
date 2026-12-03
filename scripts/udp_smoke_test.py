"""Manual smoke test: start the UDP listener, send one tick, read it back.

Run from the project root:  python -m scripts.udp_smoke_test
It writes one row into the order-flow DuckDB (ORDER_FLOW_DUCKDB_PATH).
"""

import socket, json, threading, time, duckdb
from scripts.udp_listener import run, DUCKDB_PATH, UDP_HOST, UDP_PORT

t = threading.Thread(target=run, args=(UDP_HOST, UDP_PORT, DUCKDB_PATH), daemon=True)
t.start()
time.sleep(1)

payload = {
    'type': 'tick',
    'symbol': 'NQ',
    'timestamp_utc': '2026-11-24T19:45:00.123456Z',
    'price': 21500.25,
    'volume': 5,
    'side': 'buy',
    'bid': 21500.00,
    'ask': 21500.50,
    'bid_size': 150,
    'ask_size': 200,
}
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.sendto(json.dumps(payload).encode('utf-8'), ('127.0.0.1', UDP_PORT))
sock.close()
print('Paquete UDP enviado')

time.sleep(2)

conn = duckdb.connect(str(DUCKDB_PATH), read_only=True)
rows = conn.execute("SELECT symbol, msg_type, price, volume, side, bid, ask FROM order_flow_ticks WHERE symbol = 'NQ' ORDER BY timestamp_utc DESC LIMIT 3").fetchall()
for r in rows:
    print(r)
conn.close()
print('OK: prueba completada')