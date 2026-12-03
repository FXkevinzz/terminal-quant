"""Session-wide test isolation.

Storage paths in ``app.storage.db`` are resolved from environment variables at
import time, and several modules bind them as default arguments. Setting the
variables here, before any ``app`` module is imported, guarantees that no test
can write to the real ``data/`` directory (raw snapshots, SQLite, DuckDB or
JSON caches), whatever the test itself forgets to monkeypatch.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import pytest

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="trading-quant-tests-"))

# Assign unconditionally: a developer shell pointing at real data must not leak in.
os.environ["DATA_RAW_DIR"] = str(_TEST_DATA_DIR / "raw")
os.environ["DATA_CLEAN_DIR"] = str(_TEST_DATA_DIR / "clean")
os.environ["SQLITE_DB_PATH"] = str(_TEST_DATA_DIR / "app.db")
os.environ["DUCKDB_PATH"] = str(_TEST_DATA_DIR / "clean" / "historical.duckdb")
os.environ["ORDER_FLOW_DUCKDB_PATH"] = str(_TEST_DATA_DIR / "order_flow.duckdb")
os.environ["ATAS_LIVE_DUCKDB_PATH"] = str(_TEST_DATA_DIR / "atas_live.duckdb")
os.environ["BACKUP_DIR"] = str(_TEST_DATA_DIR / "backups")
os.environ["QUALITY_REPORT_DIR"] = str(_TEST_DATA_DIR / "quality")
os.environ["GUARD_RULES_PATH"] = str(_TEST_DATA_DIR / "guard_rules.json")
os.environ["GUARD_TELEGRAM"] = "0"
os.environ["SIGNAL_LEDGER"] = "0"
os.environ["SIGNAL_LEDGER_PATH"] = str(_TEST_DATA_DIR / "signal_ledger.duckdb")
# Never record from (or talk to) the trader's real ATAS during tests.
os.environ["ATAS_LIVE_RECORDER"] = "0"
# Never read the trader's GEX Levels desktop app cache.
os.environ["GEXLEVELS_APP_STATE"] = str(_TEST_DATA_DIR / "gexlevels_state.json")
# FastAPI's TestClient sends ``Host: testserver``.
os.environ["ALLOWED_HOSTS"] = "127.0.0.1,localhost,testserver"


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}
_ATAS_MCP_PORT = 4823


@pytest.fixture(autouse=True)
def _no_external_network(monkeypatch, request):
    """Tests must not depend on (or wait for) the internet.

    Live feeds (ForexFactory, Yahoo, Cboe, CME...) fail fast here and the code
    under test takes its documented fallback path. Tests that exercise a client
    mock its transport explicitly.
    """
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host is not None and str(host) not in _LOCAL_HOSTS:
            raise OSError(f"External network disabled in tests: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if str(host) not in _LOCAL_HOSTS:
            raise OSError(f"External network disabled in tests: {host}")
        if isinstance(address, tuple) and len(address) > 1 and address[1] == _ATAS_MCP_PORT:
            raise OSError("The real ATAS MCP server is off-limits in tests.")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)

    # On Windows asyncio (Proactor) connects with ConnectEx and never calls
    # socket.connect, so the guard above does not stop async HTTP to ATAS.
    # Close the real MCP client itself: tests that need ATAS pass fakes.
    from contextlib import asynccontextmanager

    from app.ingest import atas_mcp_provider

    @asynccontextmanager
    async def no_real_atas(self):
        raise atas_mcp_provider.AtasMcpUnavailableError("El ATAS real está vetado en los tests.")
        yield  # pragma: no cover - makes this an async generator

    if "test_atas_mcp_provider" not in request.node.nodeid:  # those tests mock the transport itself
        monkeypatch.setattr(atas_mcp_provider.AtasMcpProvider, "_connected_client", no_real_atas)
    # yfinance may use a native HTTP stack that bypasses the socket module.
    monkeypatch.setitem(sys.modules, "yfinance", None)


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001 - pytest hook signature
    # DuckDB/SQLite handles can outlive the session on Windows; never fail on cleanup.
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)
