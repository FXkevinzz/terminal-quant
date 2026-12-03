import asyncio
import logging
import os
from types import SimpleNamespace

import httpx2
import pytest

from app.ingest import atas_mcp_provider
from app.ingest.atas_mcp_provider import (
    AtasMcpAuthenticationError,
    AtasMcpConfigurationError,
    AtasMcpProvider,
    AtasMcpToolError,
    AtasMcpToolUnavailableError,
)


class _FakeClient:
    def __init__(self, tool_result=None):
        self.tool_result = tool_result or SimpleNamespace(
            structured_content={"symbol": "ES", "last": 100.0},
            content=[],
            is_error=False,
        )
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return self.tool_result


def _tool(name, properties):
    return SimpleNamespace(
        name=name,
        input_schema={"type": "object", "properties": properties, "required": []},
    )


def test_provider_uses_official_tool_alias_and_builds_supported_arguments():
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()
    tools = [_tool("atas_quote", {"symbol": {"type": "string"}})]

    payload, symbol_scoped = asyncio.run(
        provider._call_tool(
            client,
            tools,
            "quote",
            symbol="ES",
        )
    )

    assert payload == {"symbol": "ES", "last": 100.0}
    assert symbol_scoped is True
    assert client.calls == [("atas_quote", {"symbol": "ES"})]
    assert provider._headers == {"Authorization": "Bearer test-token"}


def test_provider_selects_live_market_quote_and_dom_tools():
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()

    quote, quote_scoped = asyncio.run(
        provider._call_tool(
            client,
            [_tool("market_get_quote", {"instrument": {"type": "string"}})],
            "quote",
            symbol="ES",
        )
    )
    dom, dom_scoped = asyncio.run(
        provider._call_tool(
            client,
            [
                _tool(
                    "market_get_dom",
                    {
                        "instrument": {"type": "string"},
                        "levels": {"type": "integer"},
                    },
                )
            ],
            "dom",
            symbol="ES",
            levels=5,
        )
    )

    assert quote_scoped is True
    assert dom_scoped is True
    assert quote == dom == {"symbol": "ES", "last": 100.0}
    assert client.calls == [
        ("market_get_quote", {"instrument": "ES"}),
        ("market_get_dom", {"instrument": "ES", "levels": 5}),
    ]


def test_provider_normalizes_rithmic_quote_and_dom_fields():
    quote = AtasMcpProvider._normalize_quote(
        {
            "instrument": {"code": "ES"},
            "bestBid": {"price": 5999.75, "volume": 8},
            "bestAsk": {"price": 6000.0, "volume": 5},
            "lastTrade": {"price": 5999.75, "volume": 2},
            "cumulativeBidsVolume": 120,
            "cumulativeAsksVolume": 145,
        }
    )
    dom = AtasMcpProvider._normalize_dom(
        {
            "instrument": {"code": "ES"},
            "bids": [{"price": 5999.75, "volume": 8}],
            "asks": [{"price": 6000.0, "volume": 5}],
        }
    )

    assert quote["symbol"] == "ES"
    assert quote["last"] == 5999.75
    assert quote["best_bid"] == 5999.75
    assert quote["best_ask"] == 6000.0
    assert quote["cumulative_bids_volume"] == 120
    assert quote["cumulative_asks_volume"] == 145
    assert quote["cvd"] == 25
    assert dom["symbol"] == "ES"
    assert dom["bid_size"] == 8
    assert dom["ask_size"] == 5


def test_provider_uses_verified_endpoint_and_normalizes_bearer_header():
    provider = AtasMcpProvider(token="bearer test-token")

    assert provider.url == "http://127.0.0.1:4823/mcp"
    assert provider._headers == {"Authorization": "Bearer test-token"}


def test_provider_reports_unavailable_cvd_tool():
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()

    with pytest.raises(AtasMcpToolUnavailableError, match="cvd"):
        asyncio.run(provider._call_tool(client, [], "cvd", symbol="ES"))


def test_provider_reports_tool_level_errors():
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient(
        SimpleNamespace(
            structured_content=None,
            content=[],
            is_error=True,
        )
    )
    tools = [_tool("get_quote", {})]

    with pytest.raises(AtasMcpToolError, match="get_quote"):
        asyncio.run(provider._call_tool(client, tools, "quote"))


def test_provider_requires_token_without_disclosing_it(monkeypatch):
    monkeypatch.delenv("ATAS_MCP_TOKEN", raising=False)
    monkeypatch.setattr(
        atas_mcp_provider,
        "load_atas_mcp_environment",
        lambda: False,
    )

    with pytest.raises(AtasMcpConfigurationError, match="ATAS_MCP_TOKEN"):
        AtasMcpProvider()


def test_environment_loader_uses_root_env_and_fills_empty_process_value(
    monkeypatch,
    tmp_path,
):
    env_path = tmp_path / ".env"
    env_path.write_text("ATAS_MCP_TOKEN=unit-test-token\n", encoding="utf-8")
    monkeypatch.setattr(atas_mcp_provider, "ATAS_MCP_ENV_PATH", env_path)
    monkeypatch.setenv("ATAS_MCP_TOKEN", "")

    assert atas_mcp_provider.load_atas_mcp_environment() is True
    assert os.environ["ATAS_MCP_TOKEN"] == "unit-test-token"


def test_environment_loader_preserves_nonempty_process_value(monkeypatch, tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("ATAS_MCP_TOKEN=file-token\n", encoding="utf-8")
    monkeypatch.setattr(atas_mcp_provider, "ATAS_MCP_ENV_PATH", env_path)
    monkeypatch.setenv("ATAS_MCP_TOKEN", "process-token")

    assert atas_mcp_provider.load_atas_mcp_environment() is True
    assert os.environ["ATAS_MCP_TOKEN"] == "process-token"


def test_provider_maps_unauthorized_mcp_response_to_auth_error(monkeypatch):
    provider = AtasMcpProvider(token="test-token")
    request = httpx2.Request("POST", provider.url)
    response = httpx2.Response(401, request=request)
    http_error = httpx2.HTTPStatusError(
        "Unauthorized",
        request=request,
        response=response,
    )

    class FakeHttpClientContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class FakeMcpClientContext:
        async def __aenter__(self):
            raise http_error

        async def __aexit__(self, *_args):
            return False

    client_options = {}
    transport_options = {}

    def fake_http_client(**kwargs):
        client_options.update(kwargs)
        return FakeHttpClientContext()

    def fake_streamable_http_client(url, *, http_client):
        transport_options.update(url=url, http_client=http_client)
        return object()

    monkeypatch.setattr(
        atas_mcp_provider.httpx2,
        "AsyncClient",
        fake_http_client,
    )
    monkeypatch.setattr(
        atas_mcp_provider,
        "streamable_http_client",
        fake_streamable_http_client,
    )
    monkeypatch.setattr(
        atas_mcp_provider,
        "Client",
        lambda _transport: FakeMcpClientContext(),
    )

    async def connect():
        async with provider._connected_client():
            pass

    with pytest.raises(AtasMcpAuthenticationError, match="rechazó"):
        asyncio.run(connect())

    assert client_options["headers"] == {"Authorization": "Bearer test-token"}
    assert client_options["timeout"].connect == 30.0
    assert client_options["timeout"].read == 300.0
    assert transport_options["url"] == provider.url
    assert transport_options["http_client"] is not None


def test_provider_maps_closed_server_to_unavailable_error(monkeypatch, caplog):
    provider = AtasMcpProvider(token="test-token")
    request = httpx2.Request("POST", provider.url)
    connect_error = httpx2.ConnectError("connection refused", request=request)

    class FakeHttpClientContext:
        async def __aenter__(self):
            raise connect_error

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(
        atas_mcp_provider.httpx2,
        "AsyncClient",
        lambda **_kwargs: FakeHttpClientContext(),
    )

    async def connect():
        async with provider._connected_client():
            pass

    with caplog.at_level(logging.ERROR), pytest.raises(
        atas_mcp_provider.AtasMcpUnavailableError,
        match="ConnectError",
    ):
        asyncio.run(connect())
    assert "ConnectError" in caplog.text
    assert "connection refused" in caplog.text


def test_provider_logs_runtime_handshake_error_without_exposing_token(
    monkeypatch,
    caplog,
):
    provider = AtasMcpProvider(token="secret-token")

    class FakeHttpClientContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class FakeMcpClientContext:
        async def __aenter__(self):
            raise RuntimeError("handshake rejected Bearer secret-token")

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(
        atas_mcp_provider.httpx2,
        "AsyncClient",
        lambda **_kwargs: FakeHttpClientContext(),
    )
    monkeypatch.setattr(
        atas_mcp_provider,
        "streamable_http_client",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        atas_mcp_provider,
        "Client",
        lambda _transport: FakeMcpClientContext(),
    )

    async def connect():
        async with provider._connected_client():
            pass

    with caplog.at_level(logging.ERROR), pytest.raises(
        atas_mcp_provider.AtasMcpUnavailableError,
        match="RuntimeError",
    ):
        asyncio.run(connect())

    assert "RuntimeError" in caplog.text
    assert "handshake rejected" in caplog.text
    assert "[REDACTED]" in caplog.text
    assert "secret-token" not in caplog.text


def test_provider_get_market_snapshots_uses_one_client_and_records_symbol_scope(monkeypatch):
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()
    client.call_tool = _snapshot_call_tool(client)

    async def fake_list_tools():
        return SimpleNamespace(
            tools=[
                _tool("atas_quote", {"symbol": {"type": "string"}}),
                _tool("atas_dom", {
                    "symbol": {"type": "string"},
                    "levels": {"type": "integer"},
                }),
                _tool("get_cvd", {"instrument": {"type": "string"}}),
            ]
        )

    client.list_tools = fake_list_tools

    class FakeContext:
        async def __aenter__(self):
            return client

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(provider, "_connected_client", lambda: FakeContext())

    snapshots = asyncio.run(provider.get_market_snapshots(["ES"]))

    assert snapshots["ES"]["quote"]["last"] == 100.0
    assert snapshots["ES"]["dom"]["bids"][0]["size"] == 8
    assert snapshots["ES"]["cvd"]["cvd"] == 12
    assert snapshots["ES"]["symbol_scoped"] == {
        "quote": True,
        "dom": True,
        "cvd": True,
    }


def test_provider_derives_cvd_from_quote_when_server_has_no_cvd_tool(monkeypatch):
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()
    quote = {
        "instrument": {"code": "ES"},
        "bestBid": {"price": 5999.75, "volume": 8},
        "bestAsk": {"price": 6000.0, "volume": 5},
        "lastTrade": {"price": 5999.75, "volume": 2},
        "cumulativeBidsVolume": 120,
        "cumulativeAsksVolume": 145,
    }
    dom = {
        "instrument": {"code": "ES"},
        "bids": [{"price": 5999.75, "volume": 8}],
        "asks": [{"price": 6000.0, "volume": 5}],
    }

    async def call_tool(name, arguments):
        client.calls.append((name, arguments))
        payload = quote if name == "market_get_quote" else dom
        return SimpleNamespace(
            structured_content=payload,
            content=[],
            is_error=False,
        )

    client.call_tool = call_tool

    async def fake_list_tools():
        return SimpleNamespace(
            tools=[
                _tool("market_get_quote", {"instrument": {"type": "string"}}),
                _tool(
                    "market_get_dom",
                    {
                        "instrument": {"type": "string"},
                        "levels": {"type": "integer"},
                    },
                ),
            ]
        )

    client.list_tools = fake_list_tools

    class FakeContext:
        async def __aenter__(self):
            return client

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(provider, "_connected_client", lambda: FakeContext())

    snapshot = asyncio.run(provider.get_market_snapshots(["ES"]))["ES"]

    assert snapshot["quote"]["last"] == 5999.75
    assert snapshot["dom"]["bid_size"] == 8
    assert snapshot["cvd"]["cvd"] == 25
    assert snapshot["cvd"]["source"] == "cumulative_volume_difference"
    assert snapshot["symbol_scoped"]["cvd"] is True
    assert "cvd" not in snapshot["errors"]


def test_provider_keeps_other_symbols_when_one_market_read_fails(monkeypatch):
    provider = AtasMcpProvider(token="test-token")
    client = _FakeClient()

    async def fake_list_tools():
        return SimpleNamespace(
            tools=[
                _tool("atas_quote", {"symbol": {"type": "string"}}),
                _tool(
                    "atas_dom",
                    {"symbol": {"type": "string"}, "levels": {"type": "integer"}},
                ),
                _tool("get_cvd", {"symbol": {"type": "string"}}),
            ]
        )

    async def fake_call_tool(name, arguments):
        symbol = arguments["symbol"]
        client.calls.append((name, arguments))
        if symbol == "NQ" and name == "atas_quote":
            raise AtasMcpToolError("quote no disponible para NQ")
        payloads = {
            "atas_quote": {"symbol": symbol, "last": 100.0},
            "atas_dom": {
                "symbol": symbol,
                "bids": [{"price": 99.75, "size": 8}],
                "asks": [{"price": 100.0, "size": 4}],
            },
            "get_cvd": {"symbol": symbol, "cvd": 12},
        }
        return SimpleNamespace(
            structured_content=payloads[name],
            content=[],
            is_error=False,
        )

    client.list_tools = fake_list_tools
    client.call_tool = fake_call_tool

    class FakeContext:
        async def __aenter__(self):
            return client

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(provider, "_connected_client", lambda: FakeContext())

    snapshots = asyncio.run(provider.get_market_snapshots(["NQ", "ES"]))

    assert snapshots["NQ"]["quote"] is None
    assert "quote" in snapshots["NQ"]["errors"]
    assert snapshots["NQ"]["dom"] is not None
    assert snapshots["ES"]["quote"]["last"] == 100.0
    assert snapshots["ES"]["cvd"]["cvd"] == 12


def test_get_cvd_uses_cumulative_quote_fields_when_no_cvd_tool_exists(monkeypatch):
    provider = AtasMcpProvider(token="test-token")
    quote = {
        "instrument": {"code": "ES"},
        "lastTrade": {"price": 6000.0},
        "cumulativeBidsVolume": 120,
        "cumulativeAsksVolume": 145,
    }
    client = _FakeClient(
        SimpleNamespace(
            structured_content=quote,
            content=[],
            is_error=False,
        )
    )

    async def fake_list_tools():
        return SimpleNamespace(
            tools=[_tool("market_get_quote", {"instrument": {"type": "string"}})]
        )

    client.list_tools = fake_list_tools

    class FakeContext:
        async def __aenter__(self):
            return client

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(provider, "_connected_client", lambda: FakeContext())

    cvd = asyncio.run(provider.get_cvd("ES"))

    assert cvd["symbol"] == "ES"
    assert cvd["cvd"] == 25
    assert cvd["source"] == "cumulative_volume_difference"


def _snapshot_call_tool(client):
    async def call_tool(name, arguments):
        client.calls.append((name, arguments))
        results = {
            "atas_quote": {"symbol": "ES", "last": 100.0},
            "atas_dom": {
                "symbol": "ES",
                "bids": [{"price": 99.75, "size": 8}],
                "asks": [{"price": 100.0, "size": 4}],
            },
            "get_cvd": {"symbol": "ES", "cvd": 12},
        }
        return SimpleNamespace(
            structured_content=results[name],
            content=[],
            is_error=False,
        )

    return call_tool
