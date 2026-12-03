import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.ingest.atas_mcp_provider import AtasMcpToolError
from app.ingest.atas_xray_provider import AtasXRayProvider


def _tool(name, properties=None, required=None):
    return SimpleNamespace(
        name=name,
        input_schema={
            "type": "object",
            "properties": properties or {},
            "required": required or [],
        },
    )


def _result(payload):
    return SimpleNamespace(
        structured_content=payload,
        content=[],
        is_error=False,
    )


class _FakeClient:
    def __init__(self):
        self.calls = []
        self.tools = [
            _tool("workspace_get_overview"),
            _tool(
                "module_get_details",
                {"moduleId": {"type": "string"}},
                ["moduleId"],
            ),
            _tool(
                "indicators_get_values",
                {"indicatorId": {"type": "string"}},
                ["indicatorId"],
            ),
            _tool(
                "trades_list",
                {
                    "symbol": {"type": "string"},
                    "limit": {"type": "integer"},
                    "largeOnly": {"type": "boolean"},
                },
            ),
        ]

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "workspace_get_overview":
            payload = {
                "modules": [
                    {"id": "es-chart", "symbol": "ES", "isActive": True},
                    {"id": "nq-chart", "symbol": "NQ", "isActive": False},
                ]
            }
        elif name == "module_get_details":
            payload = {
                "indicators": [
                    {
                        "indicatorId": "hedge-id",
                        "name": "Options X-Ray: Hedge Pressure",
                    },
                    {
                        "indicatorId": "move-id",
                        "name": "Options X-Ray: Expected Move",
                    },
                    {
                        "indicatorId": "profile-id",
                        "name": "Volume Profile & TPO",
                    },
                ]
            }
        elif name == "indicators_get_values":
            values = {
                "hedge-id": {"value": 125},
                "move-id": {"expectedMove": {"low": 7190, "high": 7250}},
                "profile-id": {"poc": 7215, "vah": 7225, "val": 7200},
            }[arguments["indicatorId"]]
            payload = {"indicatorId": arguments["indicatorId"], **values}
        else:
            payload = [{"side": "BUY", "size": 100, "price": 7200}]
        return _result(payload)


class _FakeXRayProvider(AtasXRayProvider):
    def __init__(self, client):
        self.fake_client = client

    @asynccontextmanager
    async def _connected_client(self):
        yield self.fake_client


def test_xray_snapshot_resolves_active_chart_indicators_and_large_trades():
    client = _FakeClient()
    provider = _FakeXRayProvider(client)

    snapshot = asyncio.run(provider.get_xray_snapshot(symbol="ES"))

    assert snapshot["symbol"] == "ES"
    assert snapshot["indicators"]["hedge_pressure"] == {
        "indicator_id": "hedge-id",
        "values": {
            "value": 125,
            "raw": {"indicatorId": "hedge-id", "value": 125},
        },
    }
    assert snapshot["indicators"]["expected_move"] == {
        "indicator_id": "move-id",
        "values": {
            "value": {"low": 7190, "high": 7250},
            "raw": {
                "indicatorId": "move-id",
                "expectedMove": {"low": 7190, "high": 7250},
            },
        },
    }
    assert snapshot["indicators"]["volume_profile"]["values"] == {
        "poc": 7215,
        "vah": 7225,
        "val": 7200,
        "raw": {
            "indicatorId": "profile-id",
            "poc": 7215,
            "vah": 7225,
            "val": 7200,
        },
    }
    assert snapshot["trades"] == [{"side": "BUY", "size": 100, "price": 7200}]
    assert snapshot["large_trades_filter_applied"] is True
    assert client.calls == [
        ("workspace_get_overview", {}),
        ("module_get_details", {"moduleId": "es-chart"}),
        ("indicators_get_values", {"indicatorId": "hedge-id"}),
        ("indicators_get_values", {"indicatorId": "move-id"}),
        ("indicators_get_values", {"indicatorId": "profile-id"}),
        (
            "trades_list",
            {"symbol": "ES", "limit": 10, "largeOnly": True},
        ),
    ]


def test_indicator_lookup_rejects_non_es_nq_symbol():
    provider = _FakeXRayProvider(_FakeClient())

    with pytest.raises(ValueError, match="ES o NQ"):
        asyncio.run(provider.get_indicator_values("Indicator", symbol="SPX"))


def test_provider_does_not_guess_when_active_chart_is_missing():
    with pytest.raises(AtasMcpToolError, match="gráfico activo"):
        AtasXRayProvider._select_active_chart(
            {"modules": [{"id": "es-chart", "symbol": "ES"}]},
            "ES",
        )
