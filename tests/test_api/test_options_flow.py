from datetime import date, datetime, timezone

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ingest.free_apis.cboe_provider import (
    CboeProviderError,
    OptionsFlowSummary,
)


client = TestClient(api_main.app)


def test_options_flow_endpoint_updates_spx_briefing_context(monkeypatch):
    context = api_main.get_golden_briefing_context_20261106()
    monkeypatch.setattr(api_main, "CURRENT_CONTEXT", context)
    summary = OptionsFlowSummary(
        symbol="SPX",
        expiry=date(2026, 11, 20),
        max_pain=7500.0,
        call_open_interest=12345,
        put_open_interest=23456,
        strike_count=100,
        contract_count=200,
        fetched_at=datetime(2026, 11, 14, tzinfo=timezone.utc),
        source_timestamp="2026-11-14 01:04:50",
    )
    monkeypatch.setattr(
        api_main.cboe_options_provider,
        "get_summary",
        lambda *, force_refresh=False: summary,
    )

    response = client.get("/api/options-flow")

    assert response.status_code == 200
    payload = response.json()
    assert payload["max_pain"] == 7500.0
    assert payload["expiry"] == "2026-11-20"
    assert context.instruments["SPX"].max_pain == 7500.0
    assert context.instruments["SPX"].call_open_interest == 12345
    assert context.instruments["SPX"].put_open_interest == 23456
    assert context.instruments["SPX"].max_pain_expiry == date(2026, 11, 20)
    assert (
        context.instruments["SPX"].options_source_timestamp
        == "2026-11-14 01:04:50"
    )
    assert context.instruments["SPX"].options_fetched_at == summary.fetched_at


def test_options_flow_endpoint_surfaces_provider_errors(monkeypatch):
    def fail(*, force_refresh=False):
        raise CboeProviderError("Cboe unavailable.")

    monkeypatch.setattr(api_main.cboe_options_provider, "get_summary", fail)

    response = client.get("/api/options-flow")

    assert response.status_code == 502
    assert response.json()["detail"] == "Cboe unavailable."
