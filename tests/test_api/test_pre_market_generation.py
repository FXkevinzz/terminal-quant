from datetime import date, datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.ingest.free_apis.cboe_provider import (
    CboeProviderError,
    OptionsFlowSummary,
)


client = TestClient(api_main.app)


def _mock_no_live_data(monkeypatch):
    def fail_cboe(*, force_refresh=False):
        raise CboeProviderError("Cboe unavailable in test.")

    monkeypatch.setattr(api_main.cboe_options_provider, "get_summary", fail_cboe)
    monkeypatch.setattr(
        api_main,
        "_load_latest_futures_ticks",
        lambda symbols: ({}, None),
    )


def _cboe_summary(max_pain=7280.0):
    return OptionsFlowSummary(
        symbol="SPX",
        expiry=date.today(),
        max_pain=max_pain,
        call_open_interest=12345,
        put_open_interest=23456,
        strike_count=100,
        contract_count=200,
        fetched_at=datetime.now(timezone.utc),
        source_timestamp="test timestamp",
    )


def test_generate_premarket_briefing_from_text_becomes_todays_report(
    monkeypatch,
):
    """The text analysis is today's report: Home (briefings/latest) must show it."""
    _mock_no_live_data(monkeypatch)
    monkeypatch.setattr(api_main, "CURRENT_CONTEXT", api_main.CURRENT_CONTEXT)  # restored after the test
    monkeypatch.setattr(api_main, "CONTEXT_SOURCE", api_main.CONTEXT_SOURCE)
    response = client.post(
        "/api/briefing/generate",
        json={
            "text": """
            SPX ~7,161
            G-Flip ~7,250
            Call Wall 7,300
            Put Wall 7,100
            R: 7,185
            S: 7,050
            Yesterday close: 7,140
            Overnight High: 7,210
            Overnight Low: 7,130
            VIX 18.4 (+0.6)
            Expected move range: 7,100 - 7,250
            Nivel Maestro: 7,145
            NDX ~25,000
            G-Flip 25,100
            Call Wall 25,300
            Put Wall 24,800
            MNQ basis: +20.5
            """
        },
    )

    assert response.status_code == 200
    data = response.json()
    markdown = data["markdown"]
    for heading in (
        "## Qué pasó ayer / Contexto",
        "## La clave del día / Nivel Maestro",
        "## Subasta (AMT)",
        "## NIVELES (R / S) para SPX, NDX, QQQ, SPY",
        "## ESCENARIOS (A, B, C)",
        "## Para MNQ",
    ):
        assert heading in markdown
    assert "7.145" in markdown
    assert "25.020,5" in markdown
    assert "**Objetivo:** 7.050" in markdown
    assert data["master_level"] == {
        "level": "Nivel Maestro indicado en el texto",
        "price": 7145.0,
        "label": "Nivel Maestro indicado en el texto",
        "side": "support",
        "explicit": True,
    }
    assert [scenario["id"] for scenario in data["scenarios"]] == ["A", "B", "C"]
    assert {
        "id",
        "name",
        "trigger",
        "invalidation",
        "targets",
    }.issubset(data["scenarios"][0])
    assert api_main.CURRENT_CONTEXT.instruments["SPX"].spot == 7161.0
    assert api_main.CURRENT_CONTEXT.report_id == data["report_id"]
    assert client.get("/api/briefings/latest").json()["report_id"] == data["report_id"]


def test_generate_premarket_briefing_reports_missing_scenario_inputs():
    response = client.post(
        "/api/briefing/generate",
        json={"text": "SPX ~7,161\nCall Wall 7,300\nPut Wall 7,100"},
    )

    assert response.status_code == 422
    assert "G-Flip" in response.json()["detail"]


def test_generate_premarket_briefing_enriches_cboe_and_computes_both_basis_pairs(
    monkeypatch,
):
    now = datetime.now(timezone.utc)
    summary = _cboe_summary()
    monkeypatch.setattr(
        api_main.cboe_options_provider,
        "get_summary",
        lambda: summary,
    )
    monkeypatch.setattr(
        api_main,
        "_load_latest_futures_ticks",
        lambda symbols: (
            {
                "ES": (7185.0, now),
                "NQ": (25020.5, now),
            },
            None,
        ),
    )

    response = client.post(
        "/api/briefing/generate",
        json={
            "text": """
            SPX ~7,161
            G-Flip ~7,250
            Call Wall 7,300
            Put Wall 7,100
            NDX ~25,000
            G-Flip 25,100
            Call Wall 25,300
            Put Wall 24,800
            """
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "Max Pain: 7.280" in data["markdown"]
    assert "OI Call **12.345**" in data["markdown"]
    assert "OI Put **23.456**" in data["markdown"]
    assert "Confluencia (<0,3%)" in data["markdown"]
    assert "Basis ES − SPX" in data["markdown"]
    assert "Basis NQ − NDX" in data["markdown"]
    assert data["institutional"]["cboe"]["max_pain"] == 7280.0
    assert [quote["basis_value"] for quote in data["institutional"]["basis_quotes"]] == [
        24.0,
        20.5,
    ]


def test_text_max_pain_has_priority_and_api_divergence_is_reported(monkeypatch):
    _mock_no_live_data(monkeypatch)
    summary = _cboe_summary(max_pain=7280.0)
    monkeypatch.setattr(
        api_main.cboe_options_provider,
        "get_summary",
        lambda: summary,
    )

    response = client.post(
        "/api/briefing/generate",
        json={
            "text": """
            SPX ~7,161
            G-Flip ~7,250
            Call Wall 7,300
            Put Wall 7,100
            Max Pain 7,200
            """
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "Max Pain: 7.200" in data["markdown"]
    assert "Max Pain texto 7.200 vs CBOE 7.280" in data["markdown"]
    assert "Divergencia entre el Max Pain del texto y el de CBOE" in data["markdown"]
    assert any("difieren" in warning for warning in data["warnings"])


def test_generate_premarket_briefing_reports_unavailable_cboe_and_stale_ticks(
    monkeypatch,
):
    now = datetime.now(timezone.utc)

    def fail_cboe(*, force_refresh=False):
        raise CboeProviderError("Cboe unavailable in test.")

    monkeypatch.setattr(api_main.cboe_options_provider, "get_summary", fail_cboe)
    monkeypatch.setattr(
        api_main,
        "_load_latest_futures_ticks",
        lambda symbols: (
            {
                "ES": (7185.0, now - timedelta(minutes=10)),
                "NQ": (25020.5, now - timedelta(minutes=10)),
            },
            None,
        ),
    )

    response = client.post(
        "/api/briefing/generate",
        json={
            "text": """
            SPX ~7,161
            G-Flip ~7,250
            Call Wall 7,300
            Put Wall 7,100
            NDX ~25,000
            G-Flip 25,100
            Call Wall 25,300
            Put Wall 24,800
            """
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "CBOE: No disponible" in data["markdown"]
    assert not data["institutional"]["basis_quotes"]
    assert "tick tiene" in data["markdown"]
    assert any("CBOE no disponible" in warning for warning in data["warnings"])
