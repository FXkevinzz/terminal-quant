from datetime import date
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import main as api_main


client = TestClient(api_main.app)


def _install_summary_sources(monkeypatch, *, spot, put_wall, max_pain, bias):
    monkeypatch.setattr(
        api_main,
        "_latest_historical_gex_levels",
        lambda: (
            {
                "spot": spot,
                "put_wall": put_wall,
                "call_wall": 6100.0,
                "gamma_flip": 6000.0,
                "as_of": "2026-11-24T15:00:00+00:00",
            }
            if spot is not None
            else None,
            None,
        ),
    )
    monkeypatch.setattr(
        api_main,
        "cboe_options_provider",
        SimpleNamespace(
            get_summary=lambda: SimpleNamespace(
                max_pain=max_pain,
                expiry=date(2026, 11, 27),
            )
        ),
    )
    monkeypatch.setattr(
        api_main,
        "atas_analyzer",
        SimpleNamespace(
            summary=lambda: {
                "connected": True,
                "checked_at": "2026-11-24T15:01:00+00:00",
                "symbols": {
                    "ES": {
                        "error": None,
                        "bias": {
                            "status": "aligned" if bias else "divergent",
                            "label": "Sesgo Comprador Fuerte" if bias else "Indecisión",
                            "direction": "bullish" if bias else None,
                            "cvd": 25.0,
                            "bid_size": 10.0,
                            "ask_size": 4.0,
                        },
                    }
                },
            }
        ),
    )


def test_global_summary_reports_bullish_confluence(monkeypatch):
    _install_summary_sources(
        monkeypatch,
        spot=6000.0,
        put_wall=5950.0,
        max_pain=6050.0,
        bias=True,
    )

    response = client.get("/api/summary/global")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "green"
    assert result["label"] == "CONFLUENCIA ALCISTA"
    assert "Precio histórico sobre Put Wall" in result["summary"]
    assert "Max Pain arriba" in result["summary"]
    assert "CVD positivo y DOM comprador" in result["summary"]


def test_global_summary_stays_yellow_when_sources_do_not_converge(monkeypatch):
    _install_summary_sources(
        monkeypatch,
        spot=None,
        put_wall=None,
        max_pain=None,
        bias=False,
    )

    response = client.get("/api/summary/global")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "yellow"
    assert result["label"] == "CONFLUENCIA MIXTA / INCOMPLETA"
    assert result["sources"]["duckdb"]["levels"] is None
    assert result["sources"]["cboe"]["available"] is False


def test_global_summary_does_not_call_equal_levels_directional(monkeypatch):
    _install_summary_sources(
        monkeypatch,
        spot=5950.0,
        put_wall=5950.0,
        max_pain=5950.0,
        bias=False,
    )

    response = client.get("/api/summary/global")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "yellow"
    assert result["summary"] == "CVD y DOM divergen"
