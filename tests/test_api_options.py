"""Options-chain tab: computed from the (here fake) ATAS chain, never from fixed numbers."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.api.main import app
from app.quant.chain_summary import ChainSnapshot, build_chain_summary, build_oi_report, contract_month
from app.quant.options_exposure import OptionQuote, black76_price

client = TestClient(app)
NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


def _quotes(forward=7400.0, now=NOW):
    quotes = []
    for days, sigma in ((0.2, 0.13), (1.2, 0.145), (17.2, 0.156), (45.0, 0.17)):
        expiry = now + timedelta(days=days)
        t = days / 365
        for strike in range(7200, 7605, 25):
            for is_call in (True, False):
                heavy = (is_call and strike == 7500) or (not is_call and strike == 7300)
                price = black76_price(forward, strike, t, sigma, is_call)
                quotes.append(OptionQuote(
                    expiration=expiry, strike=float(strike), is_call=is_call,
                    open_interest=5000 if heavy else 200, bid=price * 0.99, ask=price * 1.01,
                    volume=50, series="ESZ6 20261201 Weekly",
                ))
    return quotes


def _snap(now=NOW):
    return ChainSnapshot("ES", 7400.0, now, _quotes(now=now), "ESZ6", previous_close=7350.0)


def test_summary_is_computed_from_the_chain():
    summary = build_chain_summary(_snap())
    assert summary.spot == 7400.0
    assert summary.wall_oi_total == {"call_wall": 7500.0, "put_wall": 7300.0}
    assert summary.iv_atm_dia_pct == pytest.approx(13.0, abs=0.3)
    assert summary.iv_expirations[0] == "12-01" and len(summary.iv_expirations) == 4
    # 30-day ATM IV interpolated between the 17-day and 45-day expiries.
    assert 15.6 < summary.iv_30d_pct < 17.0
    assert summary.pc_ratio_oi_dia == pytest.approx(1.0)
    assert summary.straddle_atm_pts > 0 and summary.expected_move_1s_pts > 0
    assert len(summary.gamma_curve_prices) == len(summary.gamma_curve_total_m) == 41
    # Nothing from the old screenshots.
    assert summary.spot != 7592.40 and summary.gex_neto_dia_m != 3002.4


def test_oi_report_and_contract_month():
    report = build_oi_report(_snap())
    assert report.contract_month == "DEC 26" == contract_month("ESZ6")
    assert report.front_day_summary.call_wall_es == 7500.0 and report.front_day_summary.put_wall_es == 7300.0
    assert report.settle_price == 7350.0 and report.change_pct == pytest.approx(0.68, abs=0.01)
    # Theoretical carry basis to the last expiry (~45 days): F * (r - q) * days / 365.
    assert report.basis_es_spx == pytest.approx(7400 * (0.04 - 0.013) * 45 / 365, abs=0.2)
    assert report.front_day_summary.call_wall_spx == pytest.approx(7500 - report.basis_es_spx)


@pytest.fixture
def fake_atas(monkeypatch):
    async def collect(symbol):
        return {"option_quotes": _quotes(now=datetime.now(timezone.utc)), "bars": [{"close": 7400.0}],
                "instrument": {"code": "ES"}, "errors": {}}

    monkeypatch.setattr(api_main.atas_live_service.provider, "collect", collect)
    api_main._CHAIN_CACHE.clear()
    yield
    api_main._CHAIN_CACHE.clear()


def test_api_options_chain_endpoints(fake_atas):
    summary = client.get("/api/options-chain/summary?symbol=ES").json()
    assert summary["symbol"] == "ES" and summary["spot"] == 7400.0
    profile = client.get("/api/options-chain/profile?symbol=SPX").json()  # SPX is served with the ES chain
    assert profile["symbol"] == "ES" and len(profile["profile"]) > 0
    contrast = client.get("/api/options-chain/contrast?symbol=ES").json()
    assert len(contrast["rows"]) == 5 and "Basis teórico" in contrast["basis_note"]
    report = client.get("/api/cme/es-report?symbol=ES").json()
    assert report["contract_month"] == "DEC 26" and report["front_day_summary"]["call_wall_es"] == 7500.0


def test_api_options_chain_reports_atas_unavailable():
    api_main._CHAIN_CACHE.clear()
    response = client.get("/api/options-chain/summary?symbol=ES")
    assert response.status_code == 503
    assert "no disponible" in response.json()["detail"]
    assert client.get("/api/options-chain/summary?symbol=XYZ").status_code == 422
