"""
Tests for FRED / ALFRED client point-in-time vintages, Economic Calendar, and Market Data provider.
"""

from datetime import date
from app.ingest.calendar_client import EconomicCalendarClient
from app.ingest.fred_client import AlfredClient
from app.ingest.market_data import MockMarketDataProvider


def test_alfred_point_in_time_vintage():
    client = AlfredClient()

    # Query Fed Funds Rate as of Nov 6, 2026
    val = client.get_point_in_time_value(
        series_id="DFF",
        observation_date=date(2026, 11, 5),
        as_of_date=date(2026, 11, 6),
    )
    assert val == 4.83

    # Query 2s10s yield curve spread
    spread_2s10s = client.get_point_in_time_value(
        series_id="T10Y2Y",
        observation_date=date(2026, 11, 5),
        as_of_date=date(2026, 11, 6),
    )
    assert spread_2s10s == 0.14


def test_economic_calendar_events_parsing():
    cal = EconomicCalendarClient()
    events = cal.fetch_calendar(target_date=date(2026, 11, 6))

    assert len(events) >= 3
    event_names = [e.name for e in events]
    assert any("Non-Farm" in name for name in event_names)
    assert any("Unemployment" in name for name in event_names)
    assert any(e.impact == "high" for e in events)


def test_mock_market_data_provider():
    provider = MockMarketDataProvider()

    # Spots
    assert provider.get_spot("SPX") == 7366.0
    assert provider.get_spot("NDX") == 27039.0
    assert provider.get_spot("ES") == 7396.0

    # Volatility snapshot
    vol = provider.get_volatility_complex()
    assert vol["VIX"] == 27.0
    assert vol["VIX9D"] == 35.0
    assert vol["VIX3M"] == 20.5

    # Cross-asset returns
    returns = provider.get_cross_asset_1d_returns()
    assert returns["SPX"] == -4.36
    assert returns["TLT"] < 0
    assert returns["GLD"] < 0
