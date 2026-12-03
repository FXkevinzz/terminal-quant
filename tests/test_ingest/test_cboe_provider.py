from datetime import date

import pytest

from app.ingest.free_apis.cboe_provider import (
    CboeProviderError,
    summarize_chain,
)


def _option(expiry, right, strike, open_interest, root="SPX"):
    encoded_strike = f"{int(strike * 1000):08d}"
    return {
        "option": f"{root}{expiry:%y%m%d}{right}{encoded_strike}",
        "open_interest": float(open_interest),
    }


def test_summarize_chain_selects_nearest_expiry_and_calculates_max_pain():
    nearest = date(2026, 11, 20)
    later = date(2026, 11, 27)
    payload = {
        "timestamp": "2026-11-14 01:04:50",
        "data": {
            "options": [
                _option(nearest, "C", 100, 10),
                _option(nearest, "P", 100, 20, root="SPXO"),
                _option(nearest, "C", 110, 30),
                _option(nearest, "P", 110, 40),
                _option(later, "C", 200, 999),
            ]
        },
    }

    summary = summarize_chain(payload, as_of=date(2026, 11, 14))

    assert summary.expiry == nearest
    assert summary.max_pain == 110
    assert summary.call_open_interest == 40
    assert summary.put_open_interest == 60
    assert summary.contract_count == 4
    assert summary.strike_count == 2
    assert summary.source_timestamp == "2026-11-14 01:04:50"


def test_summarize_chain_rejects_malformed_option_records():
    payload = {"data": {"options": [{"option": "SPX-invalid", "open_interest": 1}]}}

    with pytest.raises(CboeProviderError, match="Unsupported Cboe option symbol"):
        summarize_chain(payload, as_of=date(2026, 11, 14))
