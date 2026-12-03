import pytest
from pydantic import ValidationError

from app.quant.journal import Scorecard, TradeRecord


def _trade(probability: float, result: str) -> TradeRecord:
    return TradeRecord(
        entry_time="2026-11-13T09:30:00",
        instrument="MNQ",
        scenario="A",
        probability=probability,
        result=result,
        pnl=100.0,
    )


def test_brier_score_averages_binary_outcomes():
    scorecard = Scorecard([
        _trade(probability=0.8, result="winner"),
        _trade(probability=0.3, result="loser"),
    ])

    assert scorecard.brier_score() == pytest.approx((0.2**2 + 0.3**2) / 2)


def test_brier_score_is_none_without_trades():
    assert Scorecard([]).brier_score() is None


def test_trade_probability_must_be_between_zero_and_one():
    with pytest.raises(ValidationError):
        _trade(probability=1.1, result="winner")
