"""Tests for scorecard engine."""
import pytest
from datetime import date, timedelta
from app.quant.scorecard import compute_scorecard, wilson_ci_95


def _make_outcome(session_date: str, correct: int, r: float = 1.0, prob: float = None) -> dict:
    return {
        "session_date": session_date,
        "bias_direction_correct": correct,
        "r_multiple_achieved": r,
        "brier_probability": prob,
    }


class TestWilsonCI:
    def test_zero_n_returns_full_range(self):
        lo, hi = wilson_ci_95(0, 0)
        assert lo == 0.0 and hi == 1.0

    def test_all_hits_ci_high_near_1(self):
        lo, hi = wilson_ci_95(30, 30)
        assert lo > 0.85
        assert hi <= 1.0

    def test_all_misses_ci_low_near_0(self):
        lo, hi = wilson_ci_95(0, 30)
        assert hi < 0.15
        assert lo >= 0.0

    def test_fifty_percent_symmetric(self):
        lo, hi = wilson_ci_95(50, 100)
        center = (lo + hi) / 2
        assert abs(center - 0.5) < 0.01

    def test_ci_always_in_01(self):
        for k, n in [(0, 1), (1, 1), (5, 10), (99, 100)]:
            lo, hi = wilson_ci_95(k, n)
            assert 0.0 <= lo <= hi <= 1.0


class TestHitRate:
    def test_all_correct(self):
        outcomes = [_make_outcome("2026-11-05", 1) for _ in range(5)]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.hit_rate_all == pytest.approx(1.0)

    def test_all_wrong(self):
        outcomes = [_make_outcome("2026-11-05", 0) for _ in range(5)]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.hit_rate_all == pytest.approx(0.0)

    def test_half_correct(self):
        outcomes = (
            [_make_outcome("2026-11-05", 1) for _ in range(5)]
            + [_make_outcome("2026-11-05", 0) for _ in range(5)]
        )
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.hit_rate_all == pytest.approx(0.5)

    def test_empty_returns_none(self):
        result = compute_scorecard([], "2026-11-06")
        assert result.hit_rate_all is None
        assert result.hit_rate_7d is None


class TestWindowFiltering:
    def test_7d_excludes_old(self):
        outcomes = [
            _make_outcome("2026-10-01", 1),  # older than 7d
            _make_outcome("2026-11-05", 0),  # within 7d
        ]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.n_7d == 1
        assert result.hit_rate_7d == pytest.approx(0.0)

    def test_30d_window(self):
        base = date(2026, 11, 6)
        outcomes = []
        for i in range(35):
            d = (base - timedelta(days=i+1)).isoformat()
            outcomes.append(_make_outcome(d, 1))
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.n_30d == 30
        assert result.n_all == 35


class TestBrierScore:
    def test_perfect_brier(self):
        outcomes = [_make_outcome("2026-11-05", 1, prob=1.0) for _ in range(10)]
        for o in outcomes:
            o["brier_probability"] = 1.0
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.brier_score_30d == pytest.approx(0.0)

    def test_no_probability_returns_none(self):
        outcomes = [_make_outcome("2026-11-05", 1) for _ in range(5)]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.brier_score_30d is None


class TestRMultiple:
    def test_ev_r_calculated(self):
        outcomes = [_make_outcome("2026-11-05", 1, r=2.0) for _ in range(3)]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.expected_value_r == pytest.approx(2.0)

    def test_ev_r_mixed(self):
        outcomes = [
            _make_outcome("2026-11-04", 1, r=3.0),
            _make_outcome("2026-11-05", 0, r=-1.0),
        ]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.expected_value_r == pytest.approx(1.0)

    def test_ev_r_none_when_no_data(self):
        outcomes = [{"session_date": "2026-11-05", "bias_direction_correct": 1,
                     "r_multiple_achieved": None, "brier_probability": None}]
        result = compute_scorecard(outcomes, "2026-11-06")
        assert result.expected_value_r is None


class TestToDbDict:
    def test_all_keys_present(self):
        outcomes = [_make_outcome("2026-11-05", 1, r=1.5)]
        result = compute_scorecard(outcomes, "2026-11-06")
        d = result.to_db_dict()
        required = {"as_of_date", "hit_rate_7d", "hit_rate_30d", "hit_rate_all",
                    "brier_score_7d", "brier_score_30d", "expected_value_r",
                    "wilson_ci_low_30d", "wilson_ci_high_30d", "n_7d", "n_30d", "n_all"}
        assert required.issubset(set(d.keys()))
