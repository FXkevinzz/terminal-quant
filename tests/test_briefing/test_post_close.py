"""Tests for post-close evaluator."""
from app.briefing.post_close_evaluator import evaluate_session
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def _ctx():
    return get_golden_briefing_context_20261106()


class TestBiasDirectionCheck:
    def test_bias_bullish_market_up(self):
        ctx = _ctx()
        ctx.bias.score = 30
        out = evaluate_session(ctx, 7300, 7400, 7280, 7420, "2026-11-06")
        assert out.bias_direction_correct is True

    def test_bias_bullish_market_down(self):
        ctx = _ctx()
        ctx.bias.score = 30
        out = evaluate_session(ctx, 7400, 7300, 7290, 7410, "2026-11-06")
        assert out.bias_direction_correct is False

    def test_bias_bearish_market_down(self):
        ctx = _ctx()
        ctx.bias.score = -40
        out = evaluate_session(ctx, 7400, 7300, 7290, 7410, "2026-11-06")
        assert out.bias_direction_correct is True

    def test_bias_neutral_market_up(self):
        ctx = _ctx()
        ctx.bias.score = 0
        out = evaluate_session(ctx, 7300, 7310, 7290, 7320, "2026-11-06")
        # score=0 -> bias_bullish=False, actual_up=True -> incorrect
        assert out.bias_direction_correct is False


class TestActualChangePct:
    def test_percent_calculated(self):
        ctx = _ctx()
        out = evaluate_session(ctx, 7000, 7350, 6980, 7360, "2026-11-06")
        assert abs(out.actual_change_pct - 5.0) < 0.01

    def test_implied_move_actual(self):
        ctx = _ctx()
        out = evaluate_session(ctx, 7000, 7350, 6980, 7360, "2026-11-06")
        assert abs(out.implied_move_actual - 350.0) < 0.01


class TestToDbDict:
    def test_targets_hit_serialized_as_json(self):
        ctx = _ctx()
        out = evaluate_session(ctx, 7300, 7420, 7280, 7430, "2026-11-06")
        d = out.to_db_dict()
        import json
        assert isinstance(d["targets_hit"], str)
        json.loads(d["targets_hit"])  # must be valid JSON

    def test_bias_correct_as_int(self):
        ctx = _ctx()
        ctx.bias.score = 20
        out = evaluate_session(ctx, 7300, 7400, 7280, 7420, "2026-11-06")
        d = out.to_db_dict()
        assert d["bias_direction_correct"] in (0, 1)
