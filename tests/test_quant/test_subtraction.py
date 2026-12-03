from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from app.quant.subtraction import (
    evaluate,
    group_decisions,
    permutation_p,
    review_lines,
)


def _trade(at, points, side="long", root="ES", account="A", qty=1.0):
    price = 6000.0
    close = price + points if side == "long" else price - points
    return SimpleNamespace(account_id=account, open_time=at, close_time=at + timedelta(minutes=3),
                           open_price=price, close_price=close, quantity=qty, side=side,
                           pnl=points * 5 * qty, root=root, trend_30m=None, with_flow=None, vs_vwap=None)


def _utc(day, hh, mm, ss=0):
    # November 2026 (after DST ends): New York = UTC-5
    return datetime(2026, 11, day, hh + 5, mm, ss, tzinfo=timezone.utc)


def test_copies_within_ten_seconds_are_one_decision():
    trades = [_trade(_utc(10, 10, 0), 4, account="A"), _trade(_utc(10, 10, 0, 6), 2, account="B"),
              _trade(_utc(10, 10, 0, 30), 1, account="A")]
    decisions = group_decisions(trades)
    assert len(decisions) == 2
    assert decisions[0].copies == 2
    assert decisions[0].points == 3.0
    assert decisions[0].micro == 15.0  # 3 pts x 5 $ (ES micro)
    assert decisions[0].money == 30.0  # 20 + 10 $ real
    assert decisions[1].index_in_day == 2


def test_after_loss_flag_needs_a_loss_within_ten_minutes():
    trades = [_trade(_utc(10, 10, 0), -4), _trade(_utc(10, 10, 8), 2), _trade(_utc(10, 11, 0), 1)]
    decisions = group_decisions(trades)
    assert [d.after_loss for d in decisions] == [False, True, False]


def test_permutation_p_detects_a_clear_difference():
    values = np.array([-10.0] * 10 + [10.0] * 10)
    flags = np.array([True] * 10 + [False] * 10)
    assert permutation_p(values, flags, permutations=2000) < 0.01
    assert permutation_p(-values, flags, permutations=2000) > 0.9


def test_revenge_trades_become_a_candidate_and_reach_the_review():
    trades = []
    for day in range(2, 28):
        if datetime(2026, 11, day).weekday() >= 5:
            continue
        trades.append(_trade(_utc(day, 10, 0), -3))  # a loss…
        trades.append(_trade(_utc(day, 10, 5), -6))  # …and the revenge entry 2 min after its close
        trades.append(_trade(_utc(day, 13, 0), 5))
    decisions = group_decisions(trades)
    report = evaluate(decisions)
    rule = next(r for r in report.rules if r.code == "R-H")
    assert rule.inside == 20
    assert rule.verdict.startswith("CANDIDATA")
    assert report.saved_by_candidates > 0
    lines = review_lines(date(2026, 11, 3), decisions, report)
    assert lines[0].startswith("✂️")
    assert any("R-H" in line for line in lines[1:])


def test_small_samples_are_not_tested():
    decisions = group_decisions([_trade(_utc(10, 10, 0), 1), _trade(_utc(11, 10, 0), -1)])
    report = evaluate(decisions)
    assert all(r.p_value is None and r.verdict.startswith("muestra insuficiente") for r in report.rules
               if r.inside < 8 or r.outside < 8)
    assert report.notes
