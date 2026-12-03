from datetime import date, timedelta

import pandas as pd
import pytest

from app.quant.ml_optimizer import ScenarioMLOptimizer


def _scenario_data() -> pd.DataFrame:
    labels = ("A", "B", "C")
    gamma = {"A": 3.0, "B": -3.0, "C": 0.0}
    regimes = {"A": "positive", "B": "negative", "C": "neutral"}
    start = date(2026, 1, 1)
    return pd.DataFrame(
        [
            {
                "as_of": start + timedelta(days=index),
                "actual_scenario": labels[index % len(labels)],
                "net_gamma": gamma[labels[index % len(labels)]],
                "gamma_regime": regimes[labels[index % len(labels)]],
                "vix": 20.0 + index % 4,
            }
            for index in range(30)
        ]
    )


def test_optimizer_uses_chronological_holdout_and_ranks_features():
    result = ScenarioMLOptimizer().fit_evaluate(_scenario_data())

    assert result.train_samples == 24
    assert result.holdout_samples == 6
    assert result.holdout_start.startswith("2026-01-25")
    assert 0.0 <= result.accuracy <= 1.0
    assert result.log_loss >= 0.0
    assert 0.0 <= result.multiclass_brier_score <= 2.0
    assert {weight.feature for weight in result.feature_weights} == {
        "net_gamma",
        "gamma_regime",
        "vix",
    }
    assert result.feature_weights[0].feature in {"net_gamma", "gamma_regime"}
    assert set(result.feature_weights[0].by_class) == {"A", "B", "C"}


def test_optimizer_rejects_training_data_without_all_scenario_classes():
    data = _scenario_data()
    data["actual_scenario"] = "A"

    with pytest.raises(ValueError, match="A, B, and C"):
        ScenarioMLOptimizer().fit_evaluate(data)


def test_optimizer_keeps_rows_with_same_timestamp_in_one_partition():
    data = _scenario_data()
    data.loc[1, "as_of"] = data.loc[0, "as_of"]

    result = ScenarioMLOptimizer().fit_evaluate(data)

    assert result.train_samples + result.holdout_samples == len(data)
