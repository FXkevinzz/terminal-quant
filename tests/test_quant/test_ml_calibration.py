"""Tests for Phase 6 Machine Learning Calibration Engine."""
import numpy as np

from app.quant.ml_calibration import (
    CalibratedLogisticModel,
    WalkForwardValidator,
    FeatureDriftDetector,
    ModelPromoter,
)


class TestCalibratedLogisticModel:
    def test_fit_and_monotonicity(self):
        # Generate synthetic scores with signal: higher score -> higher prob
        np.random.seed(42)
        scores = np.linspace(-60, 60, 100)
        # Prob increases with score
        true_probs = 1.0 / (1.0 + np.exp(-0.05 * scores))
        labels = (np.random.rand(100) < true_probs).astype(float)

        model = CalibratedLogisticModel()
        res = model.fit(scores, labels)

        assert res.is_converged
        assert model.a > 0  # Slope should be positive (monotonic)
        assert res.brier_score_train < 0.25  # Better than coin flip

        # Check monotonic predictions
        test_scores = np.array([-50.0, 0.0, 50.0])
        preds = model.predict_proba(test_scores)
        assert preds[0] < preds[1] < preds[2]
        assert (preds >= 0.0).all() and (preds <= 1.0).all()


class TestWalkForwardValidator:
    def test_expanding_window_evaluation(self):
        np.random.seed(42)
        n = 100
        scores = np.random.randn(n) * 30
        labels = (scores > 0).astype(float)

        validator = WalkForwardValidator(train_window_size=40, test_window_size=10)
        results, agg_brier = validator.evaluate(scores, labels)

        # 100 samples with train=40, test=10 -> windows at 40-50, 50-60, 60-70, 70-80, 80-90, 90-100 = 6 windows
        assert len(results) == 6
        assert agg_brier < 0.25
        for w in results:
            assert w.train_size >= 40
            assert w.test_size == 10
            assert 0.0 <= w.brier_score_oos <= 1.0


class TestFeatureDriftDetector:
    def test_no_drift_identical_distributions(self):
        np.random.seed(42)
        ref = np.random.normal(loc=20.0, scale=4.0, size=100)
        curr = np.random.normal(loc=20.0, scale=4.0, size=100)

        detector = FeatureDriftDetector(alpha=0.05)
        report = detector.check_drift("vix", ref, curr)

        assert not report.drift_detected
        assert report.p_value > 0.05

    def test_drift_detected_shifted_distribution(self):
        np.random.seed(42)
        ref = np.random.normal(loc=18.0, scale=3.0, size=100)
        curr = np.random.normal(loc=35.0, scale=8.0, size=100)  # Post-shock high vol

        detector = FeatureDriftDetector(alpha=0.05)
        report = detector.check_drift("vix", ref, curr)

        assert report.drift_detected
        assert report.p_value < 0.01
        assert report.ks_statistic > 0.30


class TestModelPromoter:
    def test_promotes_when_all_criteria_met(self):
        can_promote, reason = ModelPromoter.should_promote(
            oos_brier_score=0.18,
            naive_brier_score=0.25,
            total_oos_samples=50,
            min_samples=30,
        )
        assert can_promote
        assert "cumplidos" in reason.lower()

    def test_rejects_insufficient_sample(self):
        can_promote, reason = ModelPromoter.should_promote(
            oos_brier_score=0.18,
            naive_brier_score=0.25,
            total_oos_samples=15,
            min_samples=30,
        )
        assert not can_promote
        assert "insuficiente" in reason.lower()

    def test_rejects_poor_brier_score(self):
        can_promote, reason = ModelPromoter.should_promote(
            oos_brier_score=0.28,
            naive_brier_score=0.25,
            total_oos_samples=50,
            min_samples=30,
        )
        assert not can_promote
        assert "no supera" in reason.lower()
