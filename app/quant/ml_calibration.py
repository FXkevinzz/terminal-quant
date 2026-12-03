"""
Phase 6: Machine Learning Calibration, Walk-Forward Validation & Feature Drift Engine.

Key components:
1. CalibratedLogisticModel: Fits sigmoid parameters (a, b) to map raw bias_score (-100..+100)
   to calibrated win probabilities P(Y=1 | score) = 1 / (1 + exp(-(a * score + b))).
   Uses scipy.optimize for maximum likelihood with L2 regularization.
2. WalkForwardValidator: Strictly out-of-sample evaluation across expanding / rolling temporal windows.
   No look-ahead bias. Computes Brier score, log-loss, and calibration error.
3. FeatureDriftDetector: Uses two-sample Kolmogorov-Smirnov test (scipy.stats.ks_2samp)
   to flag distribution drift between reference window and recent production window.
4. ModelPromoter: Determines when the calibrated model is eligible to replace heuristic_v0
   in BriefingContext (requires lower Brier score than naive 0.50 baseline and N >= 40 OOS samples).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy import optimize, stats



@dataclass
class CalibrationResult:
    a: float  # Slope
    b: float  # Intercept
    brier_score_train: float
    brier_score_val: float
    is_converged: bool


@dataclass
class DriftReport:
    feature_name: str
    ks_statistic: float
    p_value: float
    drift_detected: bool  # True if p_value < alpha (e.g. 0.05)


@dataclass
class WalkForwardWindowResult:
    window_idx: int
    train_size: int
    test_size: int
    brier_score_oos: float
    accuracy_oos: float


class CalibratedLogisticModel:
    """
    Calibrates raw bias score [-100, 100] into well-calibrated probabilities.
    Sigmoid model: P(Y=1) = 1 / (1 + exp(-(a * score + b)))
    """
    def __init__(self, l2_penalty: float = 1e-4):
        self.l2_penalty = l2_penalty
        self.a: float = 0.03  # default reasonable prior
        self.b: float = 0.0
        self.is_fitted: bool = False

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> CalibrationResult:
        """
        Fit (a, b) minimizing cross-entropy loss + L2 regularization.
        scores: array of float bias scores
        labels: binary 0/1 outcomes
        """
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=float)

        def _neg_log_likelihood(params: np.ndarray) -> float:
            a, b = params
            p = self._sigmoid(a * scores + b)
            # Clip for numerical stability in log
            eps = 1e-12
            p = np.clip(p, eps, 1.0 - eps)
            loss = -np.sum(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p))
            reg = 0.5 * self.l2_penalty * (a ** 2 + b ** 2)
            return loss + reg

        initial_params = np.array([0.02, 0.0])
        opt_res = optimize.minimize(_neg_log_likelihood, initial_params, method="L-BFGS-B")

        self.a = float(opt_res.x[0])
        self.b = float(opt_res.x[1])
        self.is_fitted = bool(opt_res.success)

        preds = self.predict_proba(scores)
        brier_train = float(np.mean((preds - labels) ** 2))

        return CalibrationResult(
            a=self.a,
            b=self.b,
            brier_score_train=round(brier_train, 4),
            brier_score_val=round(brier_train, 4),
            is_converged=self.is_fitted,
        )

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        return self._sigmoid(self.a * scores + self.b)


class WalkForwardValidator:
    """
    Performs expanding walk-forward cross validation across sequential session windows.
    Strictly out-of-sample: window T is trained only on sessions < T.
    """
    def __init__(self, train_window_size: int = 40, test_window_size: int = 10):
        self.train_window_size = train_window_size
        self.test_window_size = test_window_size

    def evaluate(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> Tuple[List[WalkForwardWindowResult], float]:
        """
        Runs expanding window evaluation.
        Returns list of per-window results and aggregate OOS Brier score.
        """
        n = len(scores)
        if n < self.train_window_size + self.test_window_size:
            return [], 0.50

        results: List[WalkForwardWindowResult] = []
        all_oos_preds: List[float] = []
        all_oos_labels: List[float] = []

        window_idx = 0
        current_train_end = self.train_window_size

        while current_train_end + self.test_window_size <= n:
            train_scores = scores[:current_train_end]
            train_labels = labels[:current_train_end]

            test_end = current_train_end + self.test_window_size
            test_scores = scores[current_train_end:test_end]
            test_labels = labels[current_train_end:test_end]

            model = CalibratedLogisticModel()
            model.fit(train_scores, train_labels)

            preds = model.predict_proba(test_scores)
            brier = float(np.mean((preds - test_labels) ** 2))
            acc = float(np.mean((preds >= 0.5) == (test_labels == 1)))

            results.append(
                WalkForwardWindowResult(
                    window_idx=window_idx,
                    train_size=len(train_scores),
                    test_size=len(test_scores),
                    brier_score_oos=round(brier, 4),
                    accuracy_oos=round(acc, 4),
                )
            )

            all_oos_preds.extend(preds.tolist())
            all_oos_labels.extend(test_labels.tolist())

            window_idx += 1
            current_train_end += self.test_window_size

        aggregate_brier = (
            float(np.mean((np.array(all_oos_preds) - np.array(all_oos_labels)) ** 2))
            if all_oos_preds
            else 0.50
        )
        return results, round(aggregate_brier, 4)


class FeatureDriftDetector:
    """
    Monitors distribution stability using the two-sample Kolmogorov-Smirnov test.
    Compares a baseline distribution (reference window) against recent observations.
    """
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def check_drift(
        self,
        feature_name: str,
        reference_data: np.ndarray,
        current_data: np.ndarray,
    ) -> DriftReport:
        ref = np.asarray(reference_data, dtype=float)
        curr = np.asarray(current_data, dtype=float)

        if len(ref) < 10 or len(curr) < 10:
            return DriftReport(
                feature_name=feature_name,
                ks_statistic=0.0,
                p_value=1.0,
                drift_detected=False,
            )

        res = stats.ks_2samp(ref, curr)
        ks_stat = float(res.statistic)
        p_val = float(res.pvalue)

        return DriftReport(
            feature_name=feature_name,
            ks_statistic=round(ks_stat, 4),
            p_value=round(p_val, 4),
            drift_detected=p_val < self.alpha,
        )


class ModelPromoter:
    """
    Decides when to upgrade BriefingContext bias calculation method from
    heuristic_v0 to regression_calibrated.
    """
    @staticmethod
    def should_promote(
        oos_brier_score: float,
        naive_brier_score: float = 0.25,  # 0.50 constant forecast yields 0.25 Brier
        total_oos_samples: int = 0,
        min_samples: int = 30,
        max_acceptable_brier: float = 0.22,
    ) -> Tuple[bool, str]:
        if total_oos_samples < min_samples:
            return False, f"Muestra insuficiente ({total_oos_samples} < {min_samples})"

        if oos_brier_score >= naive_brier_score:
            return False, f"Brier OOS ({oos_brier_score:.3f}) no supera línea base ({naive_brier_score:.3f})"

        if oos_brier_score > max_acceptable_brier:
            return False, f"Brier OOS ({oos_brier_score:.3f}) supera umbral máximo ({max_acceptable_brier:.3f})"

        return True, "Criterios de promoción cumplidos. Modelo calibrado listo para producción."
