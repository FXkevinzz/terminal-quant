"""Chronological multiclass logistic regression for A/B/C scenario analysis."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SCENARIO_LABELS = ("A", "B", "C")


@dataclass(frozen=True)
class FeatureWeight:
    feature: str
    mean_absolute_coefficient: float
    by_class: dict[str, float]


@dataclass(frozen=True)
class ScenarioMLResult:
    train_samples: int
    holdout_samples: int
    holdout_start: str
    accuracy: float
    log_loss: float
    multiclass_brier_score: float
    feature_weights: tuple[FeatureWeight, ...]


class ScenarioMLOptimizer:
    """Fit and evaluate A/B/C probabilities using a chronological holdout.

    Coefficient magnitudes describe model associations, not causal influence.
    Rows sharing a timestamp are kept in the same chronological partition.
    """

    def __init__(self, test_fraction: float = 0.2, max_iter: int = 1000):
        if not 0.0 < test_fraction < 1.0:
            raise ValueError("test_fraction must be strictly between 0 and 1.")
        if max_iter <= 0:
            raise ValueError("max_iter must be greater than 0.")
        self.test_fraction = test_fraction
        self.max_iter = max_iter

    def fit_evaluate(
        self,
        data: pd.DataFrame,
        label_column: str = "actual_scenario",
        time_column: str = "as_of",
    ) -> ScenarioMLResult:
        """Fit on earlier observations and report metrics/weights on later ones."""
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("data must be a non-empty pandas DataFrame.")
        if not data.columns.is_unique:
            raise ValueError("data must not contain duplicate column names.")
        missing_columns = {label_column, time_column} - set(data.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns: {missing}.")

        labels = data[label_column]
        if labels.isna().any():
            raise ValueError(f"{label_column} must not contain missing values.")
        observed_labels = set(labels.unique())
        if not observed_labels.issubset(SCENARIO_LABELS):
            raise ValueError("Scenario labels must be A, B, or C.")

        feature_columns = [
            column
            for column in data.columns
            if column not in {label_column, time_column}
        ]
        if not feature_columns:
            raise ValueError("At least one feature column is required.")

        timestamps = pd.to_datetime(data[time_column], errors="coerce", utc=True)
        if timestamps.isna().any():
            raise ValueError(f"{time_column} must contain valid timestamps.")

        numeric_columns = [
            column
            for column in feature_columns
            if is_numeric_dtype(data[column].dtype)
        ]
        categorical_columns = [
            column for column in feature_columns if column not in numeric_columns
        ]
        unsupported_columns = [
            column
            for column in categorical_columns
            if is_datetime64_any_dtype(data[column].dtype)
        ]
        if unsupported_columns:
            raise ValueError(
                "Datetime features are unsupported; use them as the time column "
                "or derive numeric/categorical features first."
            )

        time_key = "__scenario_ml_time__"
        while time_key in data.columns:
            time_key += "_"
        ordered = data.assign(**{time_key: timestamps}).sort_values(
            time_key, kind="mergesort"
        )
        unique_times = ordered[time_key].drop_duplicates().reset_index(drop=True)
        split_index = int(len(unique_times) * (1.0 - self.test_fraction))
        if split_index < 1 or split_index >= len(unique_times):
            raise ValueError(
                "The dataset must contain enough distinct timestamps for both "
                "training and holdout."
            )
        holdout_start = unique_times.iloc[split_index]
        train_mask = ordered[time_key] < holdout_start
        train = ordered.loc[train_mask]
        holdout = ordered.loc[~train_mask]

        if set(train[label_column].unique()) != set(SCENARIO_LABELS):
            raise ValueError(
                "The training period must contain examples of A, B, and C."
            )

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__missing__",
                        keep_empty_features=True,
                    ),
                ),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if numeric_columns:
            transformers.append(("numeric", numeric_pipeline, numeric_columns))
        if categorical_columns:
            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )
        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=self.max_iter,
                    ),
                ),
            ]
        )
        model.fit(train[feature_columns], train[label_column])

        classifier = model.named_steps["classifier"]
        class_labels = [str(label) for label in classifier.classes_]
        probabilities = model.predict_proba(holdout[feature_columns])
        one_hot = np.column_stack(
            [holdout[label_column].to_numpy() == label for label in class_labels]
        ).astype(float)
        brier_score = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))

        fitted_preprocessor = model.named_steps["preprocessor"]
        source_features = self._transformed_feature_sources(
            fitted_preprocessor,
            numeric_columns,
            categorical_columns,
        )
        coefficients = classifier.coef_
        feature_weights: list[FeatureWeight] = []
        for feature in feature_columns:
            indices = [
                index
                for index, source_feature in enumerate(source_features)
                if source_feature == feature
            ]
            if not indices:
                raise RuntimeError(
                    f"No model coefficients were produced for feature {feature!r}."
                )
            by_class = {
                label: float(np.mean(np.abs(coefficients[index, indices])))
                for index, label in enumerate(class_labels)
            }
            feature_weights.append(
                FeatureWeight(
                    feature=feature,
                    mean_absolute_coefficient=float(
                        np.mean(list(by_class.values()))
                    ),
                    by_class=by_class,
                )
            )
        feature_weights.sort(
            key=lambda item: item.mean_absolute_coefficient,
            reverse=True,
        )

        return ScenarioMLResult(
            train_samples=len(train),
            holdout_samples=len(holdout),
            holdout_start=holdout_start.isoformat(),
            accuracy=float(
                accuracy_score(
                    holdout[label_column],
                    model.predict(holdout[feature_columns]),
                )
            ),
            log_loss=float(
                log_loss(
                    holdout[label_column],
                    probabilities,
                    labels=classifier.classes_,
                )
            ),
            multiclass_brier_score=brier_score,
            feature_weights=tuple(feature_weights),
        )

    @staticmethod
    def _transformed_feature_sources(
        preprocessor: ColumnTransformer,
        numeric_columns: list[str],
        categorical_columns: list[str],
    ) -> list[str]:
        sources = list(numeric_columns)
        if categorical_columns:
            categorical_pipeline = preprocessor.named_transformers_["categorical"]
            encoder = categorical_pipeline.named_steps["onehot"]
            for column, categories in zip(
                categorical_columns, encoder.categories_
            ):
                sources.extend([column] * len(categories))
        return sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate A/B/C scenario features using logistic regression."
    )
    parser.add_argument("csv_path", type=Path, help="Prepared dataset in CSV format.")
    parser.add_argument("--label-column", default="actual_scenario")
    parser.add_argument("--time-column", default="as_of")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()

    data = pd.read_csv(args.csv_path)
    result = ScenarioMLOptimizer(test_fraction=args.test_fraction).fit_evaluate(
        data,
        label_column=args.label_column,
        time_column=args.time_column,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
