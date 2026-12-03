"""Point-in-time scenario backtesting using GEX snapshots and OHLC bars."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
from pydantic import BaseModel, Field, model_validator

from app.quant.stats import bootstrap_ci, skill_score
from app.storage.db import DUCKDB_PATH


ScenarioLabel = Literal["A", "B", "C"]
NEW_YORK = ZoneInfo("America/New_York")
SCENARIO_LABELS: tuple[ScenarioLabel, ...] = ("A", "B", "C")
REGULAR_SESSION_CLOSE = time(16, 0)
REGULAR_SESSION_SECONDS = 6 * 60 * 60 + 30 * 60


class ScenarioProbabilities(BaseModel):
    a: float = Field(ge=0.0, le=1.0)
    b: float = Field(ge=0.0, le=1.0)
    c: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> "ScenarioProbabilities":
        if abs(self.a + self.b + self.c - 1.0) > 1e-8:
            raise ValueError("Scenario probabilities must sum to 1.0.")
        return self

    def for_scenario(self, scenario: ScenarioLabel) -> float:
        return {"A": self.a, "B": self.b, "C": self.c}[scenario]


class ScenarioForecastRecord(BaseModel):
    as_of: datetime
    gex_timestamp: datetime
    snapshot_received_at: datetime
    instrument: str
    gamma_regime: str
    probabilities: ScenarioProbabilities
    actual_scenario: ScenarioLabel
    probability_source: Literal[
        "regime_history", "instrument_history", "uniform_prior"
    ]
    brier_score: float = Field(ge=0.0, le=2.0)


@dataclass(frozen=True)
class MarketBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class HistoricalSession:
    session_date: date
    as_of: datetime
    gex_timestamp: datetime
    snapshot_received_at: datetime
    instrument: str
    gamma_regime: str
    spot: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    bars: tuple[MarketBar, ...]
    bars_complete: bool


@dataclass(frozen=True)
class ForecastSkill:
    """How the model's OOS Brier compares with naive references.

    Skill = 1 - Brier_model / Brier_reference; > 0 means the model beats the
    reference. The bootstrap interval is on the per-forecast Brier improvement
    over climatology: if it contains 0 the edge is not established.
    """

    uniform_brier: float
    climatology_brier: float
    skill_vs_uniform: Optional[float]
    skill_vs_climatology: Optional[float]
    brier_ci_95: tuple[float, float]
    improvement_vs_climatology_ci_95: tuple[float, float]
    holdout_by_regime: dict[str, int]
    training_by_regime: dict[str, int]
    sufficient_sample: bool
    min_holdout_for_inference: int


@dataclass(frozen=True)
class PointInTimeBacktestResult:
    start_date: date
    end_date: date
    loaded_sessions: int
    excluded_sessions: int
    training_sessions: int
    holdout_sessions: int
    oos_brier_score: float
    forecasts: list[ScenarioForecastRecord]
    skill: Optional[ForecastSkill] = None


LabeledSession = tuple[HistoricalSession, ScenarioLabel]


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        raise TypeError("Pass a date or ISO date string, not a datetime.")
    if isinstance(value, str):
        return date.fromisoformat(value)
    if not isinstance(value, date):
        raise TypeError("Date range values must be date objects or ISO date strings.")
    return value


def _utc_naive(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _utc_aware(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc)


class PointInTimeBacktester:
    """Evaluate GEX-wall scenarios without using data unavailable at forecast time.

    The latest eligible snapshot is selected at 09:30 New York time. Its
    ``timestamp`` and ``received_at`` must both be at or before that cutoff.
    Future regular-session bars label outcomes: A is the first call-wall touch,
    B the first put-wall touch, and C if neither wall is touched. Same-bar
    touches of both walls and sessions without complete bar coverage are
    excluded.
    """

    def __init__(
        self,
        duckdb_path: str | Path = DUCKDB_PATH,
        holdout_ratio: float = 0.20,
        laplace_alpha: float = 1.0,
        bar_interval_seconds: int = 60,
    ):
        if not 0.0 < holdout_ratio < 1.0:
            raise ValueError("holdout_ratio must be strictly between 0 and 1.")
        if laplace_alpha <= 0.0:
            raise ValueError("laplace_alpha must be greater than 0.")
        if (
            bar_interval_seconds <= 0
            or REGULAR_SESSION_SECONDS % bar_interval_seconds != 0
        ):
            raise ValueError(
                "bar_interval_seconds must be a positive divisor of the "
                "regular-session duration."
            )

        self.duckdb_path = Path(duckdb_path)
        self.holdout_ratio = holdout_ratio
        self.laplace_alpha = laplace_alpha
        self.bar_interval_seconds = bar_interval_seconds

    def load_point_in_time_data(
        self, start_date: date | str, end_date: date | str
    ) -> list[HistoricalSession]:
        """Load the latest available GEX snapshot and session bars for each date."""
        start = _as_date(start_date)
        end = _as_date(end_date)
        if start > end:
            raise ValueError("start_date must be on or before end_date.")

        connection = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'main'
                    """
                ).fetchall()
            }
            missing_tables = {"gex_snapshots", "market_bars"} - tables
            if missing_tables:
                missing = ", ".join(sorted(missing_tables))
                raise RuntimeError(
                    f"Missing DuckDB tables: {missing}. Run init_storage() first."
                )

            sessions: list[HistoricalSession] = []
            session_date = start
            while session_date <= end:
                cutoff_local = datetime.combine(
                    session_date, time(9, 30), tzinfo=NEW_YORK
                )
                close_local = datetime.combine(
                    session_date, REGULAR_SESSION_CLOSE, tzinfo=NEW_YORK
                )
                cutoff_utc = _utc_naive(cutoff_local)
                close_utc = _utc_naive(close_local)
                snapshot_rows = connection.execute(
                    """
                    SELECT unit, timestamp, received_at, spot, call_wall,
                           put_wall, regime
                    FROM (
                        SELECT *,
                               ROW_NUMBER() OVER (
                                   PARTITION BY UPPER(unit)
                                   ORDER BY timestamp DESC, received_at DESC
                               ) AS row_number
                        FROM gex_snapshots
                        WHERE timestamp <= ? AND received_at <= ?
                    )
                    WHERE row_number = 1
                    ORDER BY UPPER(unit)
                    """,
                    [cutoff_utc, cutoff_utc],
                ).fetchall()

                for (
                    unit,
                    snapshot_timestamp,
                    received_at,
                    spot,
                    call_wall,
                    put_wall,
                    regime,
                ) in snapshot_rows:
                    instrument = str(unit).strip().upper()
                    if not instrument:
                        continue

                    bar_rows = connection.execute(
                        """
                        SELECT bar_timestamp, open, high, low, close
                        FROM market_bars
                        WHERE UPPER(symbol) = ?
                          AND bar_interval_seconds = ?
                          AND bar_timestamp >= ?
                          AND bar_timestamp < ?
                        ORDER BY bar_timestamp
                        """,
                        [
                            instrument,
                            self.bar_interval_seconds,
                            cutoff_utc,
                            close_utc,
                        ],
                    ).fetchall()
                    if not bar_rows:
                        continue
                    expected_bar_count = (
                        REGULAR_SESSION_SECONDS // self.bar_interval_seconds
                    )
                    bars_complete = len(bar_rows) == expected_bar_count and all(
                        row[0]
                        == cutoff_utc
                        + timedelta(
                            seconds=index * self.bar_interval_seconds
                        )
                        for index, row in enumerate(bar_rows)
                    )
                    bars = tuple(
                        MarketBar(
                            timestamp=_utc_aware(bar_timestamp),
                            open=float(open_price),
                            high=float(high),
                            low=float(low),
                            close=float(close_price),
                        )
                        for (
                            bar_timestamp,
                            open_price,
                            high,
                            low,
                            close_price,
                        ) in bar_rows
                    )
                    sessions.append(
                        HistoricalSession(
                            session_date=session_date,
                            as_of=cutoff_local,
                            gex_timestamp=_utc_aware(snapshot_timestamp),
                            snapshot_received_at=_utc_aware(received_at),
                            instrument=instrument,
                            gamma_regime=str(regime or "unknown").lower(),
                            spot=float(spot) if spot is not None else None,
                            call_wall=(
                                float(call_wall) if call_wall is not None else None
                            ),
                            put_wall=(
                                float(put_wall) if put_wall is not None else None
                            ),
                            bars=bars,
                            bars_complete=bars_complete,
                        )
                    )
                session_date += timedelta(days=1)

            return sessions
        finally:
            connection.close()

    @staticmethod
    def classify_scenario_outcome(
        session: HistoricalSession,
    ) -> Optional[ScenarioLabel]:
        """Classify the first wall touch; return None for missing/ambiguous data."""
        if (
            session.spot is None
            or session.call_wall is None
            or session.put_wall is None
            or session.put_wall >= session.call_wall
            or not session.put_wall < session.spot < session.call_wall
            or not session.bars
            or not session.bars_complete
        ):
            return None

        for bar in sorted(session.bars, key=lambda item: item.timestamp):
            call_touched = bar.high >= session.call_wall
            put_touched = bar.low <= session.put_wall
            if call_touched and put_touched:
                return None
            if call_touched:
                return "A"
            if put_touched:
                return "B"
        return "C"

    def build_forecasts(
        self,
        training_sessions: Sequence[LabeledSession],
        holdout_sessions: Sequence[LabeledSession],
    ) -> list[ScenarioForecastRecord]:
        """Forecast holdout classes from training-only empirical regime rates."""
        if not training_sessions:
            raise ValueError("At least one labeled training session is required.")

        forecasts: list[ScenarioForecastRecord] = []
        for session, actual_scenario in holdout_sessions:
            instrument_history = [
                outcome
                for previous, outcome in training_sessions
                if previous.instrument == session.instrument
            ]
            regime_history = [
                outcome
                for previous, outcome in training_sessions
                if previous.instrument == session.instrument
                and previous.gamma_regime == session.gamma_regime
            ]

            if regime_history:
                history = regime_history
                probability_source = "regime_history"
            elif instrument_history:
                history = instrument_history
                probability_source = "instrument_history"
            else:
                history = []
                probability_source = "uniform_prior"

            counts = Counter(history)
            denominator = len(history) + self.laplace_alpha * len(SCENARIO_LABELS)
            probabilities = ScenarioProbabilities(
                a=(counts["A"] + self.laplace_alpha) / denominator,
                b=(counts["B"] + self.laplace_alpha) / denominator,
                c=(counts["C"] + self.laplace_alpha) / denominator,
            )
            brier_score = sum(
                (
                    probabilities.for_scenario(label)
                    - float(label == actual_scenario)
                )
                ** 2
                for label in SCENARIO_LABELS
            )
            forecasts.append(
                ScenarioForecastRecord(
                    as_of=session.as_of,
                    gex_timestamp=session.gex_timestamp,
                    snapshot_received_at=session.snapshot_received_at,
                    instrument=session.instrument,
                    gamma_regime=session.gamma_regime,
                    probabilities=probabilities,
                    actual_scenario=actual_scenario,
                    probability_source=probability_source,
                    brier_score=brier_score,
                )
            )
        return forecasts

    @staticmethod
    def compute_brier_score(
        forecasts: Sequence[ScenarioForecastRecord],
    ) -> Optional[float]:
        """Return the mean multiclass Brier score (sum over A, B, and C)."""
        if not forecasts:
            return None
        return sum(forecast.brier_score for forecast in forecasts) / len(forecasts)

    def run(
        self, start_date: date | str, end_date: date | str
    ) -> PointInTimeBacktestResult:
        """Run the chronological holdout evaluation for the requested date range."""
        start = _as_date(start_date)
        end = _as_date(end_date)
        sessions = self.load_point_in_time_data(start, end)
        if not sessions:
            raise ValueError(
                "No eligible GEX snapshots were found in the requested date range."
            )

        session_dates = sorted({session.session_date for session in sessions})
        split_index = int(len(session_dates) * (1.0 - self.holdout_ratio))
        if split_index < 1 or split_index >= len(session_dates):
            raise ValueError(
                "The date range must contain enough market sessions for both "
                "training and holdout."
            )

        training_dates = set(session_dates[:split_index])
        training_sessions: list[LabeledSession] = []
        holdout_sessions: list[LabeledSession] = []
        excluded_sessions = 0
        for session in sessions:
            outcome = self.classify_scenario_outcome(session)
            if outcome is None:
                excluded_sessions += 1
            elif session.session_date in training_dates:
                training_sessions.append((session, outcome))
            else:
                holdout_sessions.append((session, outcome))

        if not training_sessions or not holdout_sessions:
            raise ValueError(
                "Classifiable sessions are required in both training and holdout."
            )

        forecasts = self.build_forecasts(training_sessions, holdout_sessions)
        brier_score = self.compute_brier_score(forecasts)
        if brier_score is None:
            raise ValueError("The holdout period produced no scenario forecasts.")
        skill = self.evaluate_skill(training_sessions, holdout_sessions, forecasts)

        return PointInTimeBacktestResult(
            start_date=start,
            end_date=end,
            loaded_sessions=len(sessions),
            excluded_sessions=excluded_sessions,
            training_sessions=len(training_sessions),
            holdout_sessions=len(holdout_sessions),
            oos_brier_score=brier_score,
            forecasts=forecasts,
            skill=skill,
        )

    MIN_HOLDOUT_FOR_INFERENCE = 30

    def evaluate_skill(
        self,
        training_sessions: Sequence[LabeledSession],
        holdout_sessions: Sequence[LabeledSession],
        forecasts: Sequence[ScenarioForecastRecord],
    ) -> ForecastSkill:
        """Compare OOS forecasts with uniform and training-climatology references."""
        training_counts = Counter(outcome for _, outcome in training_sessions)
        total = len(training_sessions) + self.laplace_alpha * len(SCENARIO_LABELS)
        climatology = {
            label: (training_counts[label] + self.laplace_alpha) / total
            for label in SCENARIO_LABELS
        }
        uniform = 1.0 / len(SCENARIO_LABELS)

        def brier(probabilities: dict[str, float], actual: str) -> float:
            return sum(
                (probabilities[label] - float(label == actual)) ** 2
                for label in SCENARIO_LABELS
            )

        model_scores = [forecast.brier_score for forecast in forecasts]
        climatology_scores = [
            brier(climatology, forecast.actual_scenario) for forecast in forecasts
        ]
        uniform_scores = [
            brier({label: uniform for label in SCENARIO_LABELS}, forecast.actual_scenario)
            for forecast in forecasts
        ]
        improvements = [
            reference - model
            for reference, model in zip(climatology_scores, model_scores)
        ]
        model_mean = sum(model_scores) / len(model_scores)
        climatology_mean = sum(climatology_scores) / len(climatology_scores)
        uniform_mean = sum(uniform_scores) / len(uniform_scores)

        return ForecastSkill(
            uniform_brier=uniform_mean,
            climatology_brier=climatology_mean,
            skill_vs_uniform=skill_score(model_mean, uniform_mean),
            skill_vs_climatology=skill_score(model_mean, climatology_mean),
            brier_ci_95=bootstrap_ci(model_scores),
            improvement_vs_climatology_ci_95=bootstrap_ci(improvements),
            holdout_by_regime=dict(
                Counter(session.gamma_regime for session, _ in holdout_sessions)
            ),
            training_by_regime=dict(
                Counter(session.gamma_regime for session, _ in training_sessions)
            ),
            sufficient_sample=len(forecasts) >= self.MIN_HOLDOUT_FOR_INFERENCE,
            min_holdout_for_inference=self.MIN_HOLDOUT_FOR_INFERENCE,
        )
