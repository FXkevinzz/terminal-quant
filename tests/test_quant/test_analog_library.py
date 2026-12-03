"""Tests for Analog Library Engine."""
from datetime import date, timedelta
import pandas as pd

from app.briefing.schemas import AnalogTier
from app.quant.analog_library import (
    AnalogLibraryEngine,
    AnalogQuery,
    deduplicate_events,
)


def _make_historical_df() -> pd.DataFrame:
    base = date(2026, 11, 1)
    rows = []
    # 50 days of synthetic history
    for i in range(1, 51):
        d = base - timedelta(days=i)
        # Alternate between regimes and return values
        rows.append({
            "date": d.isoformat(),
            "vix": 25.0 + (i % 10),
            "vix_change_pct": (i % 5) - 2.0,
            "spx_return_1d": -1.0 if i % 2 == 0 else 1.0,
            "spx_forward_return_1d": 0.8 if i % 3 != 0 else -0.5,
            "gamma_regime": "negative" if i % 2 == 0 else "positive",
            "dist_gflip_pct": -2.0 + (i % 4) * 0.5,
        })
    return pd.DataFrame(rows)


class TestDeduplicateEvents:
    def test_empty_dates(self):
        assert deduplicate_events([]) == 0

    def test_single_date(self):
        assert deduplicate_events([date(2026, 11, 1)]) == 1

    def test_consecutive_days_clustered_into_one(self):
        dates = [
            date(2026, 11, 1),
            date(2026, 11, 2),
            date(2026, 11, 3),
        ]
        assert deduplicate_events(dates, max_gap_days=2) == 1

    def test_separated_clusters(self):
        dates = [
            date(2026, 11, 1),
            date(2026, 11, 2),
            date(2026, 11, 10),
            date(2026, 11, 11),
        ]
        assert deduplicate_events(dates, max_gap_days=3) == 2


class TestAnalogLibraryEngine:
    def test_tier1_matching(self):
        df = _make_historical_df()
        engine = AnalogLibraryEngine(df)

        query = AnalogQuery(
            as_of_date="2026-11-06",
            vix=28.0,
            spx_1d_return_pct=-1.0,
        )
        group = engine.query_tier1_long_history(query)
        assert group is not None
        assert group.tier == AnalogTier.LONG_HISTORY
        assert group.sample_size > 0
        assert group.effective_sample_size <= group.sample_size
        assert 0.0 <= group.base_rate <= 1.0
        assert 0.0 <= group.ci_low <= group.base_rate <= group.ci_high <= 1.0

    def test_tier2_gamma_conditional(self):
        df = _make_historical_df()
        engine = AnalogLibraryEngine(df)

        query = AnalogQuery(
            as_of_date="2026-11-06",
            vix=28.0,
            gamma_regime="negative",
            distance_to_gflip_pct=-1.5,
        )
        group = engine.query_tier2_gamma_conditional(query)
        assert group is not None
        assert group.tier == AnalogTier.GAMMA_CONDITIONAL
        assert group.sample_size > 0
        assert "Regime=negative" in group.criteria

    def test_point_in_time_filtering(self):
        # Query date is earlier than all data
        df = _make_historical_df()
        engine = AnalogLibraryEngine(df)

        query = AnalogQuery(
            as_of_date="2025-01-01",  # Before any records
            vix=28.0,
        )
        group = engine.query_tier1_long_history(query)
        assert group is None

    def test_find_all_analogs(self):
        df = _make_historical_df()
        engine = AnalogLibraryEngine(df)

        query = AnalogQuery(
            as_of_date="2026-11-06",
            vix=28.0,
            gamma_regime="positive",
        )
        results = engine.find_all_analogs(query)
        assert len(results) >= 1
