"""
Data quality control and freshness evaluation.
Enforces that every data point carries source, timestamp, and age.
Flags or excludes stale levels based on configured max_age.
A stale level is strictly worse than no level.
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import yaml

from app.briefing.schemas import (
    DataHealth,
    OverallHealthStatus,
    PriceLevel,
    SourceHealth,
    SourceStatus,
)


def load_freshness_thresholds(config_path: str = "config/settings.yaml") -> Dict[str, float]:
    """
    Loads freshness thresholds in seconds from config.
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg.get("data_freshness_seconds", {
            "gex_levels": 7200.0,
            "spot_prices": 900.0,
            "macro": 86400.0,
            "manual_upload": 14400.0,
        })
    except Exception:
        return {
            "gex_levels": 7200.0,
            "spot_prices": 900.0,
            "macro": 86400.0,
            "manual_upload": 14400.0,
        }


def evaluate_source_health(
    source_name: str,
    last_update: datetime,
    as_of: Optional[datetime] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> SourceHealth:
    """
    Computes age and status (ok, delayed, down) for a source.
    """
    if as_of is None:
        as_of = datetime.now(timezone.utc)
    if thresholds is None:
        thresholds = load_freshness_thresholds()

    max_age = thresholds.get(source_name, 7200.0)
    # Ensure timezone awareness
    if last_update.tzinfo is None:
        last_update = last_update.replace(tzinfo=timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    age_seconds = max(0.0, (as_of - last_update).total_seconds())

    if age_seconds <= max_age:
        status = SourceStatus.OK
    elif age_seconds <= max_age * 2:
        status = SourceStatus.DELAYED
    else:
        status = SourceStatus.DOWN

    return SourceHealth(
        source=source_name,
        last_update=last_update,
        age_seconds=round(age_seconds, 1),
        status=status,
    )


def build_overall_health(sources: List[SourceHealth]) -> DataHealth:
    """
    Aggregates per-source health into overall status.
    - If any source is down -> STALE
    - If any source is delayed -> DEGRADED
    - Otherwise -> OK
    """
    if not sources:
        return DataHealth(overall=OverallHealthStatus.DEGRADED, per_source=[])

    if any(s.status == SourceStatus.DOWN for s in sources):
        overall = OverallHealthStatus.STALE
    elif any(s.status == SourceStatus.DELAYED for s in sources):
        overall = OverallHealthStatus.DEGRADED
    else:
        overall = OverallHealthStatus.OK

    return DataHealth(overall=overall, per_source=sources)


def filter_stale_levels(
    levels: List[PriceLevel],
    as_of: datetime,
    thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[List[PriceLevel], List[PriceLevel], List[str]]:
    """
    Splits levels into valid and stale.
    Returns: (valid_levels, stale_levels, warnings)
    Stale levels are excluded from calculation and flagged.
    """
    if thresholds is None:
        thresholds = load_freshness_thresholds()

    valid: List[PriceLevel] = []
    stale: List[PriceLevel] = []
    warnings: List[str] = []

    for lvl in levels:
        lvl_ts = lvl.ts
        if lvl_ts.tzinfo is None:
            lvl_ts = lvl_ts.replace(tzinfo=timezone.utc)
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)

        age = (as_of - lvl_ts).total_seconds()
        max_age = thresholds.get(lvl.source, 14400.0)

        if age > max_age:
            stale.append(lvl)
            warnings.append(
                f"NIVEL EXCLUIDO POR ANTIGÜEDAD: {lvl.price} ({lvl.type}) de fuente '{lvl.source}' "
                f"tiene {age/3600:.1f}h de antigüedad (máximo permitido: {max_age/3600:.1f}h)."
            )
        else:
            valid.append(lvl)

    return valid, stale, warnings
