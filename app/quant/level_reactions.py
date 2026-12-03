"""Do price levels matter? Reaction study with a placebo control.

A *touch* happens when price approaches a level from one side (the previous
bar closed more than ``tol`` away) and a bar reaches it. From that bar on we
look at most ``horizon`` minutes ahead:

* **bounce**: price moves ``target`` away from the level back on the side it
  came from, before
* **break**: price trades ``target`` through the level;
* otherwise **undecided** (neither within the horizon). A bar that hits both
  thresholds is **ambiguous** (1-minute bars hide the order) and excluded.

With symmetric thresholds a level carrying no information bounces about as
often as it breaks, but drift and volatility shift that, so the real level is
compared with *placebo* levels: the same series shifted by fixed percentages,
which keep the update times and the market conditions and lose the
location. A level type "works" only if its bounce rate beats the pooled
placebo rate (Fisher exact test), with Benjamini-Hochberg across the types
tested.

Levels are point-in-time: each value is used only after ``available_at`` and
until it is replaced or ``max_age`` expires.
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
from scipy.stats import fisher_exact

from app.quant.stats import benjamini_hochberg, wilson_interval
from app.storage import db

NEW_YORK = ZoneInfo("America/New_York")
PLACEBO_OFFSETS_PCT = (-0.6, -0.45, -0.3, -0.15, 0.15, 0.3, 0.45, 0.6)


@dataclass(frozen=True)
class LevelPoint:
    symbol: str
    level_type: str
    available_at: datetime  # UTC, aware
    price: float
    source: str = ""


@dataclass
class BarArrays:
    times: np.ndarray  # int seconds (bar open, UTC)
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


@dataclass(frozen=True)
class StudyParams:
    tol_pct: float = 0.02  # touch tolerance, % of price
    target_pct: float = 0.10  # bounce / break distance, % of price
    horizon_bars: int = 30
    cooldown_bars: int = 30
    max_age_hours: float = 24.0


@dataclass
class Outcomes:
    touches: int = 0
    bounces: int = 0
    breaks: int = 0
    undecided: int = 0
    ambiguous: int = 0

    def add(self, other: "Outcomes") -> None:
        self.touches += other.touches
        self.bounces += other.bounces
        self.breaks += other.breaks
        self.undecided += other.undecided
        self.ambiguous += other.ambiguous

    @property
    def decided(self) -> int:
        return self.bounces + self.breaks

    @property
    def bounce_rate(self) -> Optional[float]:
        return self.bounces / self.decided if self.decided else None


@dataclass
class LevelTypeResult:
    symbol: str
    level_type: str
    real: Outcomes
    placebo: Outcomes
    placebo_rates: list[float]
    bounce_rate: Optional[float]
    bounce_rate_ci_95: Optional[tuple[float, float]]
    placebo_bounce_rate: Optional[float]
    edge_pp: Optional[float]  # percentage points over placebo
    p_value: Optional[float]
    q_value: Optional[float] = None
    verdict: str = ""


@dataclass
class StudyReport:
    params: StudyParams
    results: list[LevelTypeResult]
    sources: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _active_level_per_bar(times: np.ndarray, points: Sequence[LevelPoint], max_age: float) -> np.ndarray:
    """Level price valid at each bar open (NaN when none is valid)."""
    out = np.full(len(times), np.nan)
    if not points:
        return out
    stamps = [int(point.available_at.timestamp()) for point in points]
    for index, bar_time in enumerate(times):
        position = bisect.bisect_right(stamps, int(bar_time)) - 1
        if position >= 0 and bar_time - stamps[position] <= max_age:
            out[index] = points[position].price
    return out


def evaluate_levels(bars: BarArrays, levels: np.ndarray, params: StudyParams) -> Outcomes:
    """Touches and outcomes for one per-bar level path."""
    result = Outcomes()
    high, low, close = bars.high, bars.low, bars.close
    count = len(close)
    next_allowed = 0
    for index in range(1, count):
        level = levels[index]
        if index < next_allowed or math.isnan(level) or math.isnan(levels[index - 1]):
            continue
        tol = level * params.tol_pct / 100
        distance = close[index - 1] - level
        if abs(distance) <= tol:
            continue
        from_above = distance > 0
        touched = low[index] <= level + tol if from_above else high[index] >= level - tol
        if not touched:
            continue
        result.touches += 1
        next_allowed = index + params.cooldown_bars
        target = level * params.target_pct / 100
        outcome = "undecided"
        end = min(count, index + params.horizon_bars + 1)
        for j in range(index, end):
            if from_above:
                broke = low[j] <= level - target
                bounced = j > index and high[j] >= level + target
            else:
                broke = high[j] >= level + target
                bounced = j > index and low[j] <= level - target
            if broke and bounced:
                outcome = "ambiguous"
                break
            if broke:
                outcome = "break"
                break
            if bounced:
                outcome = "bounce"
                break
        if outcome == "bounce":
            result.bounces += 1
        elif outcome == "break":
            result.breaks += 1
        elif outcome == "ambiguous":
            result.ambiguous += 1
        else:
            result.undecided += 1
    return result


def run_study(
    bars_by_symbol: dict[str, BarArrays],
    levels: Iterable[LevelPoint],
    params: StudyParams = StudyParams(),
    *,
    min_decided: int = 30,
) -> StudyReport:
    grouped: dict[tuple[str, str], list[LevelPoint]] = defaultdict(list)
    for point in levels:
        if point.symbol in bars_by_symbol and point.price and point.price > 0:
            grouped[(point.symbol, point.level_type)].append(point)

    results: list[LevelTypeResult] = []
    max_age = params.max_age_hours * 3600
    for (symbol, level_type), points in sorted(grouped.items()):
        points.sort(key=lambda point: point.available_at)
        bars = bars_by_symbol[symbol]
        path = _active_level_per_bar(bars.times, points, max_age)
        real = evaluate_levels(bars, path, params)
        placebo = Outcomes()
        rates = []
        for offset in PLACEBO_OFFSETS_PCT:
            shifted = evaluate_levels(bars, path * (1 + offset / 100), params)
            placebo.add(shifted)
            if shifted.bounce_rate is not None:
                rates.append(shifted.bounce_rate)
        p_value = None
        if real.decided and placebo.decided:
            _, p_value = fisher_exact(
                [[real.bounces, real.breaks], [placebo.bounces, placebo.breaks]], alternative="two-sided"
            )
        rate = real.bounce_rate
        placebo_rate = placebo.bounce_rate
        results.append(
            LevelTypeResult(
                symbol=symbol,
                level_type=level_type,
                real=real,
                placebo=placebo,
                placebo_rates=rates,
                bounce_rate=rate,
                bounce_rate_ci_95=wilson_interval(real.bounces, real.decided) if real.decided else None,
                placebo_bounce_rate=placebo_rate,
                edge_pp=(rate - placebo_rate) * 100 if rate is not None and placebo_rate is not None else None,
                p_value=p_value,
            )
        )

    testable = [result for result in results if result.p_value is not None]
    for result, q_value in zip(testable, benjamini_hochberg([result.p_value for result in testable])):
        result.q_value = q_value
    for result in results:
        if result.real.decided < min_decided:
            result.verdict = f"muestra insuficiente ({result.real.decided} < {min_decided} toques resueltos)"
        elif result.q_value is not None and result.q_value <= 0.05:
            result.verdict = (
                "el nivel FRENA más que el azar" if (result.edge_pp or 0) > 0
                else "el nivel se ROMPE más que el azar"
            )
        else:
            result.verdict = "sin diferencia frente a niveles placebo"
    return StudyReport(params=params, results=results)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_bars(
    duckdb_path: Path, symbols: Sequence[str] = ("ES", "NQ"), bar_seconds: int = 60
) -> dict[str, BarArrays]:
    out: dict[str, BarArrays] = {}
    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        tables = {row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if "atas_bars" not in tables:
            return out
        for symbol in symbols:
            rows = connection.execute(
                "SELECT epoch(bar_timestamp), high, low, close, volume FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
                [symbol, bar_seconds],
            ).fetchall()
            if rows:
                array = np.array(rows, dtype=float)
                out[symbol] = BarArrays(times=array[:, 0], high=array[:, 1], low=array[:, 2], close=array[:, 3])
    return out


def session_start(moment: datetime) -> datetime:
    """CME Globex session start (18:00 New York) that contains ``moment``."""
    local = moment.astimezone(NEW_YORK)
    start = local.replace(hour=18, minute=0, second=0, microsecond=0)
    if local.hour < 18:
        start -= timedelta(days=1)
    return start


def auction_levels(
    duckdb_path: Path, symbol: str, tick: float = 0.25, bar_seconds: int = 60
) -> list[LevelPoint]:
    """Prior-session high, low, POC, VAH and VAL (70%), known at the next session open.

    Volume at price is approximated by spreading each bar's volume evenly
    over the ticks of its range (no historical footprint is stored).
    """
    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT bar_timestamp, high, low, volume FROM atas_bars "
            "WHERE symbol = ? AND bar_interval_seconds = ? ORDER BY bar_timestamp",
            [symbol, bar_seconds],
        ).fetchall()
    min_bars = int(600 * 60 / bar_seconds)  # ~10 hours of trading: skip partial sessions
    sessions: dict[datetime, list[tuple]] = defaultdict(list)
    for timestamp, high, low, volume in rows:
        moment = timestamp.replace(tzinfo=timezone.utc)
        sessions[session_start(moment)].append((high, low, volume or 0.0))

    points: list[LevelPoint] = []
    for start, bars in sorted(sessions.items()):
        if len(bars) < min_bars:  # holiday / partial session: no reliable profile
            continue
        profile: dict[float, float] = defaultdict(float)
        for high, low, volume in bars:
            ticks = max(int(round((high - low) / tick)) + 1, 1)
            share = volume / ticks
            for k in range(ticks):
                profile[round(low + k * tick, 2)] += share
        prices = sorted(profile)
        poc = max(prices, key=lambda price: profile[price])
        total = sum(profile.values())
        lo = hi = prices.index(poc)
        covered = profile[poc]
        while covered < 0.7 * total and (lo > 0 or hi < len(prices) - 1):
            up = profile[prices[hi + 1]] if hi < len(prices) - 1 else -1
            down = profile[prices[lo - 1]] if lo > 0 else -1
            if up >= down:
                hi += 1
                covered += up
            else:
                lo -= 1
                covered += down
        next_open = (start + timedelta(days=1)).astimezone(timezone.utc)
        for level_type, price in (
            ("prior_high", max(bar[0] for bar in bars)),
            ("prior_low", min(bar[1] for bar in bars)),
            ("prior_poc", poc),
            ("prior_vah", prices[hi]),
            ("prior_val", prices[lo]),
        ):
            points.append(LevelPoint(symbol, level_type, next_open, float(price), "atas_bars"))
    return points


def gex_levels_from_recorder(path: Optional[Path] = None) -> list[LevelPoint]:
    """Gamma flip and walls computed live from the ATAS option chain."""
    from app.quant.atas_live import live_db_path

    target = path or live_db_path()
    if not Path(target).exists():
        return []
    with duckdb.connect(str(target), read_only=True) as connection:
        tables = {row[0] for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        if "atas_gex_levels" not in tables:
            return []
        rows = connection.execute(
            "SELECT symbol, market_time, gamma_flip, call_wall, put_wall, call_wall_oi, put_wall_oi, max_pain "
            "FROM atas_gex_levels ORDER BY market_time"
        ).fetchall()
    points = []
    names = ("gamma_flip", "call_wall", "put_wall", "call_wall_oi", "put_wall_oi", "max_pain")
    for symbol, market_time, *values in rows:
        # Available once the bar it was computed on has closed.
        available = market_time.replace(tzinfo=timezone.utc) + timedelta(minutes=1)
        for name, value in zip(names, values):
            if value is not None:
                points.append(LevelPoint(symbol, f"gex_{name}", available, float(value), "atas_live"))
    return points


def validate_level_source(
    duckdb_path: Path, symbol: str, spots: Sequence[tuple[datetime, float]], max_basis_sd_pct: float = 0.15
) -> tuple[bool, str]:
    """Reject a level feed whose spot does not track the traded future.

    A genuine index/future basis moves only a few points intraday; if the
    feed's spot drifts by hundreds of points against the future, its levels
    live in another price space and any study on them is meaningless.
    """
    if len(spots) < 20:
        return False, "muy pocas observaciones para validar"
    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        basis = []
        for moment, spot in spots:
            row = connection.execute(
                "SELECT close FROM atas_bars WHERE symbol = ? AND bar_timestamp = ?",
                [symbol, moment.astimezone(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)],
            ).fetchall()
            if row:
                basis.append(row[0][0] - spot)
    if len(basis) < 20:
        return False, "el feed no se solapa con las velas de ATAS"
    sd_pct = float(np.std(basis)) / float(np.mean([spot for _, spot in spots])) * 100
    if sd_pct > max_basis_sd_pct:
        return False, (
            f"su spot no sigue al futuro de ATAS (dispersión de la base {sd_pct:.2f}% del precio, "
            f"máximo admitido {max_basis_sd_pct}%): niveles en otra escala, se descartan"
        )
    return True, f"base estable ({sd_pct:.3f}% del precio)"


def legacy_gex_snapshots(duckdb_path: Path) -> tuple[list[LevelPoint], dict[str, str]]:
    """Imported gex_snapshots, only for units whose spot passes validation."""
    points: list[LevelPoint] = []
    verdicts: dict[str, str] = {}
    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT UPPER(unit), timestamp, received_at, spot, call_wall, put_wall, gamma_flip "
            "FROM gex_snapshots ORDER BY timestamp"
        ).fetchall()
    by_unit: dict[str, list[tuple]] = defaultdict(list)
    for row in rows:
        by_unit[row[0]].append(row)
    for unit, unit_rows in by_unit.items():
        spots = [(row[1].replace(tzinfo=timezone.utc), row[3]) for row in unit_rows if row[3]]
        ok, reason = validate_level_source(duckdb_path, unit, spots)
        verdicts[f"gex_snapshots:{unit}"] = ("aceptado: " if ok else "rechazado: ") + reason
        if not ok:
            continue
        for _, timestamp, received_at, _, call_wall, put_wall, flip in unit_rows:
            available = max(timestamp, received_at).replace(tzinfo=timezone.utc)
            for name, value in (("call_wall", call_wall), ("put_wall", put_wall), ("gamma_flip", flip)):
                if value:
                    points.append(LevelPoint(unit, f"gex_{name}", available, float(value), "gex_snapshots"))
    return points, verdicts


def run_default_study(
    duckdb_path: Optional[Path] = None, params: StudyParams = StudyParams(), bar_seconds: int = 60
) -> StudyReport:
    path = duckdb_path or db.DUCKDB_PATH
    bars = load_bars(path, bar_seconds=bar_seconds)
    levels: list[LevelPoint] = []
    sources: dict[str, str] = {}
    for symbol, arrays in bars.items():
        auction = auction_levels(path, symbol, bar_seconds=bar_seconds)
        levels.extend(auction)
        first = datetime.fromtimestamp(arrays.times[0], timezone.utc).date()
        last = datetime.fromtimestamp(arrays.times[-1], timezone.utc).date()
        sources[f"subasta:{symbol}"] = (
            f"{len(auction)} niveles de sesiones previas · velas de {bar_seconds // 60} min {first} → {last}"
        )
    recorder = gex_levels_from_recorder()
    levels.extend(recorder)
    sources["gex_atas_en_vivo"] = f"{len(recorder)} niveles grabados"
    try:
        legacy, verdicts = legacy_gex_snapshots(path)
        levels.extend(legacy)
        sources.update(verdicts)
    except duckdb.Error:
        pass
    report = run_study(bars, levels, params)
    report.sources = sources
    if not bars:
        report.warnings.append("No hay velas de 1 min de ATAS: ejecuta scripts/import_atas_history.")
    if not recorder:
        report.warnings.append(
            "Aún no hay niveles GEX grabados desde ATAS: el grabador empieza a llenarlos con el mercado abierto."
        )
    return report
