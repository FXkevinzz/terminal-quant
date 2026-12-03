"""H10 (gamma regime vs the day's range) and H11 (confluence zones vs single levels).

Both are preregistered in docs/research/hypotheses.yaml; the rules below are
the registered ones and must not be tuned after looking at the results.

* H10 is forward-only: GEX exists only since the session recorder started.
  Until each group has ``H10_MIN_DAYS`` days it only describes.
* H11 uses the 15-min history (Aug-2024 on), with the families that have
  history (volume and structure). Development < 2026-06-01; the reserve is
  opened only for a cell that passes development.
"""

from __future__ import annotations

import time as clock
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, time, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

from app.quant.auction import DEVELOPMENT_END, HOLDOUT_END, NEW_YORK, Bar, build_auction
from app.quant.entry_framework import ZONE_TOLERANCE, Level, build_zones
from app.quant.level_reactions import PLACEBO_OFFSETS_PCT, BarArrays, Outcomes, StudyParams, evaluate_levels
from app.quant.stats import benjamini_hochberg, wilson_interval

RTH_OPEN, RTH_CLOSE, IB_END = time(9, 30), time(16, 0), time(10, 30)

# --------------------------------------------------------------------------
# H10: gamma regime vs realised range and trend
# --------------------------------------------------------------------------

H10_MIN_DAYS = 20


@dataclass
class RegimeDay:
    symbol: str
    day: date
    regime: str
    confidence: Optional[str]
    expected_move: float
    range_ratio: float
    trend: float


@dataclass
class H10Cell:
    symbol: str
    metric: str
    positive_days: int
    negative_days: int
    positive_median: Optional[float]
    negative_median: Optional[float]
    p_value: Optional[float] = None
    q_value: Optional[float] = None
    verdict: str = ""


@dataclass
class H10Report:
    days: list[RegimeDay]
    cells: list[H10Cell]
    first_day: Optional[str]
    last_day: Optional[str]
    notes: list[str] = field(default_factory=list)


def first_snapshots(rows: Sequence[tuple]) -> dict[tuple[str, date], tuple[str, Optional[str], float]]:
    """(symbol, day) -> (regime, confidence, expected move) of the first snapshot 09:30-10:00 NY."""
    out: dict[tuple[str, date], tuple[str, Optional[str], float]] = {}
    for symbol, market_time, regime, confidence, move in sorted(rows, key=lambda r: r[1]):
        ny = market_time.replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
        if not (RTH_OPEN <= ny.time() < time(10, 0)) or not regime or not move or move <= 0:
            continue
        out.setdefault((symbol, ny.date()), (regime, confidence, float(move)))
    return out


def regime_days(snapshots: dict[tuple[str, date], tuple[str, Optional[str], float]],
                sessions: dict[str, dict[date, Sequence[Bar]]]) -> list[RegimeDay]:
    days = []
    for (symbol, day), (regime, confidence, move) in sorted(snapshots.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        bars = (sessions.get(symbol) or {}).get(day)
        if not bars or len(bars) < 300:  # partial session: skip
            continue
        high, low = max(b.high for b in bars), min(b.low for b in bars)
        if high <= low:
            continue
        days.append(RegimeDay(symbol, day, regime, confidence, move,
                              round((high - low) / (2 * move), 3), round(abs(bars[-1].close - bars[0].open) / (high - low), 3)))
    return days


def evaluate_h10(days: Sequence[RegimeDay]) -> H10Report:
    cells: list[H10Cell] = []
    for symbol in ("ES", "NQ"):
        mine = [d for d in days if d.symbol == symbol]
        for metric in ("range_ratio", "trend"):
            pos = [getattr(d, metric) for d in mine if d.regime == "positive"]
            neg = [getattr(d, metric) for d in mine if d.regime == "negative"]
            cell = H10Cell(symbol, metric, len(pos), len(neg),
                           float(np.median(pos)) if pos else None, float(np.median(neg)) if neg else None)
            if len(pos) >= H10_MIN_DAYS and len(neg) >= H10_MIN_DAYS:
                cell.p_value = float(mannwhitneyu(pos, neg, alternative="less").pvalue)
            cells.append(cell)
    tested = [c for c in cells if c.p_value is not None]
    for cell, q in zip(tested, benjamini_hochberg([c.p_value for c in tested]) if tested else []):
        cell.q_value = q
    for cell in cells:
        if cell.p_value is None:
            cell.verdict = (f"acumulando: {cell.positive_days}/{H10_MIN_DAYS} días gamma + · "
                            f"{cell.negative_days}/{H10_MIN_DAYS} días gamma −")
        elif cell.q_value is not None and cell.q_value < 0.05:
            cell.verdict = "APRUEBA: con gamma positiva el día se mueve menos / es menos tendencial"
        else:
            cell.verdict = "no aprueba: el régimen no separa los días"
    report = H10Report(list(days), cells, days[0].day.isoformat() if days else None,
                       days[-1].day.isoformat() if days else None)
    if not days:
        report.notes.append("Todavía no hay días con GEX grabado al abrir y velas completas de la sesión.")
    return report


def _read_gex_rows(path: Path, attempts: int = 5) -> list[tuple]:
    import duckdb

    if not path.exists():
        return []
    for attempt in range(attempts):
        try:
            with duckdb.connect(str(path), read_only=True) as connection:
                return connection.execute(
                    "SELECT symbol, market_time, regime, regime_confidence, expected_move_session "
                    "FROM atas_gex_levels WHERE expected_move_session IS NOT NULL").fetchall()
        except duckdb.IOException:  # the recorder is writing: retry in a moment
            if attempt == attempts - 1:
                raise
            clock.sleep(2)
    return []


def _minute_sessions(db_path: Path, symbols: Sequence[str] = ("ES", "NQ")) -> dict[str, dict[date, list[Bar]]]:
    import duckdb

    out: dict[str, dict[date, list[Bar]]] = {}
    with duckdb.connect(str(db_path), read_only=True) as connection:
        for symbol in symbols:
            rows = connection.execute(
                "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = 60 ORDER BY bar_timestamp", [symbol]).fetchall()
            sessions: dict[date, list[Bar]] = defaultdict(list)
            for ts, o, h, low, c, v in rows:
                ny = ts.replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
                if RTH_OPEN <= ny.time() < RTH_CLOSE:
                    sessions[ny.date()].append(Bar(ny, o, h, low, c, v or 0.0))
            out[symbol] = dict(sessions)
    return out


def run_h10(db_path: Optional[Path] = None, live_path: Optional[Path] = None) -> H10Report:
    from app.quant.atas_live import live_db_path
    from app.storage.db import DUCKDB_PATH

    try:
        rows = _read_gex_rows(live_path or live_db_path())
    except Exception as exc:
        report = evaluate_h10([])
        report.notes = [f"No se pudo leer el GEX grabado ({type(exc).__name__}): reintenta en un minuto."]
        return report
    return evaluate_h10(regime_days(first_snapshots(rows), _minute_sessions(db_path or DUCKDB_PATH)))


# --------------------------------------------------------------------------
# H11: confluence zones vs single-family zones (with placebo)
# --------------------------------------------------------------------------

H11_PARAMS = StudyParams(tol_pct=0.02, target_pct=0.10, horizon_bars=8, cooldown_bars=4)
H11_MIN_DECIDED = 30


@dataclass
class H11Cell:
    symbol: str
    comparison: str  # "2 familias vs placebo" | "2 familias vs 1 familia"
    zones2: Outcomes
    reference: Outcomes
    rate2: Optional[float]
    rate_reference: Optional[float]
    ci2: Optional[tuple[float, float]]
    p_value: Optional[float] = None
    q_value: Optional[float] = None
    passed: bool = False
    holdout_rate2: Optional[float] = None
    holdout_rate_reference: Optional[float] = None
    holdout_p: Optional[float] = None
    holdout_passed: Optional[bool] = None
    verdict: str = ""


@dataclass
class H11Report:
    cells: list[H11Cell]
    sessions: dict[str, int]
    by_score: dict[str, dict[str, Any]]  # symbol -> {"1": rate, "2": rate, placebo...} (development)
    notes: list[str] = field(default_factory=list)


@dataclass
class _Tally:
    real: dict[int, Outcomes] = field(default_factory=lambda: defaultdict(Outcomes))
    placebo: dict[int, Outcomes] = field(default_factory=lambda: defaultdict(Outcomes))


def session_levels(prior: Any, overnight: Sequence[Bar], rth: Sequence[Bar]) -> tuple[list[Level], list[Level]]:
    """(levels known at the open, IB levels known from 10:30)."""
    at_open = [Level(prior.high, "estructura", "Máx. ayer"), Level(prior.low, "estructura", "Mín. ayer"),
               Level(prior.poc, "volumen", "POC ayer"), Level(prior.vah, "volumen", "VAH ayer"),
               Level(prior.val, "volumen", "VAL ayer")]
    if overnight:
        at_open += [Level(max(b.high for b in overnight), "estructura", "Máx. noche"),
                    Level(min(b.low for b in overnight), "estructura", "Mín. noche")]
    ib = [b for b in rth if b.start.time() < IB_END]
    ib_levels = [Level(max(b.high for b in ib), "estructura", "IB alto"),
                 Level(min(b.low for b in ib), "estructura", "IB bajo")] if ib else []
    return at_open, ib_levels


def zone_paths(rth: Sequence[Bar], at_open: Sequence[Level], ib_levels: Sequence[Level],
               tolerance: float) -> list[tuple[int, np.ndarray]]:
    """(score, per-bar zone mid with NaN where the zone does not exist yet) for every zone of the day."""
    n = len(rth)
    split = next((i for i, b in enumerate(rth) if b.start.time() >= IB_END), n)
    paths: dict[tuple[float, int], np.ndarray] = {}
    for start, levels in ((0, list(at_open)), (split, list(at_open) + list(ib_levels))):
        if start >= n:
            continue
        for zone in build_zones(levels, tolerance):
            key = (round(zone.mid, 2), min(zone.score, 2))
            path = paths.setdefault(key, np.full(n, np.nan))
            path[start:] = zone.mid
        if start == split:  # zones of the morning that changed after the IB end at 10:30
            for key, path in paths.items():
                if not any(round(z.mid, 2) == key[0] and min(z.score, 2) == key[1]
                           for z in build_zones(levels, tolerance)):
                    path[split:] = np.nan
    return [(score, path) for (mid, score), path in paths.items()]


def _arrays(bars: Sequence[Bar]) -> BarArrays:
    return BarArrays(times=np.array([b.start.timestamp() for b in bars]), high=np.array([b.high for b in bars]),
                     low=np.array([b.low for b in bars]), close=np.array([b.close for b in bars]))


def tally_sessions(symbol: str, rth_sessions: dict[date, list[Bar]], overnight: dict[date, list[Bar]],
                   days: Sequence[date], params: StudyParams = H11_PARAMS) -> _Tally:
    tally = _Tally()
    ordered = sorted(rth_sessions)
    for prev, day in zip(ordered, ordered[1:]):
        if day not in days:
            continue
        prior = build_auction(prev, rth_sessions[prev])
        rth = rth_sessions[day]
        if prior is None or len(rth) < 20:
            continue
        at_open, ib_levels = session_levels(prior, overnight.get(day, []), rth)
        arrays = _arrays(rth)
        for score, path in zone_paths(rth, at_open, ib_levels, ZONE_TOLERANCE[symbol]):
            tally.real[score].add(evaluate_levels(arrays, path, params))
            for offset in PLACEBO_OFFSETS_PCT:
                tally.placebo[score].add(evaluate_levels(arrays, path * (1 + offset / 100), params))
    return tally


def _fisher_greater(a: Outcomes, b: Outcomes) -> Optional[float]:
    if not a.decided or not b.decided:
        return None
    return float(fisher_exact([[a.bounces, a.breaks], [b.bounces, b.breaks]], alternative="greater")[1])


def evaluate_h11(data: dict[str, tuple[dict[date, list[Bar]], dict[date, list[Bar]]]]) -> H11Report:
    cells: list[H11Cell] = []
    by_score: dict[str, dict[str, Any]] = {}
    sessions: dict[str, int] = {}
    holdout_tallies: dict[str, Any] = {}
    for symbol, (rth, overnight) in data.items():
        dev_days = [d for d in rth if d < DEVELOPMENT_END]
        hold_days = [d for d in rth if DEVELOPMENT_END <= d < HOLDOUT_END]
        sessions[symbol] = len(dev_days)
        dev = tally_sessions(symbol, rth, overnight, set(dev_days))
        holdout_tallies[symbol] = (rth, overnight, set(hold_days))
        by_score[symbol] = {
            f"{score} familia(s)": {"toques": dev.real[score].touches, "resueltos": dev.real[score].decided,
                                    "rebote": dev.real[score].bounce_rate, "placebo": dev.placebo[score].bounce_rate}
            for score in (1, 2)
        }
        for comparison, reference in (("2 familias vs placebo", dev.placebo[2]), ("2 familias vs 1 familia", dev.real[1])):
            cells.append(H11Cell(symbol, comparison, dev.real[2], reference, dev.real[2].bounce_rate,
                                 reference.bounce_rate,
                                 wilson_interval(dev.real[2].bounces, dev.real[2].decided) if dev.real[2].decided else None,
                                 _fisher_greater(dev.real[2], reference)))
    tested = [c for c in cells if c.p_value is not None]
    for cell, q in zip(tested, benjamini_hochberg([c.p_value for c in tested]) if tested else []):
        cell.q_value = q
    for cell in cells:
        cell.passed = bool(cell.zones2.decided >= H11_MIN_DECIDED and cell.q_value is not None and cell.q_value < 0.05
                           and (cell.rate2 or 0) > (cell.rate_reference or 0))
        if cell.passed:  # the reserve is opened only now, for this cell
            rth, overnight, hold_days = holdout_tallies[cell.symbol]
            hold = tally_sessions(cell.symbol, rth, overnight, hold_days)
            ref = hold.placebo[2] if "placebo" in cell.comparison else hold.real[1]
            cell.holdout_rate2, cell.holdout_rate_reference = hold.real[2].bounce_rate, ref.bounce_rate
            cell.holdout_p = _fisher_greater(hold.real[2], ref)
            cell.holdout_passed = bool(cell.holdout_p is not None and cell.holdout_p < 0.10)
        if cell.zones2.decided < H11_MIN_DECIDED:
            cell.verdict = f"muestra insuficiente ({cell.zones2.decided} < {H11_MIN_DECIDED} toques resueltos)"
        elif not cell.passed:
            cell.verdict = "no aprueba: la coincidencia no frena más"
        elif cell.holdout_passed:
            cell.verdict = "APRUEBA en desarrollo y en reserva"
        else:
            cell.verdict = "aprueba en desarrollo pero NO repite en reserva"
    report = H11Report(cells, sessions, by_score)
    if not data:
        report.notes.append("Sin velas de 15 min en la base de datos.")
    return report


def _split_sessions(rows: Sequence[tuple]) -> tuple[dict[date, list[Bar]], dict[date, list[Bar]]]:
    """RTH bars by day and overnight bars (18:00 previous day .. 09:30) by the day they lead into."""
    rth: dict[date, list[Bar]] = defaultdict(list)
    overnight: dict[date, list[Bar]] = defaultdict(list)
    for ts, o, h, low, c, v in rows:
        ny = ts.replace(tzinfo=timezone.utc).astimezone(NEW_YORK)
        bar = Bar(ny, o, h, low, c, v or 0.0)
        if ny.weekday() < 5 and RTH_OPEN <= ny.time() < RTH_CLOSE:
            rth[ny.date()].append(bar)
        elif ny.time() >= time(18, 0):
            overnight[(ny + timedelta(days=1)).date()].append(bar)
        elif ny.time() < RTH_OPEN:
            overnight[ny.date()].append(bar)
    return dict(rth), dict(overnight)


def run_h11(db_path: Optional[Path] = None) -> H11Report:
    import duckdb

    from app.storage.db import DUCKDB_PATH

    data = {}
    with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
        for symbol in ("ES", "NQ"):
            rows = connection.execute(
                "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = 900 ORDER BY bar_timestamp", [symbol]).fetchall()
            if rows:
                rth, overnight = _split_sessions(rows)
                data[symbol] = ({d: b for d, b in rth.items() if len(b) >= 20}, overnight)
    return evaluate_h11(data)


def to_dict(report: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(report)



# --------------------------------------------------------------------------
# H12: public daily context (SPX GEX, VIX curve) vs the session's range and trend
# --------------------------------------------------------------------------

H12_MIN_DAYS = 60
H12_CELLS = (  # (predictor, metric, the top tercile is expected to be ...)
    ("gex", "range_ratio", "less"),
    ("gex", "trend", "less"),
    ("term", "range_ratio", "greater"),
)
PREDICTOR_LABEL = {"gex": "GEX de SPX", "term": "curva VIX9D / VIX"}


@dataclass
class ContextDay:
    symbol: str
    day: date
    gex: Optional[float]
    term: Optional[float]
    range_ratio: float
    trend: float


@dataclass
class H12Cell:
    symbol: str
    predictor: str
    metric: str
    expected: str
    cuts: tuple[float, float]
    low_days: int
    high_days: int
    low_median: Optional[float]
    high_median: Optional[float]
    p_value: Optional[float] = None
    q_value: Optional[float] = None
    passed: bool = False
    holdout_low_median: Optional[float] = None
    holdout_high_median: Optional[float] = None
    holdout_p: Optional[float] = None
    holdout_passed: Optional[bool] = None
    verdict: str = ""


@dataclass
class H12Report:
    cells: list[H12Cell]
    days: dict[str, int]
    first_day: Optional[str]
    last_day: Optional[str]
    notes: list[str] = field(default_factory=list)


def context_days(symbol: str, sessions: dict[date, Sequence[Bar]],
                 context: dict[date, dict[str, Optional[float]]]) -> list[ContextDay]:
    """One row per session with the context of the last close BEFORE it (no look-ahead)."""
    import bisect
    import math

    known = sorted(context)
    out = []
    for day in sorted(sessions):
        bars = sessions[day]
        position = bisect.bisect_left(known, day) - 1
        if position < 0 or len(bars) < 20:
            continue
        ctx = context[known[position]]
        vix = ctx.get("vix")
        high, low = max(b.high for b in bars), min(b.low for b in bars)
        if not vix or high <= low:
            continue
        implied = bars[0].open * vix / 100 / math.sqrt(252)
        term = ctx["vix9d"] / vix if ctx.get("vix9d") else None
        out.append(ContextDay(symbol, day, ctx.get("gex"), term, round((high - low) / implied, 4),
                              round(abs(bars[-1].close - bars[0].open) / (high - low), 4)))
    return out


def _terciles(values: Sequence[float]) -> tuple[float, float]:
    low, high = np.quantile(np.array(values, dtype=float), [1 / 3, 2 / 3])
    return float(low), float(high)


def _groups(days: Sequence[ContextDay], predictor: str, metric: str, cuts: tuple[float, float]):
    low = [getattr(d, metric) for d in days if getattr(d, predictor) is not None and getattr(d, predictor) <= cuts[0]]
    high = [getattr(d, metric) for d in days if getattr(d, predictor) is not None and getattr(d, predictor) >= cuts[1]]
    return low, high


def evaluate_h12(days_by_symbol: dict[str, list[ContextDay]]) -> H12Report:
    cells: list[H12Cell] = []
    held: dict[int, list[ContextDay]] = {}
    for symbol, days in days_by_symbol.items():
        dev = [d for d in days if d.day < DEVELOPMENT_END]
        hold = [d for d in days if DEVELOPMENT_END <= d.day < HOLDOUT_END]
        for predictor, metric, expected in H12_CELLS:
            values = [getattr(d, predictor) for d in dev if getattr(d, predictor) is not None]
            if len(values) < 3 * H12_MIN_DAYS:
                cells.append(H12Cell(symbol, predictor, metric, expected, (float("nan"), float("nan")),
                                     0, 0, None, None, verdict=f"muestra insuficiente ({len(values)} días)"))
                continue
            cuts = _terciles(values)
            low, high = _groups(dev, predictor, metric, cuts)
            cell = H12Cell(symbol, predictor, metric, expected, cuts, len(low), len(high),
                           float(np.median(low)), float(np.median(high)))
            cell.p_value = float(mannwhitneyu(high, low, alternative=expected).pvalue)
            held[len(cells)] = hold
            cells.append(cell)
    tested = [c for c in cells if c.p_value is not None]
    for cell, q in zip(tested, benjamini_hochberg([c.p_value for c in tested]) if tested else []):
        cell.q_value = q
    for index, cell in enumerate(cells):
        if cell.p_value is None:
            continue
        cell.passed = bool(cell.q_value < 0.05 and min(cell.low_days, cell.high_days) >= H12_MIN_DAYS)
        if cell.passed:  # the reserve is opened only for passing cells, with the development cuts
            low, high = _groups(held[index], cell.predictor, cell.metric, cell.cuts)
            if low and high:
                cell.holdout_low_median, cell.holdout_high_median = float(np.median(low)), float(np.median(high))
                cell.holdout_p = float(mannwhitneyu(high, low, alternative=cell.expected).pvalue)
                cell.holdout_passed = cell.holdout_p < 0.10
            else:
                cell.holdout_passed = False
        if not cell.passed:
            cell.verdict = "no aprueba"
        elif cell.holdout_passed:
            cell.verdict = "APRUEBA en desarrollo y en reserva"
        else:
            cell.verdict = "aprueba en desarrollo pero NO repite en reserva"
    all_days = [d for days in days_by_symbol.values() for d in days]
    report = H12Report(cells, {s: len(v) for s, v in days_by_symbol.items()},
                       min(d.day for d in all_days).isoformat() if all_days else None,
                       max(d.day for d in all_days).isoformat() if all_days else None)
    if not all_days:
        report.notes.append("Sin contexto diario: ejecuta python -m scripts.import_daily_context.")
    return report


def h12_days(db_path: Optional[Path] = None, context_path: Optional[Path] = None) -> dict[str, list[ContextDay]]:
    import duckdb

    from app.ingest.daily_context import load_context
    from app.storage.db import DUCKDB_PATH

    context = load_context(context_path)
    days: dict[str, list[ContextDay]] = {}
    with duckdb.connect(str(db_path or DUCKDB_PATH), read_only=True) as connection:
        for symbol in ("ES", "NQ"):
            rows = connection.execute(
                "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars "
                "WHERE symbol = ? AND bar_interval_seconds = 900 ORDER BY bar_timestamp", [symbol]).fetchall()
            rth, _ = _split_sessions(rows)
            days[symbol] = context_days(symbol, rth, context)
    return days


def run_h12(db_path: Optional[Path] = None, context_path: Optional[Path] = None) -> H12Report:
    return evaluate_h12(h12_days(db_path, context_path))


GEX_WORDS = ("bajo", "medio", "alto")
TERM_WORDS = ("curva normal", "curva plana", "curva invertida")


def _tercile(value: float, cuts: tuple[float, float]) -> int:
    return 0 if value <= cuts[0] else 2 if value >= cuts[1] else 1


def public_outlook(symbol: str, price: Optional[float], context: dict[date, dict[str, Optional[float]]],
                   today: date, report: H12Report, days: Sequence[ContextDay]) -> Optional[str]:
    """One pre-market line: last close's VIX curve and SPX GEX, and the typical range of similar days.

    Only predictors whose H12 range cell passed development AND reserve condition the
    estimate; otherwise it is the plain median of all development days.
    """
    import math

    known = [d for d in sorted(context) if d < today]
    if not known or not price:
        return None
    ctx = context[known[-1]]
    vix = ctx.get("vix")
    if not vix:
        return None
    term = ctx["vix9d"] / vix if ctx.get("vix9d") else None
    implied = price * vix / 100 / math.sqrt(252)
    cells = {c.predictor: c for c in report.cells if c.symbol == symbol and c.metric == "range_ratio"}
    dev = [d for d in days if d.day < DEVELOPMENT_END]
    words = []
    similar = dev
    for predictor, value, names in (("gex", ctx.get("gex"), GEX_WORDS), ("term", term, TERM_WORDS)):
        cell = cells.get(predictor)
        if value is None or cell is None or cell.p_value is None:
            continue
        group = _tercile(value, cell.cuts)
        words.append(f"GEX SPX {names[group]}" if predictor == "gex"
                     else f"{names[group]} (VIX9D/VIX {value:.2f})".replace(".", ","))
        if cell.holdout_passed:
            narrowed = [d for d in similar if getattr(d, predictor) is not None
                        and _tercile(getattr(d, predictor), cell.cuts) == group]
            if len(narrowed) >= 20:
                similar = narrowed
    if not similar:
        return None
    ratio = float(np.median([d.range_ratio for d in similar]))
    return (f"📊 VIX {vix:.1f}".replace(".", ",") + (" · " + " · ".join(words) if words else "")
            + f" → rango típico del día (máx − mín) ≈ {ratio * implied:.0f} pts (movimiento del VIX ≈ {implied:.0f}; "
            f"mediana de {len(similar)} días parecidos, H12)")
