"""What the market did on a day, against what was expected that morning.

For ES/NQ and a New York day, from 1-minute bars:
* auction: open vs the prior day's value area, initial balance and its
  extensions, day type (trend / normal / neutral / rotation), VWAP behaviour;
* ranges: overnight and regular session, against the HAR forecast fitted on
  the sessions before that day and against the options' expected move
  recorded before the open;
* levels: whether the prior value area, the prior high/low and the options
  levels known before the open were touched, from which side, and whether
  price held or went through 30 minutes later.

Everything that "was expected" uses only data available before 09:30 NY.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb
import numpy as np

from app.quant.auction import NEW_YORK, Bar, build_auction, open_type
from app.quant.vwap_hvn import all_minute_bars, session_vwap

RTH_OPEN, RTH_CLOSE, IB_END = time(9, 30), time(16, 0), time(10, 30)


@dataclass
class LevelOutcome:
    name: str
    price: float
    touched_at: Optional[str]
    came_from: Optional[str]
    after_30m: Optional[float]
    verdict: str


@dataclass
class Recap:
    symbol: str
    day: str
    prior_day: Optional[str]
    open: float
    high: float
    low: float
    close: float
    change: Optional[float]
    change_pct: Optional[float]
    overnight_high: Optional[float]
    overnight_low: Optional[float]
    open_type: Optional[str]
    ib_high: float
    ib_low: float
    ib_extension_up: float
    ib_extension_down: float
    day_type: str
    vwap_close: float
    close_vs_vwap: float
    share_above_vwap: float
    rth_range: float
    expected_range_har: Optional[float]
    expected_move_options: Optional[float]
    gamma_regime: Optional[str]
    gamma_confidence: Optional[str]
    gamma_taken_at: Optional[str] = None
    levels: list[LevelOutcome] = field(default_factory=list)
    signals: list[dict[str, Any]] = field(default_factory=list)
    takeaways: list[str] = field(default_factory=list)


def _rth(bars: Sequence[Bar], day: date) -> list[Bar]:
    return [b for b in bars if b.start.date() == day and RTH_OPEN <= b.start.time() < RTH_CLOSE]


def classify_day(rng: float, ib: float, ext_up: float, ext_down: float, close_pos: float) -> str:
    """close_pos: 0 = closed at the low, 1 = at the high."""
    if ib <= 0:
        return "sin datos"
    if ext_up > 0 and ext_down > 0:
        return "día neutral (rompió el IB por ambos lados)"
    if rng >= 2 * ib and (close_pos >= 0.8 or close_pos <= 0.2):
        return f"día de tendencia {'alcista' if close_pos >= 0.8 else 'bajista'}"
    if rng <= 1.25 * ib:
        return "día de rotación (sin extensión del IB)"
    return f"día normal con extensión {'alcista' if ext_up > ext_down else 'bajista'}"


def level_outcome(name: str, price: float, rth: Sequence[Bar]) -> LevelOutcome:
    for i, bar in enumerate(rth):
        if bar.low <= price <= bar.high:
            came = "arriba" if (rth[i - 1].close if i else bar.open) > price else "abajo"
            j = min(i + 30, len(rth) - 1)
            after = rth[j].close - price
            held = after > 0 if came == "arriba" else after < 0
            verdict = ("aguantó (rebotó)" if held else "lo atravesó") if j > i else "tocado al final"
            return LevelOutcome(name, round(price, 2), bar.start.strftime("%H:%M"), came, round(after, 2), verdict)
    return LevelOutcome(name, round(price, 2), None, None, None, "no se tocó")


def build_recap(symbol: str, day: date, bars: Sequence[Bar], *, har_sigma: Optional[float] = None,
                gex: Optional[Mapping[str, Any]] = None, signals: Sequence[Mapping[str, Any]] = ()) -> Optional[Recap]:
    rth = _rth(bars, day)
    if len(rth) < 60:
        return None
    prior_days = sorted({b.start.date() for b in bars if b.start.date() < day and b.start.weekday() < 5
                         and RTH_OPEN <= b.start.time() < RTH_CLOSE})
    prior = build_auction(prior_days[-1], _rth(bars, prior_days[-1])) if prior_days else None
    overnight_start = datetime.combine(day - timedelta(days=1), time(18, 0), tzinfo=NEW_YORK)
    overnight = [b for b in bars if overnight_start <= b.start < datetime.combine(day, RTH_OPEN, tzinfo=NEW_YORK)]
    hi, lo = max(b.high for b in rth), min(b.low for b in rth)
    ib = [b for b in rth if b.start.time() < IB_END]
    ibh, ibl = max(b.high for b in ib), min(b.low for b in ib)
    ext_up, ext_down = max(0.0, hi - ibh), max(0.0, ibl - lo)
    close = rth[-1].close
    vw = session_vwap(rth)
    above = float(np.mean([b.close > v.vwap for b, v in zip(rth, vw)]))
    recap = Recap(
        symbol=symbol, day=day.isoformat(), prior_day=prior.day.isoformat() if prior else None,
        open=rth[0].open, high=hi, low=lo, close=close,
        change=round(close - prior.close, 2) if prior else None,
        change_pct=round((close / prior.close - 1) * 100, 2) if prior else None,
        overnight_high=max((b.high for b in overnight), default=None),
        overnight_low=min((b.low for b in overnight), default=None),
        open_type=open_type(rth[0].open, prior) if prior else None,
        ib_high=ibh, ib_low=ibl, ib_extension_up=round(ext_up, 2), ib_extension_down=round(ext_down, 2),
        day_type=classify_day(hi - lo, ibh - ibl, ext_up, ext_down, (close - lo) / (hi - lo) if hi > lo else 0.5),
        vwap_close=round(vw[-1].vwap, 2), close_vs_vwap=round(close - vw[-1].vwap, 2), share_above_vwap=round(above, 2),
        rth_range=round(hi - lo, 2),
        expected_range_har=round(har_sigma * math.sqrt(8 / math.pi), 1) if har_sigma else None,
        expected_move_options=round(gex["expected_move_session"], 1) if gex and gex.get("expected_move_session") else None,
        gamma_regime=gex.get("regime") if gex else None,
        gamma_confidence=gex.get("regime_confidence") if gex else None,
        gamma_taken_at=gex.get("taken_at") if gex else None,
        signals=list(signals),
    )
    levels: list[tuple[str, float]] = []
    if prior:
        levels += [("VAH de ayer", prior.vah), ("POC de ayer", prior.poc), ("VAL de ayer", prior.val),
                   ("Máximo de ayer", prior.high), ("Mínimo de ayer", prior.low)]
    if gex:
        for key, name in (("gamma_flip", "Gamma flip"), ("call_wall", "Call wall"), ("put_wall", "Put wall"),
                          ("max_pain", "Max pain")):
            if gex.get(key) is not None:
                levels.append((name, float(gex[key])))
    recap.levels = [level_outcome(name, price, rth) for name, price in levels]
    recap.takeaways = takeaways(recap)
    return recap


def takeaways(r: Recap) -> list[str]:
    out = [f"{r.day_type[:1].upper()}{r.day_type[1:]}: rango {r.rth_range:.2f} pts, cierre {r.close:,.2f}"
           + (f" ({r.change:+.2f}, {r.change_pct:+.2f} %)" if r.change is not None else "") + "."]
    if r.open_type:
        out.append(f"Abrió {r.open_type} de ayer; IB {r.ib_low:,.2f}–{r.ib_high:,.2f} "
                   f"({r.ib_high - r.ib_low:.2f} pts), extensión +{r.ib_extension_up:.2f} / -{r.ib_extension_down:.2f}.")
    out.append(f"Cerró {abs(r.close_vs_vwap):.2f} pts {'sobre' if r.close_vs_vwap >= 0 else 'bajo'} el VWAP "
               f"({r.vwap_close:,.2f}); pasó el {r.share_above_vwap * 100:.0f} % del tiempo por encima.")
    expected = []
    if r.expected_range_har:
        expected.append(f"HAR ~{r.expected_range_har:.0f} pts (sesión Globex)")
    if r.expected_move_options:
        expected.append(f"opciones ±{r.expected_move_options:.0f} (= {2 * r.expected_move_options:.0f} de ancho)")
    if expected:
        out.append(f"Rango regular {r.rth_range:.0f} pts frente a lo esperado: {'; '.join(expected)}.")
    if r.gamma_regime:
        regime = "positiva" if r.gamma_regime == "positive" else "negativa"
        out.append(f"Niveles de opciones de la última cadena antes de abrir ({r.gamma_taken_at} NY).")
        fits = ("rotación" in r.day_type or "normal" in r.day_type) if r.gamma_regime == "positive" else "tendencia" in r.day_type
        out.append(f"Gamma {regime} ({r.gamma_confidence or '—'}) antes de la apertura: el tipo de día "
                   f"{'encajó' if fits else 'no encajó'} con lo que sugiere (un día no prueba nada: H6 lo mide con 60).")
    touched = [lv for lv in r.levels if lv.touched_at]
    for lv in touched[:6]:
        out.append(f"{lv.name} {lv.price:,.2f}: tocado {lv.touched_at} desde {lv.came_from}, {lv.verdict} "
                   f"({lv.after_30m:+.2f} a los 30 min).")
    untouched = [lv.name for lv in r.levels if not lv.touched_at]
    if untouched:
        out.append("Sin tocar: " + ", ".join(untouched) + ".")
    closed = [s for s in r.signals if s.get("net_points") is not None]
    if closed:
        out.append(f"Señales del día: {len(closed)} cerradas, {sum(s['net_points'] for s in closed):+.2f} pts netos.")
    return out


def recap_text(recaps: Sequence[Recap]) -> str:
    lines = []
    for r in recaps:
        lines.append(f"📈 {r.symbol} · {r.day}")
        lines += [f"→ {t}" for t in r.takeaways]
        lines.append("")
    return "\n".join(lines).strip()


def _load_minutes(symbol: str, day: date, db_path: Path) -> list[Bar]:
    start = datetime.combine(day - timedelta(days=5), time(0, 0), tzinfo=NEW_YORK)
    end = datetime.combine(day, time(23, 59), tzinfo=NEW_YORK)
    with duckdb.connect(str(db_path), read_only=True) as connection:
        rows = connection.execute(
            "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars WHERE symbol = ? "
            "AND bar_interval_seconds = 60 AND bar_timestamp BETWEEN ? AND ? ORDER BY bar_timestamp",
            [symbol, start.astimezone(timezone.utc).replace(tzinfo=None), end.astimezone(timezone.utc).replace(tzinfo=None)],
        ).fetchall()
    return all_minute_bars(rows)


def gex_before_open(symbol: str, day: date, live_path: Optional[Path]) -> Optional[dict[str, Any]]:
    if not live_path or not Path(live_path).exists():
        return None
    cutoff = datetime.combine(day, RTH_OPEN, tzinfo=NEW_YORK).astimezone(timezone.utc).replace(tzinfo=None)
    previous_close = datetime.combine(day - timedelta(days=1), RTH_CLOSE, tzinfo=NEW_YORK)
    while previous_close.weekday() >= 5:
        previous_close -= timedelta(days=1)
    try:
        with duckdb.connect(str(live_path), read_only=True) as connection:
            row = connection.execute(
                "SELECT regime, regime_confidence, gamma_flip, call_wall, put_wall, max_pain, expected_move_session, "
                "market_time FROM atas_gex_levels WHERE symbol = ? AND market_time < ? AND market_time >= ? "
                "ORDER BY market_time DESC LIMIT 1",
                [symbol, cutoff, cutoff - timedelta(hours=40)],
            ).fetchall()
    except duckdb.Error:
        return None
    if not row:
        return None
    keys = ("regime", "regime_confidence", "gamma_flip", "call_wall", "put_wall", "max_pain", "expected_move_session")
    out = dict(zip(keys, row[0][:7]))
    taken = row[0][7].replace(tzinfo=timezone.utc)
    out["taken_at"] = taken.astimezone(NEW_YORK).strftime("%d-%m %H:%M")
    # The session expected move measures to the next 16:00 close: it only describes this day
    # if the snapshot was taken after the previous close.
    if taken < previous_close.astimezone(timezone.utc):
        out["expected_move_session"] = None
    return out


def har_sigma_before(symbol: str, day: date, db_path: Path) -> Optional[float]:
    from app.quant.volatility_forecast import HarModel, load_sessions

    sessions = [s for s in load_sessions(symbol, db_path) if s.day < day]
    if len(sessions) < 60:
        return None
    rv = np.array([max(s.rv, 1e-10) for s in sessions])
    return float(sessions[-1].close * math.sqrt(HarModel.fit(rv).predict(rv)))


def run_recap(day: date, db_path: Path, live_path: Optional[Path] = None,
              ledger: Sequence[Mapping[str, Any]] = ()) -> list[Recap]:
    out = []
    for symbol in ("ES", "NQ"):
        try:
            bars = _load_minutes(symbol, day, db_path)
            sigma = har_sigma_before(symbol, day, db_path)
        except duckdb.Error:
            continue
        recap = build_recap(symbol, day, bars, har_sigma=sigma, gex=gex_before_open(symbol, day, live_path),
                            signals=[s for s in ledger if s.get("symbol") == symbol])
        if recap:
            out.append(recap)
    return out


def to_dict(recaps: Sequence[Recap]) -> dict[str, Any]:
    return {"recaps": [asdict(r) for r in recaps], "text": recap_text(recaps)}
