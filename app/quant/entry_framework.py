"""Entry framework: CONTEXT -> CONFLUENCE -> TRIGGER (the trader is the trigger).

* Context: the kind of day and the lean (gamma regime, volatility, auction /
  open type, VWAP side, dealer hedge pressure, session CVD) plus the vetoes
  (session guard, macro lockout).
* Confluence: price zones where levels of *different families* coincide:
  volume (HVN replica of HVN Profile @Nobel_Fx, naked POCs, prior VAH/POC/VAL,
  developing POC), options (walls, gamma flip, GEX nodes), VWAP (VWAP and its
  1/2-sd bands) and structure (prior high/low, IB high/low). Score = number of
  distinct families inside the zone.
* Trigger: the trader. The readable order-flow proxies (last minutes' delta,
  big trades at the zone) are shown, and the trader tags each journal trade
  with the trigger they saw (absorption, sweep, stop run, big trades, delta
  turn, confirmation candle, other).

Every journal trade is tagged automatically with the context and confluence
that existed at its entry (rebuilt from the stored bars, with no look-ahead),
so P&L can be broken down by layer as the journal grows. With few trades the
breakdown is descriptive, not proof.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from app.quant.auction import NEW_YORK, TICK, Auction, Bar, build_auction
from app.quant.vwap_hvn import active_levels, chart_settings, hvn_blocks, levels_with_touches, session_vwap
from app.storage import db

FAMILIES = ("volumen", "opciones", "vwap", "estructura")
ZONE_TOLERANCE = {"ES": 2.0, "NQ": 8.0}  # points: levels closer than this form one zone
TRIGGERS = {
    "absorcion": "Absorción / iceberg en el nivel",
    "barrida": "Barrida (sweep) y rechazo",
    "stops": "Caza de stops y giro",
    "big_trades": "Big trades a favor",
    "delta": "Giro o divergencia del delta / CVD",
    "vela": "Vela de confirmación (cierre de vuelta)",
    "otro": "Otro",
}
TRIGGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS trade_triggers (
    trade_id TEXT PRIMARY KEY,
    trigger TEXT NOT NULL,
    note TEXT,
    updated_at TEXT NOT NULL
)
"""


# --------------------------------------------------------------------------
# Levels and zones
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Level:
    price: float
    family: str
    name: str


@dataclass
class Zone:
    low: float
    high: float
    families: list[str]
    members: list[str]
    score: int
    distance: float = 0.0  # zone mid - price

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2


def build_zones(levels: Iterable[Level], tolerance: float, price: Optional[float] = None) -> list[Zone]:
    """Group levels closer than ``tolerance`` (chained) into zones."""
    ordered = sorted((lv for lv in levels if lv.price is not None and np.isfinite(lv.price)), key=lambda lv: lv.price)
    groups: list[list[Level]] = []
    for lv in ordered:
        if groups and lv.price - groups[-1][-1].price <= tolerance:
            groups[-1].append(lv)
        else:
            groups.append([lv])
    zones = []
    for group in groups:
        families = sorted({lv.family for lv in group}, key=FAMILIES.index)
        zone = Zone(group[0].price, group[-1].price, families,
                    [f"{lv.name} {lv.price:,.2f}" for lv in group], len(families))
        if price is not None:
            zone.distance = round(zone.mid - price, 2)
        zones.append(zone)
    return zones


def zone_at(zones: Sequence[Zone], price: float, tolerance: float) -> Optional[Zone]:
    near = [z for z in zones if z.low - tolerance <= price <= z.high + tolerance]
    return max(near, key=lambda z: z.score) if near else None


def levels_from_live(signals: Mapping[str, Any], exposure: Optional[Mapping[str, Any]]) -> list[Level]:
    """Levels of every family from the live-signals payload and the options exposure."""
    out: list[Level] = []
    prior = (signals.get("auction") or {}).get("prior") or {}
    today = (signals.get("auction") or {}).get("today") or {}
    for key, name in (("vah", "VAH ayer"), ("poc", "POC ayer"), ("val", "VAL ayer")):
        if prior.get(key) is not None:
            out.append(Level(prior[key], "volumen", name))
    for key, name in (("high", "Máx. ayer"), ("low", "Mín. ayer")):
        if prior.get(key) is not None:
            out.append(Level(prior[key], "estructura", name))
    if today.get("developing_poc") is not None:
        out.append(Level(today["developing_poc"], "volumen", "POC hoy"))
    if today.get("ib_complete"):
        for key, name in (("ib_high", "IB alto"), ("ib_low", "IB bajo")):
            if today.get(key) is not None:
                out.append(Level(today[key], "estructura", name))
    hvn = signals.get("hvn") or {}
    for side in ("above", "below", "inside"):
        for cluster in hvn.get(side) or []:
            out.append(Level((cluster["low"] + cluster["high"]) / 2, "volumen", f"HVN {cluster['low']:,.2f}-{cluster['high']:,.2f}"))
    for poc in hvn.get("naked_pocs") or []:
        out.append(Level(poc["low"], "volumen", "POC desnudo"))
    vwap = signals.get("vwap")
    if vwap:
        out.append(Level(vwap["vwap"], "vwap", "VWAP"))
        for k, band in (("1σ", vwap["band_1"]), ("2σ", vwap["band_2"])):
            out.append(Level(band[0], "vwap", f"VWAP -{k}"))
            out.append(Level(band[1], "vwap", f"VWAP +{k}"))
    if exposure:
        for key, name in (("call_wall", "Call wall"), ("put_wall", "Put wall"), ("gamma_flip", "Gamma flip"),
                          ("max_pain", "Max pain")):
            if exposure.get(key) is not None:
                out.append(Level(float(exposure[key]), "opciones", name))
        for node in exposure.get("nodes") or []:
            out.append(Level(float(node["strike"]), "opciones", f"Nodo {node['kind']}"))
    return out


# --------------------------------------------------------------------------
# Context
# --------------------------------------------------------------------------

def lean(price: float, vwap: Optional[float], prior: Optional[Mapping[str, float]], developing_poc: Optional[float],
         hedge: Optional[float] = None, cvd: Optional[float] = None) -> tuple[str, list[str]]:
    """Transparent vote: each input says above/below; it is a reading, not a prediction."""
    votes, reasons = 0, []
    if vwap is not None:
        votes += 1 if price > vwap else -1
        reasons.append(f"{'sobre' if price > vwap else 'bajo'} VWAP")
    if prior:
        if price > prior["vah"]:
            votes += 1
            reasons.append("sobre el valor de ayer")
        elif price < prior["val"]:
            votes -= 1
            reasons.append("bajo el valor de ayer")
        else:
            reasons.append("dentro del valor de ayer")
    if developing_poc is not None:
        votes += 1 if price > developing_poc else -1
        reasons.append(f"{'sobre' if price > developing_poc else 'bajo'} el POC de hoy")
    if hedge:
        votes += 1 if hedge > 0 else -1
        reasons.append(f"hedge pressure {'compradora' if hedge > 0 else 'vendedora'}")
    if cvd:
        votes += 1 if cvd > 0 else -1
        reasons.append(f"CVD {'comprador' if cvd > 0 else 'vendedor'}")
    label = "alcista" if votes >= 2 else "bajista" if votes <= -2 else "rotación / neutral"
    return label, reasons


@dataclass
class Checklist:
    symbol: str
    as_of: str
    price: Optional[float]
    context: dict[str, Any] = field(default_factory=dict)
    vetoes: list[str] = field(default_factory=list)
    zones_above: list[dict[str, Any]] = field(default_factory=list)
    zones_below: list[dict[str, Any]] = field(default_factory=list)
    at_zone: Optional[dict[str, Any]] = None
    trigger_proxies: dict[str, Any] = field(default_factory=dict)
    filters: list[dict[str, Any]] = field(default_factory=list)
    ready: str = ""
    triggers: dict[str, str] = field(default_factory=lambda: dict(TRIGGERS))


def build_checklist(symbol: str, signals: Mapping[str, Any], dashboard: Optional[Mapping[str, Any]],
                    guard: Optional[Mapping[str, Any]] = None, macro: Optional[Mapping[str, Any]] = None) -> Checklist:
    price = signals.get("price")
    out = Checklist(symbol, signals.get("as_of", ""), price)
    if price is None:
        out.ready = "Sin precio de ATAS."
        return out
    dashboard = dashboard or {}
    exposure = dashboard.get("exposure") or {}
    prior = (signals.get("auction") or {}).get("prior")
    today = (signals.get("auction") or {}).get("today") or {}
    vwap = signals.get("vwap") or {}
    hedge_series = dashboard.get("hedge_pressure") or []
    hedge = hedge_series[-1].get("mm_delta_change") if hedge_series else None
    cvd = (dashboard.get("session") or {}).get("cvd")
    label, reasons = lean(price, vwap.get("vwap"), prior, today.get("developing_poc"), hedge, cvd)
    sc = signals.get("scalping") or {}
    out.context = {
        "lean": label,
        "reasons": reasons,
        "gamma": exposure.get("regime"),
        "gamma_confidence": exposure.get("regime_confidence"),
        "flip_zone": exposure.get("flip_zone"),
        "day_type_hint": ("rotación favorecida (gamma positiva)" if exposure.get("regime") == "positive"
                          else "expansión posible (gamma negativa)" if exposure.get("regime") == "negative" else None),
        "open_type": today.get("open_type"),
        "vwap_z": vwap.get("z"),
        "vol_percentile": sc.get("vol_percentile"),
        "expected_move_session": exposure.get("expected_move_session"),
    }
    if guard and guard.get("overall") in ("PARAR", "ESPERAR"):
        out.vetoes.append(f"Guardián: {guard['overall']}")
    if macro and macro.get("hard_rule_status") == "LOCKOUT_ACTIVE":
        out.vetoes.append(macro.get("hard_rule_message") or "Veda por noticia de alto impacto")

    tolerance = ZONE_TOLERANCE.get(symbol, 2.0)
    zones = [z for z in build_zones(levels_from_live(signals, exposure), tolerance, price)]
    fmt = lambda z: {**asdict(z), "mid": round(z.mid, 2)}  # noqa: E731
    out.zones_above = [fmt(z) for z in sorted((z for z in zones if z.low > price), key=lambda z: z.low)][:4]
    out.zones_below = [fmt(z) for z in sorted((z for z in zones if z.high < price), key=lambda z: -z.high)][:4]
    here = zone_at(zones, price, tolerance)
    out.at_zone = fmt(here) if here else None

    bars = dashboard.get("bars") or []
    last5 = bars[-5:]
    out.trigger_proxies["delta_5m"] = round(sum(b.get("delta") or 0 for b in last5), 0) if last5 else None
    out.trigger_proxies["cvd_session"] = cvd
    big = [t for t in dashboard.get("big_trades") or [] if bars and t["time"] >= bars[-1]["time"] - 600]
    if here:
        big = [t for t in big if here.low - tolerance <= t["price"] <= here.high + tolerance]
    out.trigger_proxies["big_trades_10m"] = {
        "buy": sum(t["size"] or 0 for t in big if t["side"] == "buy"),
        "sell": sum(t["size"] or 0 for t in big if t["side"] == "sell"),
        "count": len(big),
        "scope": "en la zona" if here else "últimos 10 min",
    }
    out.trigger_proxies["not_readable"] = "Icebergs, Sweeps y Stops (MBO) no se exponen por MCP: ese gatillo lo pones tú."

    nc = signals.get("no_chase") or {}
    if nc.get("blocked"):
        out.filters.append({"name": "R5 no perseguir", "ok": False, "detail": f"evita {nc['blocked']}: {nc.get('message', '')}"})
    else:
        out.filters.append({"name": "R5 no perseguir", "ok": True, "detail": nc.get("message", "sin persecución")})
    if sc.get("noise_stop_50"):
        out.filters.append({"name": "Stop mínimo", "ok": True,
                            "detail": f"stop ≥ {sc['noise_stop_25']:.1f} pts (el ruido toca {sc['noise_stop_50']:.1f} pts la mitad de las veces)"})
    out.filters.append({"name": "Guardián / veda", "ok": not out.vetoes, "detail": "; ".join(out.vetoes) or "sin vetos"})

    if out.vetoes:
        out.ready = "NO OPERAR: " + "; ".join(out.vetoes)
    elif here and here.score >= 2:
        out.ready = f"EN ZONA de confluencia ({here.score} familias: {', '.join(here.families)}). Espera TU gatillo."
    elif here:
        out.ready = "En un nivel de una sola familia: confluencia débil."
    else:
        nearest = min((z for z in zones), key=lambda z: abs(z.distance), default=None)
        out.ready = (f"Fuera de zona. La más cercana: {nearest.mid:,.2f} ({nearest.distance:+.2f} pts, "
                     f"{nearest.score} familia/s)." if nearest else "Sin zonas calculables.")
    return out


# --------------------------------------------------------------------------
# Tagging journal trades (context + confluence rebuilt at entry, no look-ahead)
# --------------------------------------------------------------------------

def trade_id(trade: Any) -> str:
    return f"{trade.account_id}|{trade.open_time.isoformat()}|{trade.side}"


def load_triggers(path: Optional[Path] = None) -> dict[str, dict[str, str]]:
    target = path or db.SQLITE_DB_PATH
    with sqlite3.connect(target) as connection:
        connection.execute(TRIGGER_SCHEMA)
        rows = connection.execute("SELECT trade_id, trigger, note FROM trade_triggers").fetchall()
    return {r[0]: {"trigger": r[1], "note": r[2] or ""} for r in rows}


def save_trigger(trade_key: str, trigger: str, note: str = "", path: Optional[Path] = None) -> None:
    if trigger not in TRIGGERS:
        raise ValueError(f"Gatillo desconocido: {trigger}")
    target = path or db.SQLITE_DB_PATH
    with sqlite3.connect(target) as connection:
        connection.execute(TRIGGER_SCHEMA)
        connection.execute(
            "INSERT OR REPLACE INTO trade_triggers VALUES (?, ?, ?, ?)",
            (trade_key, trigger, note.strip()[:300], datetime.now(timezone.utc).isoformat()),
        )


@dataclass
class TaggedTrade:
    trade_id: str
    symbol: str
    side: str
    open_time: str
    entry: float
    pnl: float
    lean: Optional[str] = None
    aligned: Optional[bool] = None
    value_location: Optional[str] = None
    vwap_side: Optional[str] = None
    gamma: Optional[str] = None
    confluence_score: int = 0
    confluence: list[str] = field(default_factory=list)
    trigger: Optional[str] = None
    note: str = ""


def _session_start(moment: datetime) -> datetime:
    local = moment.astimezone(NEW_YORK)
    start = datetime.combine(local.date(), time(18, 0), tzinfo=NEW_YORK)
    return start if local >= start else start - timedelta(days=1)


def tag_trade(trade: Any, minutes: Sequence[Bar], prior: Optional[Auction],
              gex: Optional[Mapping[str, Any]] = None) -> TaggedTrade:
    """Context and confluence at ``trade.open_time`` from bars strictly before the entry."""
    symbol = trade.root or "ES"
    entry_at = trade.open_time.astimezone(NEW_YORK)
    out = TaggedTrade(trade_id(trade), symbol, trade.side, entry_at.isoformat(), trade.open_price, trade.pnl)
    before = [b for b in minutes if b.start + timedelta(minutes=1) <= entry_at]
    if not before:
        return out
    price = trade.open_price
    rth_start = datetime.combine(entry_at.date(), time(9, 30), tzinfo=NEW_YORK)
    session = [b for b in before if b.start >= (rth_start if entry_at >= rth_start + timedelta(minutes=1) else _session_start(entry_at))]
    vwap = session_vwap(session)[-1] if session else None
    rth = [b for b in before if b.start >= rth_start]
    dev_poc = None
    levels: list[Level] = []
    if rth:
        from app.quant.auction import value_area, volume_profile

        dev_poc = value_area(volume_profile(rth, 1.0))[0]
        levels.append(Level(dev_poc, "volumen", "POC hoy"))
        ib = [b for b in rth if b.start.time() < time(10, 30)]
        if ib and entry_at.time() >= time(10, 30):
            levels += [Level(max(b.high for b in ib), "estructura", "IB alto"), Level(min(b.low for b in ib), "estructura", "IB bajo")]
    prior_map = None
    if prior:
        prior_map = {"vah": prior.vah, "val": prior.val, "poc": prior.poc}
        levels += [Level(prior.vah, "volumen", "VAH ayer"), Level(prior.poc, "volumen", "POC ayer"),
                   Level(prior.val, "volumen", "VAL ayer"), Level(prior.high, "estructura", "Máx. ayer"),
                   Level(prior.low, "estructura", "Mín. ayer")]
        out.value_location = "sobre el valor" if price > prior.vah else "bajo el valor" if price < prior.val else "dentro del valor"
    if vwap:
        levels += [Level(vwap.vwap, "vwap", "VWAP")] + [
            Level(vwap.vwap + k * s * vwap.sd, "vwap", f"VWAP {'+' if s > 0 else '-'}{k}σ") for k in (1, 2) for s in (1, -1)]
        out.vwap_side = "sobre VWAP" if price > vwap.vwap else "bajo VWAP"
    recent = [b for b in before if b.start >= entry_at - timedelta(hours=24)]
    if recent:
        for lv in active_levels(levels_with_touches(
                hvn_blocks(recent, TICK.get(symbol, 0.25), settings=chart_settings(symbol)), recent), entry_at):
            levels.append(Level((lv.low + lv.high) / 2, "volumen", "HVN" if lv.kind == "hvn" else "POC desnudo"))
    if gex:
        out.gamma = gex.get("regime")
        for key, name in (("call_wall", "Call wall"), ("put_wall", "Put wall"), ("gamma_flip", "Gamma flip")):
            if gex.get(key) is not None:
                levels.append(Level(float(gex[key]), "opciones", name))
    tolerance = ZONE_TOLERANCE.get(symbol, 2.0)
    here = zone_at(build_zones(levels, tolerance, price), price, tolerance)
    if here:
        out.confluence_score, out.confluence = here.score, here.members
    out.lean, _ = lean(price, vwap.vwap if vwap else None, prior_map, dev_poc)
    direction = 1 if trade.side == "long" else -1
    if out.lean == "alcista":
        out.aligned = direction > 0
    elif out.lean == "bajista":
        out.aligned = direction < 0
    return out


def gex_before(recorder_rows: Sequence[tuple], symbol: str, at: datetime) -> Optional[dict[str, Any]]:
    """Latest recorded GEX levels for ``symbol`` before ``at`` (same session day)."""
    best = None
    for market_time, sym, regime, call_wall, put_wall, flip in recorder_rows:
        moment = market_time.replace(tzinfo=timezone.utc) if market_time.tzinfo is None else market_time
        if sym == symbol and moment <= at and at - moment <= timedelta(hours=20):
            if best is None or moment > best[0]:
                best = (moment, {"regime": regime, "call_wall": call_wall, "put_wall": put_wall, "gamma_flip": flip})
    return best[1] if best else None


@dataclass
class LayerStats:
    layer: str
    group: str
    trades: int
    total_pnl: float
    mean_pnl: float
    hit_rate: float


def layer_stats(tagged: Sequence[TaggedTrade]) -> list[LayerStats]:
    def groups(name: str, key) -> list[LayerStats]:
        buckets: dict[str, list[TaggedTrade]] = {}
        for t in tagged:
            buckets.setdefault(key(t), []).append(t)
        out = []
        for group, items in sorted(buckets.items()):
            pnl = [t.pnl for t in items]
            out.append(LayerStats(name, group, len(items), round(sum(pnl), 2), round(float(np.mean(pnl)), 2),
                                  round(float(np.mean([p > 0 for p in pnl])), 3)))
        return out

    conf = lambda t: "3+ familias" if t.confluence_score >= 3 else f"{t.confluence_score} familia/s"  # noqa: E731
    return (
        groups("Confluencia en la entrada", conf)
        + groups("A favor del contexto", lambda t: "a favor" if t.aligned else "en contra" if t.aligned is False else "contexto neutral")
        + groups("Respecto al valor de ayer", lambda t: t.value_location or "sin dato")
        + groups("Respecto al VWAP", lambda t: t.vwap_side or "sin dato")
        + groups("Gatillo (marcado por ti)", lambda t: TRIGGERS.get(t.trigger, "sin marcar") if t.trigger else "sin marcar")
    )


def tag_journal(trades: Sequence[Any], db_path: Optional[Path] = None, live_path: Optional[Path] = None,
                trigger_path: Optional[Path] = None) -> list[TaggedTrade]:
    """Tag every ES/NQ journal trade with context, confluence and the trader's trigger."""
    import duckdb

    from app.quant.auction import load_rth_sessions
    from app.quant.vwap_hvn import all_minute_bars

    trades = [t for t in trades if t.root in ("ES", "NQ")]
    if not trades:
        return []
    path = Path(db_path or db.DUCKDB_PATH)
    minutes: dict[str, list[Bar]] = {}
    sessions: dict[str, dict] = {}
    with duckdb.connect(str(path), read_only=True) as connection:
        for symbol in {t.root for t in trades}:
            first = min(t.open_time for t in trades if t.root == symbol) - timedelta(days=2)
            last = max(t.open_time for t in trades if t.root == symbol)
            rows = connection.execute(
                "SELECT bar_timestamp, open, high, low, close, volume FROM atas_bars WHERE symbol = ? "
                "AND bar_interval_seconds = 60 AND bar_timestamp BETWEEN ? AND ? ORDER BY bar_timestamp",
                [symbol, first.astimezone(timezone.utc).replace(tzinfo=None), last.astimezone(timezone.utc).replace(tzinfo=None)],
            ).fetchall()
            minutes[symbol] = all_minute_bars(rows)
    for symbol in minutes:
        sessions[symbol] = load_rth_sessions(symbol, 900, path)
    recorder: list[tuple] = []
    if live_path and Path(live_path).exists():
        try:
            with duckdb.connect(str(live_path), read_only=True) as connection:
                recorder = connection.execute(
                    "SELECT market_time, symbol, regime, call_wall, put_wall, gamma_flip FROM atas_gex_levels"
                ).fetchall()
        except duckdb.Error:
            recorder = []
    triggers = load_triggers(trigger_path)
    out = []
    for trade in sorted(trades, key=lambda t: t.open_time):
        day = trade.open_time.astimezone(NEW_YORK).date()
        prior_days = sorted(d for d in sessions[trade.root] if d < day)
        prior = build_auction(prior_days[-1], sessions[trade.root][prior_days[-1]]) if prior_days else None
        tagged = tag_trade(trade, minutes.get(trade.root, []), prior,
                           gex_before(recorder, trade.root, trade.open_time.astimezone(timezone.utc)))
        mark = triggers.get(tagged.trade_id)
        if mark:
            tagged.trigger, tagged.note = mark["trigger"], mark["note"]
        out.append(tagged)
    return out
