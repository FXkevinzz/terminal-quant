"""Deterministic strategy signals backed by the local DuckDB market bars."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import logging
import math
from pathlib import Path
import statistics
from typing import Any, Literal, Mapping, Optional
from zoneinfo import ZoneInfo

import duckdb
from pydantic import BaseModel

from app.quant.stats import benjamini_hochberg, engle_granger, one_sample_t_test
from app.storage.db import DUCKDB_PATH


logger = logging.getLogger(__name__)
NEW_YORK = ZoneInfo("America/New_York")
BAR_INTERVAL_SECONDS = 900
MAX_BARS_PER_SYMBOL = 5000

StrategyKey = Literal["pairs_trading", "seasonality", "globex", "breakout", "order_flow"]
SignalDirection = Literal["long", "short", "alert"]
EntryDirection = Literal["long", "short"]
MIN_ORDER_FLOW_TICKS = 5

# Pairs: ~4 sessions of 15-minute bars to estimate beta and test cointegration.
PAIRS_LOOKBACK_BARS = 400
PAIRS_MIN_BARS = 100
PAIRS_ENTRY_Z = 2.0

# Seasonality: per-slot sample, false-discovery rate and minimum economic size.
SEASONALITY_MIN_SAMPLES = 8
SEASONALITY_MAX_Q_VALUE = 0.10
SEASONALITY_MIN_MEAN_RETURN = 0.0005


class StrategySignal(BaseModel):
    strategy: StrategyKey
    direction: SignalDirection
    title: str
    message: str
    symbol: Optional[str] = None
    updated_at: datetime
    # Statistics behind the setup (z-score, p/q-values, sample size...) so the
    # trader can judge the evidence instead of trusting the label.
    metrics: Optional[dict[str, float]] = None


@dataclass(frozen=True)
class MarketBar:
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float


def _read_market_bars(
    db_path: str | Path = DUCKDB_PATH,
    *,
    symbols: tuple[str, ...] = ("ES", "NQ"),
    limit_per_symbol: int = MAX_BARS_PER_SYMBOL,
) -> list[MarketBar]:
    path = Path(db_path)
    if not path.exists():
        logger.warning("DuckDB database not found; strategy signals are unavailable: %s", path)
        return []

    placeholders = ", ".join("?" for _ in symbols)
    query = f"""
        SELECT symbol, bar_timestamp, open, high, low, close
        FROM (
            SELECT UPPER(symbol) AS symbol, bar_timestamp, open, high, low, close,
                   ROW_NUMBER() OVER (
                       PARTITION BY UPPER(symbol)
                       ORDER BY bar_timestamp DESC
                   ) AS row_number
            FROM market_bars
            WHERE UPPER(symbol) IN ({placeholders})
              AND bar_interval_seconds = ?
        )
        WHERE row_number <= ?
        ORDER BY bar_timestamp
    """

    connection = duckdb.connect(str(path), read_only=True)
    try:
        rows = connection.execute(
            query,
            [*symbols, BAR_INTERVAL_SECONDS, limit_per_symbol],
        ).fetchall()
    except duckdb.CatalogException as exc:
        logger.warning("Market bars table is not ready for strategy signals: %s", exc)
        return []
    finally:
        connection.close()

    bars: list[MarketBar] = []
    for symbol, timestamp, open_price, high, low, close in rows:
        values = (open_price, high, low, close)
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in values
        ):
            continue
        if not isinstance(timestamp, datetime):
            continue
        timestamp_utc = (
            timestamp.replace(tzinfo=timezone.utc)
            if timestamp.tzinfo is None
            else timestamp.astimezone(timezone.utc)
        )
        bars.append(
            MarketBar(
                symbol=str(symbol),
                timestamp=timestamp_utc,
                open=float(open_price),
                high=float(high),
                low=float(low),
                close=float(close),
            )
        )
    return bars


def _latest_timestamp(bars: list[MarketBar], now: datetime) -> datetime:
    return max((bar.timestamp for bar in bars), default=now)


def generate_pairs_trading_signal(
    bars: list[MarketBar],
    *,
    now: Optional[datetime] = None,
) -> Optional[StrategySignal]:
    """Mean-reversion on the cointegrated log-spread log(NQ) - beta*log(ES).

    The hedge ratio and the Engle-Granger test are estimated on the lookback
    window *excluding* the latest bar, which is then scored against it. No
    signal is emitted unless the residuals reject a unit root at 5% and the
    half-life is short enough to trade within the window.
    """
    paired: dict[datetime, dict[str, float]] = {}
    for bar in bars:
        if bar.symbol in {"ES", "NQ"}:
            paired.setdefault(bar.timestamp, {})[bar.symbol] = bar.close

    aligned = [
        (math.log(values["NQ"]), math.log(values["ES"]))
        for _, values in sorted(paired.items())
        if values.get("NQ", 0) > 0 and values.get("ES", 0) > 0
    ][-(PAIRS_LOOKBACK_BARS + 1):]
    if len(aligned) < PAIRS_MIN_BARS + 1:
        return None

    baseline, latest = aligned[:-1], aligned[-1]
    log_nq = [nq for nq, _ in baseline]
    log_es = [es for _, es in baseline]
    try:
        fit = engle_granger(log_nq, log_es)
    except ValueError:
        return None
    if not fit.is_cointegrated(0.05):
        return None
    if fit.half_life is None or fit.half_life > len(baseline) / 2:
        return None

    deviation = float(statistics.stdev(fit.residuals))
    if deviation == 0:
        return None
    latest_spread = latest[0] - (fit.alpha + fit.beta * latest[1])
    z_score = (latest_spread - float(statistics.fmean(fit.residuals))) / deviation
    if abs(z_score) < PAIRS_ENTRY_Z:
        return None

    direction: SignalDirection = "short" if z_score > 0 else "long"
    pair_action = "vende NQ y compra ES" if z_score > 0 else "compra NQ y vende ES"
    current_time = now or datetime.now(timezone.utc)
    return StrategySignal(
        strategy="pairs_trading",
        direction=direction,
        title="Pairs Trading NQ/ES",
        message=(
            f"{pair_action} (β={fit.beta:.3f} en log-precios); z-score del spread "
            f"{z_score:+.2f}. Cointegración Engle-Granger: ADF "
            f"{fit.test.statistic:.2f} < {fit.test.critical_values[0.05]:.2f} (5%); "
            f"vida media {fit.half_life:.1f} velas (n={len(baseline)})."
        ),
        symbol="NQ/ES",
        updated_at=_latest_timestamp(bars, current_time),
        metrics={
            "z_score": round(z_score, 4),
            "beta": round(fit.beta, 6),
            "adf_statistic": round(fit.test.statistic, 4),
            "adf_critical_5pct": round(fit.test.critical_values[0.05], 4),
            "half_life_bars": round(fit.half_life, 2),
            "sample_size": len(baseline),
        },
    )


@lru_cache(maxsize=500_000)
def _new_york_slot(timestamp: datetime) -> tuple[date, int, int]:
    """(New York date, weekday, 15-minute slot) of a bar; cached because the
    same bars are evaluated many times (live refreshes and backtest replays)."""
    local = timestamp.astimezone(NEW_YORK)
    return local.date(), local.weekday(), (local.hour * 3600 + local.minute * 60) // BAR_INTERVAL_SECONDS


def generate_intraday_seasonality_signal(
    bars: list[MarketBar],
    *,
    now: Optional[datetime] = None,
) -> Optional[StrategySignal]:
    """Same-weekday, same-slot mean return with false-discovery control.

    Every slot of the current weekday is tested (two-sided t-test on bar
    returns), and Benjamini-Hochberg adjusts the p-values across all of them:
    scanning ~96 slots a day would otherwise surface several "significant"
    slots by pure chance. A signal needs q <= 10% *and* an economically
    meaningful mean return.
    """
    current_time = now or datetime.now(timezone.utc)
    local_now = current_time.astimezone(NEW_YORK)
    current_slot = (
        local_now.hour * 3600 + local_now.minute * 60
    ) // BAR_INTERVAL_SECONDS
    returns_by_slot: dict[int, list[float]] = {}
    today, weekday = local_now.date(), local_now.weekday()
    for bar in bars:
        if bar.symbol != "ES" or bar.open <= 0 or bar.close <= 0:
            continue
        bar_date, bar_weekday, bar_slot = _new_york_slot(bar.timestamp)
        if bar_date >= today or bar_weekday != weekday:
            continue
        returns_by_slot.setdefault(bar_slot, []).append(
            (bar.close - bar.open) / bar.open
        )

    testable = {
        slot: values
        for slot, values in returns_by_slot.items()
        if len(values) >= SEASONALITY_MIN_SAMPLES
    }
    returns = testable.get(current_slot)
    if returns is None:
        return None
    # The economic filter is cheap and also required: check it before the ~96 t-tests.
    if abs(statistics.fmean(returns)) < SEASONALITY_MIN_MEAN_RETURN:
        return None
    slots = sorted(testable)
    p_values = [one_sample_t_test(testable[slot])[1] for slot in slots]
    q_value = benjamini_hochberg(p_values)[slots.index(current_slot)]
    t_statistic, p_value = one_sample_t_test(returns)
    mean_return = statistics.fmean(returns)
    if q_value > SEASONALITY_MAX_Q_VALUE or abs(mean_return) < SEASONALITY_MIN_MEAN_RETURN:
        return None

    direction: SignalDirection = "long" if mean_return > 0 else "short"
    hits = sum(1 for value in returns if (value > 0) == (mean_return > 0))
    return StrategySignal(
        strategy="seasonality",
        direction=direction,
        title="Estacionalidad Intradía",
        message=(
            f"ES promedia {mean_return * 100:+.3f}% para este día y bloque "
            f"de 15 minutos (n={len(returns)}, t={t_statistic:+.2f}, "
            f"q={q_value:.3f} con corrección FDR sobre {len(slots)} bloques; "
            f"{hits}/{len(returns)} a favor)."
        ),
        symbol="ES",
        updated_at=current_time,
        metrics={
            "mean_return": round(mean_return, 6),
            "t_statistic": t_statistic if math.isfinite(t_statistic) else 1e9 * (1 if t_statistic > 0 else -1),
            "p_value": round(p_value, 6),
            "q_value": round(q_value, 6),
            "slots_tested": len(slots),
            "sample_size": len(returns),
        },
    )


def _globex_session_bounds(
    now: datetime,
) -> tuple[datetime, datetime]:
    local_now = now.astimezone(NEW_YORK)
    if local_now.hour >= 18:
        session_date = local_now.date()
        local_end = local_now
    else:
        session_date = local_now.date() - timedelta(days=1)
        local_end = (
            local_now
            if local_now.hour < 9 or (local_now.hour == 9 and local_now.minute < 30)
            else datetime.combine(local_now.date(), time(9, 30), tzinfo=NEW_YORK)
        )
    local_start = datetime.combine(session_date, time(18, 0), tzinfo=NEW_YORK)
    return local_start.astimezone(timezone.utc), local_end.astimezone(timezone.utc)


def generate_globex_reversal_signal(
    bars: list[MarketBar],
    *,
    now: Optional[datetime] = None,
) -> Optional[StrategySignal]:
    current_time = now or datetime.now(timezone.utc)
    session_bounds = _globex_session_bounds(current_time)
    session_start, session_end = session_bounds

    session_bars = sorted(
        (
            bar
            for bar in bars
            if bar.symbol == "ES"
            and session_start <= bar.timestamp <= session_end
        ),
        key=lambda bar: bar.timestamp,
    )
    if len(session_bars) < 4:
        return None

    session_low = min(bar.low for bar in session_bars)
    session_high = max(bar.high for bar in session_bars)
    session_range = session_high - session_low
    if session_range <= 0:
        return None

    last_bar = session_bars[-1]
    close_position = (last_bar.close - session_low) / session_range
    low_index = min(range(len(session_bars)), key=lambda index: session_bars[index].low)
    high_index = max(range(len(session_bars)), key=lambda index: session_bars[index].high)
    direction: Optional[SignalDirection] = None
    description = ""

    if (
        low_index < len(session_bars) - 1
        and last_bar.close > last_bar.open
        and 0 < close_position <= 0.55
    ):
        direction = "long"
        description = "rebote confirmado desde el mínimo Globex"
    elif (
        high_index < len(session_bars) - 1
        and last_bar.close < last_bar.open
        and 0.45 <= close_position < 1
    ):
        direction = "short"
        description = "rechazo confirmado desde el máximo Globex"

    if direction is None:
        return None
    return StrategySignal(
        strategy="globex",
        direction=direction,
        title="Reversión Globex",
        message=f"ES muestra {description}; rango overnight {session_range:.2f} puntos.",
        symbol="ES",
        updated_at=last_bar.timestamp,
    )


def generate_volatility_breakout_signal(
    bars: list[MarketBar],
) -> Optional[StrategySignal]:
    nq_bars = sorted(
        (bar for bar in bars if bar.symbol == "NQ"),
        key=lambda bar: bar.timestamp,
    )
    if len(nq_bars) < 21:
        return None

    previous_bars = nq_bars[-21:-1]
    latest = nq_bars[-1]
    prior_high = max(bar.high for bar in previous_bars)
    prior_low = min(bar.low for bar in previous_bars)
    average_range = statistics.fmean(bar.high - bar.low for bar in previous_bars)
    range_expanded = (
        average_range > 0
        and latest.high - latest.low >= average_range * 1.2
    )
    if latest.close > prior_high and range_expanded:
        direction: SignalDirection = "long"
        message = f"Cierre NQ sobre el máximo de las 20 velas previas ({prior_high:.2f})."
    elif latest.close < prior_low and range_expanded:
        direction = "short"
        message = f"Cierre NQ bajo el mínimo de las 20 velas previas ({prior_low:.2f})."
    else:
        return None

    return StrategySignal(
        strategy="breakout",
        direction=direction,
        title="Volatility Breakout",
        message=message,
        symbol="NQ",
        updated_at=latest.timestamp,
    )


def generate_order_flow_signal(
    symbol: str,
    ticks: list[dict[str, object]],
    cumulative_delta: int,
    order_book: Optional[dict[str, object]] = None,
) -> Optional[StrategySignal]:
    """Create a contextual alert from a sufficiently sized ATAS tick sample."""
    if len(ticks) < MIN_ORDER_FLOW_TICKS or cumulative_delta == 0:
        return None

    latest_timestamp = max(
        (tick.get("timestamp_utc") for tick in ticks),
        default=None,
    )
    if not isinstance(latest_timestamp, datetime):
        return None
    timestamp_utc = (
        latest_timestamp.replace(tzinfo=timezone.utc)
        if latest_timestamp.tzinfo is None
        else latest_timestamp.astimezone(timezone.utc)
    )

    flow_side = "comprador" if cumulative_delta > 0 else "vendedor"
    message = (
        f"Flujo {flow_side} neto: delta {cumulative_delta:+d} en "
        f"{len(ticks)} ticks recientes; alerta contextual, no gatillo de entrada."
    )
    sources = {
        str(tick.get("source", "")).strip().lower()
        for tick in ticks
        if tick.get("source")
    }
    if "mock" in sources:
        message += " Incluye ticks simulados (mock); no son cotizaciones reales."
    elif sources:
        message += f" Fuente: {', '.join(sorted(sources))}."

    if order_book:
        bid = order_book.get("bid")
        ask = order_book.get("ask")
        if bid is not None or ask is not None:
            message += f" Último DOM: bid {bid if bid is not None else '—'}, ask {ask if ask is not None else '—'}."

    return StrategySignal(
        strategy="order_flow",
        direction="alert",
        title="Flujo ATAS",
        message=message,
        symbol=symbol.upper(),
        updated_at=timestamp_utc,
    )


_MARKET_DATA_CONTAINERS = (
    "data",
    "result",
    "quote",
    "dom",
    "order_book",
    "book",
    "snapshot",
    "market_data",
    "cvd",
    "instrument",
    "lastTrade",
    "last_trade",
)


def _nested_mappings(value: Any):
    pending = [value]
    while pending:
        current = pending.pop()
        if not isinstance(current, Mapping):
            continue
        yield current
        for key in _MARKET_DATA_CONTAINERS:
            nested = current.get(key)
            if isinstance(nested, Mapping):
                pending.append(nested)


def _as_finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _find_market_number(value: Any, keys: tuple[str, ...]) -> Optional[float]:
    if isinstance(value, Mapping):
        for mapping in _nested_mappings(value):
            for key in keys:
                if key in mapping:
                    number = _as_finite_float(mapping[key])
                    if number is not None:
                        return number
    return _as_finite_float(value)


def _find_market_field(value: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(value, Mapping):
        for mapping in _nested_mappings(value):
            for key in keys:
                if key in mapping:
                    return mapping[key]
    return None


def _number_from_field(value: Any) -> Optional[float]:
    number = _as_finite_float(value)
    if number is not None:
        return number
    if isinstance(value, Mapping):
        return _direct_number(value, ("price", "last", "value"))
    return None


def _extract_quote_price(quote: Any) -> Optional[float]:
    last_trade = _find_market_field(
        quote,
        (
            "last",
            "last_price",
            "lastPrice",
            "lastTrade",
            "last_trade",
            "price",
            "current_price",
            "currentPrice",
        ),
    )
    last_price = _number_from_field(last_trade)
    if last_price is not None and last_price > 0:
        return last_price
    bid = _number_from_field(
        _find_market_field(quote, ("bid", "best_bid", "bestBid"))
    )
    ask = _number_from_field(
        _find_market_field(quote, ("ask", "best_ask", "bestAsk"))
    )
    if bid is not None and ask is not None and bid > 0 and ask >= bid:
        return (bid + ask) / 2
    return None


def _extract_symbol(value: Any) -> Optional[str]:
    for mapping in _nested_mappings(value):
        for key in ("symbol", "instrument", "ticker", "code"):
            candidate = mapping.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip().upper()
    return None


def _symbol_matches(actual: str, expected: str) -> bool:
    normalized_actual = "".join(character for character in actual if character.isalnum())
    normalized_expected = "".join(character for character in expected if character.isalnum())
    return normalized_actual == normalized_expected or normalized_actual.startswith(normalized_expected)


def _direct_number(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Optional[float]:
    for key in keys:
        if key in mapping:
            number = _as_finite_float(mapping[key])
            if number is not None:
                return number
    return None


def _sum_dom_levels(levels: Any) -> Optional[float]:
    if isinstance(levels, Mapping):
        entries = levels.values()
    elif isinstance(levels, list):
        entries = levels
    else:
        return None

    sizes = []
    for entry in entries:
        if isinstance(entry, Mapping):
            size = _direct_number(
                entry,
                ("size", "volume", "quantity", "qty", "amount"),
            )
        elif isinstance(entry, (list, tuple)) and len(entry) > 1:
            size = _as_finite_float(entry[1])
        else:
            size = _as_finite_float(entry)
        if size is not None and size >= 0:
            sizes.append(size)
    return sum(sizes) if sizes else None


def _extract_dom_sizes(dom: Any) -> tuple[Optional[float], Optional[float]]:
    for mapping in _nested_mappings(dom):
        bid_size = _direct_number(
            mapping,
            ("bid_size", "bidSize", "bid_volume", "bidVolume", "bids_size"),
        )
        ask_size = _direct_number(
            mapping,
            ("ask_size", "askSize", "ask_volume", "askVolume", "asks_size"),
        )
        if bid_size is not None and ask_size is not None:
            return bid_size, ask_size

        bids = _sum_dom_levels(mapping.get("bids"))
        asks = _sum_dom_levels(mapping.get("asks"))
        if bids is not None and asks is not None:
            return bids, asks
    return None, None


def _verified_live_payload(
    snapshot: Mapping[str, Any],
    category: str,
    symbol: str,
) -> Any:
    errors = snapshot.get("errors", {})
    if isinstance(errors, Mapping) and errors.get(category):
        return None
    payload = snapshot.get(category)
    if payload is None:
        return None

    actual_symbol = _extract_symbol(payload)
    symbol_scoped = snapshot.get("symbol_scoped", {})
    scoped = isinstance(symbol_scoped, Mapping) and bool(symbol_scoped.get(category))
    if actual_symbol is not None:
        return payload if _symbol_matches(actual_symbol, symbol) else None
    return payload if scoped else None


def generate_live_order_flow_signal(
    symbol: str,
    snapshot: Optional[Mapping[str, Any]],
) -> Optional[StrategySignal]:
    """Create an amber, non-entry alert from live CVD or DOM imbalance."""
    if snapshot is None:
        return None

    quote = _verified_live_payload(snapshot, "quote", symbol)
    cvd_payload = _verified_live_payload(snapshot, "cvd", symbol)
    dom = _verified_live_payload(snapshot, "dom", symbol)
    cvd = _find_market_number(
        cvd_payload,
        ("cvd", "cumulative_delta", "cumulativeDelta", "delta", "net_delta"),
    )
    if cvd is None and quote is not None:
        cumulative_asks = _find_market_number(
            quote,
            ("cumulative_asks_volume", "cumulativeAsksVolume"),
        )
        cumulative_bids = _find_market_number(
            quote,
            ("cumulative_bids_volume", "cumulativeBidsVolume"),
        )
        if cumulative_asks is not None and cumulative_bids is not None:
            cvd = cumulative_asks - cumulative_bids

    bid_size, ask_size = _extract_dom_sizes(dom) if dom is not None else (None, None)
    details = []
    if cvd is not None and cvd != 0:
        flow_side = "compradora" if cvd > 0 else "vendedora"
        details.append(f"CVD {cvd:+g} ({flow_side})")
    if (
        bid_size is not None
        and ask_size is not None
        and bid_size != ask_size
    ):
        dom_side = "comprador" if bid_size > ask_size else "vendedor"
        details.append(
            f"DOM {dom_side}: bid {bid_size:g} frente a ask {ask_size:g}"
        )
    if not details:
        return None
    message = (
        f"{'; '.join(details)}. Alerta contextual, no es un gatillo de entrada."
    )
    return StrategySignal(
        strategy="order_flow",
        direction="alert",
        title="Flujo ATAS",
        message=message,
        symbol=symbol.upper(),
        updated_at=datetime.now(timezone.utc),
    )


def _confirm_market_leg(
    snapshot: Optional[Mapping[str, Any]],
    symbol: str,
    direction: EntryDirection,
    *,
    connection_error: Optional[str],
) -> list[str]:
    if snapshot is None:
        detail = connection_error or "snapshot MCP no disponible"
        return [f"{symbol}: {detail}"]

    problems = []
    errors = snapshot.get("errors", {})
    symbol_scoped = snapshot.get("symbol_scoped", {})
    for category in ("quote", "cvd", "dom"):
        if isinstance(errors, Mapping) and errors.get(category):
            problems.append(f"{symbol}: {errors[category]}")
            continue

        payload = snapshot.get(category)
        if payload is None:
            problems.append(f"{symbol}: falta {category.upper()} en vivo")
            continue

        actual_symbol = _extract_symbol(payload)
        scoped = isinstance(symbol_scoped, Mapping) and bool(symbol_scoped.get(category))
        if actual_symbol is not None:
            if not _symbol_matches(actual_symbol, symbol):
                problems.append(
                    f"{symbol}: {category.upper()} corresponde a {actual_symbol}"
                )
                continue
        elif not scoped:
            problems.append(f"{symbol}: no se pudo verificar el símbolo de {category.upper()}")
            continue

        if category == "quote":
            if _extract_quote_price(payload) is None:
                problems.append(f"{symbol}: cotización sin precio utilizable")
        elif category == "cvd":
            cvd = _find_market_number(
                payload,
                ("cvd", "cumulative_delta", "cumulativeDelta", "delta", "net_delta"),
            )
            if cvd is None or cvd == 0:
                problems.append(f"{symbol}: CVD ausente o neutral")
            elif (direction == "long" and cvd < 0) or (direction == "short" and cvd > 0):
                problems.append(f"{symbol}: CVD no confirma {direction.upper()}")
        else:
            bid_size, ask_size = _extract_dom_sizes(payload)
            if bid_size is None or ask_size is None or bid_size == ask_size:
                problems.append(f"{symbol}: DOM ausente o sin desequilibrio")
            elif (direction == "long" and bid_size < ask_size) or (
                direction == "short" and ask_size < bid_size
            ):
                problems.append(f"{symbol}: DOM no confirma {direction.upper()}")
    return problems


def apply_atas_confirmation(
    signals: list[StrategySignal],
    market_snapshots: Mapping[str, Mapping[str, Any]],
    *,
    connection_error: Optional[str] = None,
) -> list[StrategySignal]:
    """Keep historical setups visible, but require live ATAS confirmation for entries."""
    confirmed_signals = []
    for signal in signals:
        if signal.direction not in ("long", "short"):
            confirmed_signals.append(signal)
            continue

        historical_direction: EntryDirection = (
            "long" if signal.direction == "long" else "short"
        )
        if signal.strategy == "pairs_trading":
            nq_direction = historical_direction
            es_direction: EntryDirection = (
                "short" if nq_direction == "long" else "long"
            )
            legs: tuple[tuple[str, EntryDirection], ...] = (
                ("NQ", nq_direction),
                ("ES", es_direction),
            )
        elif signal.symbol and signal.symbol.upper() in {"ES", "NQ"}:
            legs = ((signal.symbol.upper(), historical_direction),)
        else:
            legs = ()

        if not legs:
            reasons = ["no se pudo determinar el instrumento de la señal histórica"]
        else:
            reasons = []
            for symbol, direction in legs:
                reasons.extend(
                    _confirm_market_leg(
                        market_snapshots.get(symbol),
                        symbol,
                        direction,
                        connection_error=connection_error,
                    )
                )

        if reasons:
            title = signal.title
            if "esperando confirmación" not in title.lower():
                title = f"{title} — Esperando Confirmación"
            confirmed_signals.append(
                signal.model_copy(
                    update={
                        "direction": "alert",
                        "title": title,
                        "message": (
                            f"Setup histórico: {signal.message} "
                            f"Entrada pendiente de ATAS MCP: {'; '.join(reasons)}."
                        ),
                    }
                )
            )
        else:
            confirmed_signals.append(
                signal.model_copy(
                    update={
                        "message": (
                            f"{signal.message} "
                            "Confirmación ATAS MCP: quote disponible, CVD alineado "
                            "y DOM con desequilibrio a favor."
                        )
                    }
                )
            )
    return confirmed_signals


class QuantStrategyEngine:
    def __init__(self, db_path: str | Path = DUCKDB_PATH) -> None:
        self.db_path = Path(db_path)
        # Bars used by the last generate_signals() call (for the signal journal).
        self.last_bars: list[MarketBar] = []

    def generate_signals(
        self,
        *,
        now: Optional[datetime] = None,
    ) -> list[StrategySignal]:
        bars = _read_market_bars(self.db_path)
        self.last_bars = bars
        strategy_results = (
            generate_pairs_trading_signal(bars, now=now),
            generate_intraday_seasonality_signal(bars, now=now),
            generate_globex_reversal_signal(bars, now=now),
            generate_volatility_breakout_signal(bars),
        )
        return [signal for signal in strategy_results if signal is not None]
