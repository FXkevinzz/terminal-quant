"""Live ATAS dashboard service: cached snapshots, exposure analytics, recorder.

``AtasLiveService.get`` serves the dashboard (one MCP round per symbol at most
every ``min_refresh_seconds``). ``run`` polls in the background and records
every new market state into its own DuckDB file (``ATAS_LIVE_DUCKDB_PATH``),
so the levels and the flow can later be tested against what price did.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb

from app.ingest.atas_live_provider import AtasLiveProvider
from app.quant.options_exposure import ExposureProfile, OptionQuote, build_exposure_profile
from app.storage import db

logger = logging.getLogger(__name__)

RECORD_SYMBOLS = ("ES", "NQ")
POLL_SECONDS = 30
STRIKE_SNAPSHOT_EVERY_SECONDS = 300
NEW_YORK_SESSION_START_HOUR = 18  # CME Globex opens 18:00 New York


def live_db_path() -> Path:
    return db._env_path("ATAS_LIVE_DUCKDB_PATH", Path("data/clean/atas_live.duckdb"))


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS atas_gex_levels (
        recorded_at TIMESTAMP NOT NULL,
        market_time TIMESTAMP NOT NULL,
        symbol VARCHAR NOT NULL,
        forward DOUBLE,
        total_gex DOUBLE, total_dex DOUBLE, total_vex DOUBLE, total_cex DOUBLE,
        gamma_flip DOUBLE, call_wall DOUBLE, put_wall DOUBLE,
        call_wall_oi DOUBLE, put_wall_oi DOUBLE, max_pain DOUBLE,
        atm_iv DOUBLE, expected_move DOUBLE, expected_move_days DOUBLE,
        regime VARCHAR, options_used INTEGER, iv_source VARCHAR, expirations VARCHAR,
        PRIMARY KEY (symbol, market_time)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS atas_gex_strikes (
        market_time TIMESTAMP NOT NULL,
        symbol VARCHAR NOT NULL,
        strike DOUBLE NOT NULL,
        call_oi DOUBLE, put_oi DOUBLE, call_gex DOUBLE, put_gex DOUBLE,
        dex DOUBLE, vex DOUBLE, cex DOUBLE,
        PRIMARY KEY (symbol, market_time, strike)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS atas_flow (
        recorded_at TIMESTAMP NOT NULL,
        market_time TIMESTAMP NOT NULL,
        symbol VARCHAR NOT NULL,
        last_price DOUBLE, session_cvd DOUBLE, session_volume DOUBLE, session_vwap DOUBLE,
        hedge_mm_delta DOUBLE, hedge_ma DOUBLE, hedge_from_price DOUBLE, hedge_from_flow DOUBLE,
        poc DOUBLE, vah DOUBLE, val DOUBLE,
        big_buy_volume DOUBLE, big_sell_volume DOUBLE,
        PRIMARY KEY (symbol, market_time)
    )
    """,
    # Raw chain, so every GEX number can be recomputed point-in-time later
    # with a better model (the derived tables alone cannot be re-derived).
    """
    CREATE TABLE IF NOT EXISTS atas_option_chain (
        market_time TIMESTAMP NOT NULL,
        symbol VARCHAR NOT NULL,
        forward DOUBLE,
        series VARCHAR,
        expiration TIMESTAMP NOT NULL,
        strike DOUBLE NOT NULL,
        is_call BOOLEAN NOT NULL,
        open_interest DOUBLE, bid DOUBLE, ask DOUBLE, last DOUBLE, volume DOUBLE, iv DOUBLE,
        PRIMARY KEY (symbol, market_time, expiration, strike, is_call)
    )
    """,
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS flip_zone_low DOUBLE",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS flip_zone_high DOUBLE",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS flip_at_close DOUBLE",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS regime_confidence VARCHAR",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS expected_move_session DOUBLE",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS front_expiry_share DOUBLE",
    "ALTER TABLE atas_gex_levels ADD COLUMN IF NOT EXISTS snapshot_kind VARCHAR",
)

LEVEL_COLUMNS = (
    "recorded_at", "market_time", "symbol", "forward",
    "total_gex", "total_dex", "total_vex", "total_cex",
    "gamma_flip", "call_wall", "put_wall", "call_wall_oi", "put_wall_oi", "max_pain",
    "atm_iv", "expected_move", "expected_move_days",
    "regime", "options_used", "iv_source", "expirations",
    "flip_zone_low", "flip_zone_high", "flip_at_close", "regime_confidence",
    "expected_move_session", "front_expiry_share", "snapshot_kind",
)


def init_live_storage(path: Optional[Path] = None) -> Path:
    target = path or live_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(target)) as connection:
        for statement in SCHEMA:
            connection.execute(statement)
    return target


def session_stats(bars: list[Mapping[str, Any]]) -> dict[str, Optional[float]]:
    """CVD, volume and VWAP since the current Globex session opened (18:00 NY)."""
    from zoneinfo import ZoneInfo

    if not bars:
        return {"cvd": None, "volume": None, "vwap": None, "high": None, "low": None, "start": None}
    new_york = ZoneInfo("America/New_York")
    last_local = datetime.fromtimestamp(bars[-1]["time"], timezone.utc).astimezone(new_york)
    start_local = last_local.replace(hour=NEW_YORK_SESSION_START_HOUR, minute=0, second=0, microsecond=0)
    if last_local.hour < NEW_YORK_SESSION_START_HOUR:
        from datetime import timedelta

        start_local -= timedelta(days=1)
    start = int(start_local.timestamp())
    session = [bar for bar in bars if bar["time"] >= start] or bars
    volume = sum(bar["volume"] for bar in session)
    typical = sum((bar["high"] + bar["low"] + bar["close"]) / 3 * bar["volume"] for bar in session)
    return {
        "cvd": sum(bar["delta"] for bar in session),
        "volume": volume,
        "vwap": typical / volume if volume else None,
        "high": max(bar["high"] for bar in session),
        "low": min(bar["low"] for bar in session),
        "start": start,
    }


def exposure_to_dict(profile: ExposureProfile, max_strikes: int = 80) -> dict[str, Any]:
    payload = asdict(profile)
    payload["as_of"] = profile.as_of.isoformat()
    payload["session_close"] = profile.session_close.isoformat() if profile.session_close else None
    strikes = sorted(profile.strikes, key=lambda row: abs(row.strike - profile.forward))[:max_strikes]
    payload["strikes"] = [
        {**asdict(row), "net_gex": row.net_gex} for row in sorted(strikes, key=lambda row: row.strike)
    ]
    return payload


def build_dashboard(snapshot: Mapping[str, Any], now: Optional[datetime] = None) -> dict[str, Any]:
    """Turn a raw provider snapshot into the dashboard payload."""
    bars = snapshot.get("bars") or []
    last_price = bars[-1]["close"] if bars else None
    market_time = bars[-1]["time"] if bars else None
    warnings: list[str] = []
    exposure = None
    quotes = snapshot.get("option_quotes") or []
    if quotes and last_price:
        try:
            profile = build_exposure_profile(quotes, last_price, now=now)
            exposure = exposure_to_dict(profile)
            warnings.extend(profile.warnings)
        except ValueError as exc:
            warnings.append(f"Exposición de opciones no calculable: {exc}")
    withheld = (snapshot.get("options_meta") or {}).get("withheld") or []
    if quotes and "callIv" in withheld:
        warnings.append(
            "ATAS no envía IV ni griegas ahora mismo (mercado cerrado o subyacente sin datos): "
            "se calculan con Black-76 desde los precios de las opciones."
        )
    big_trades = snapshot.get("big_trades") or []
    stale = None
    if market_time is not None:
        age = (now or datetime.now(timezone.utc)).timestamp() - market_time
        stale = age > 180
        if stale:
            warnings.append(
                f"La última vela tiene {age / 3600:.1f} h: mercado cerrado o gráfico sin datos en vivo."
            )
    return {
        "symbol": snapshot.get("symbol"),
        "collected_at": snapshot.get("collected_at"),
        "connected": snapshot.get("connected", False),
        "stale": stale,
        "market_time": market_time,
        "last_price": last_price,
        "instrument": snapshot.get("instrument"),
        "data_source": snapshot.get("data_source"),
        "sources": snapshot.get("sources"),
        "bars": bars,
        "session": session_stats(bars),
        "hedge_pressure": snapshot.get("hedge_pressure") or [],
        "volume_profile": snapshot.get("volume_profile"),
        "vwap_bands": snapshot.get("vwap_bands"),
        "unfinished_auctions": snapshot.get("unfinished_auctions") or [],
        "xray_iv": snapshot.get("xray_iv"),
        "big_trades": big_trades[-60:],
        "big_trades_summary": {
            "buy_volume": sum(t["size"] or 0 for t in big_trades if t["side"] == "buy"),
            "sell_volume": sum(t["size"] or 0 for t in big_trades if t["side"] == "sell"),
            "count": len(big_trades),
        },
        "exposure": exposure,
        "options": snapshot.get("options_meta"),
        "errors": snapshot.get("errors") or {},
        "warnings": warnings,
    }


class AtasLiveService:
    def __init__(
        self,
        provider: Optional[AtasLiveProvider] = None,
        *,
        min_refresh_seconds: float = 10.0,
        record: bool = True,
        db_path: Optional[Path] = None,
    ) -> None:
        self.provider = provider or AtasLiveProvider()
        self.min_refresh_seconds = min_refresh_seconds
        self.record = record
        self.db_path = db_path
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_recorded: dict[str, int] = {}
        self._last_strikes: dict[str, float] = {}
        self.last_error: Optional[str] = None

    async def get(self, symbol: str = "ES", *, force: bool = False) -> dict[str, Any]:
        symbol = symbol.upper()
        lock = self._locks.setdefault(symbol, asyncio.Lock())
        async with lock:
            loop_time = asyncio.get_running_loop().time()
            cached = self._cache.get(symbol)
            if cached and not force and loop_time - cached[0] < self.min_refresh_seconds:
                return cached[1]
            snapshot = await self.provider.collect(symbol)
            # CPU-bound (IV solving, exposure grid): keep it off the event loop.
            dashboard = await asyncio.to_thread(build_dashboard, snapshot)
            self._cache[symbol] = (loop_time, dashboard)
            if self.record:
                try:
                    self.record_snapshot(dashboard, quotes=snapshot.get("option_quotes"))
                except duckdb.Error:
                    logger.warning("No se pudo grabar el snapshot ATAS.", exc_info=True)
            return dashboard

    def record_snapshot(
        self,
        dashboard: Mapping[str, Any],
        *,
        quotes: Optional[Sequence[OptionQuote]] = None,
        allow_stale: bool = False,
        kind: str = "live",
    ) -> bool:
        """Persist the dashboard state once per new market bar.

        ``allow_stale`` records a snapshot taken after the close (the daily
        end-of-day chain from the maintenance task: open interest only
        changes once a day, so that snapshot is the one research needs).
        """
        market_time = dashboard.get("market_time")
        symbol = dashboard.get("symbol")
        if not dashboard.get("connected") or market_time is None:
            return False
        if dashboard.get("stale") and not allow_stale:
            return False
        if self._last_recorded.get(symbol) == market_time and not allow_stale:
            return False
        path = init_live_storage(self.db_path)
        market_ts = datetime.fromtimestamp(market_time, timezone.utc).replace(tzinfo=None)
        recorded_at = datetime.now(timezone.utc).replace(tzinfo=None)
        session = dashboard.get("session") or {}
        hedge = (dashboard.get("hedge_pressure") or [{}])[-1] if dashboard.get("hedge_pressure") else {}
        profile = dashboard.get("volume_profile") or {}
        big = dashboard.get("big_trades_summary") or {}
        exposure = dashboard.get("exposure")
        with duckdb.connect(str(path)) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO atas_flow VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    recorded_at, market_ts, symbol, dashboard.get("last_price"),
                    session.get("cvd"), session.get("volume"), session.get("vwap"),
                    hedge.get("mm_delta_change"), hedge.get("moving_average"),
                    hedge.get("from_price"), hedge.get("from_flow"),
                    profile.get("poc"), profile.get("vah"), profile.get("val"),
                    big.get("buy_volume"), big.get("sell_volume"),
                ],
            )
            if exposure:
                sources = exposure.get("iv_sources") or {}
                iv_source = max(sources, key=sources.get) if sources else None
                zone = exposure.get("flip_zone") or (None, None)
                expiries = exposure.get("by_expiry") or []
                values = [
                    recorded_at, market_ts, symbol, exposure["forward"],
                    exposure["total_gex"], exposure["total_dex"], exposure["total_vex"], exposure["total_cex"],
                    exposure["gamma_flip"], exposure["call_wall"], exposure["put_wall"],
                    exposure["call_wall_oi"], exposure["put_wall_oi"], exposure["max_pain"],
                    exposure["atm_iv"], exposure["expected_move_1sd"], exposure["expected_move_horizon_days"],
                    exposure["regime"], exposure["options_used"], iv_source,
                    ",".join(exposure.get("expirations") or []),
                    zone[0], zone[1], exposure.get("gamma_flip_at_close"), exposure.get("regime_confidence"),
                    exposure.get("expected_move_session"), expiries[0]["share"] if expiries else None, kind,
                ]
                connection.execute(
                    f"INSERT OR REPLACE INTO atas_gex_levels ({', '.join(LEVEL_COLUMNS)}) "
                    f"VALUES ({', '.join('?' for _ in LEVEL_COLUMNS)})",
                    values,
                )
                last = self._last_strikes.get(symbol, 0.0)
                if quotes and (allow_stale or market_time - last >= STRIKE_SNAPSHOT_EVERY_SECONDS):
                    connection.executemany(
                        "INSERT OR REPLACE INTO atas_option_chain VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            [market_ts, symbol, exposure["forward"], quote.series,
                             quote.expiration.astimezone(timezone.utc).replace(tzinfo=None),
                             quote.strike, quote.is_call, quote.open_interest,
                             quote.bid, quote.ask, quote.last, quote.volume, quote.iv]
                            for quote in quotes
                        ],
                    )
                if allow_stale or market_time - last >= STRIKE_SNAPSHOT_EVERY_SECONDS:
                    connection.executemany(
                        "INSERT OR REPLACE INTO atas_gex_strikes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            [market_ts, symbol, row["strike"], row["call_oi"], row["put_oi"],
                             row["call_gex"], row["put_gex"], row["dex"], row["vex"], row["cex"]]
                            for row in exposure["strikes"]
                        ],
                    )
                    self._last_strikes[symbol] = market_time
        self._last_recorded[symbol] = market_time
        return True

    async def run(self, symbols: tuple[str, ...] = RECORD_SYMBOLS, interval: float = POLL_SECONDS) -> None:
        while True:
            for symbol in symbols:
                try:
                    await self.get(symbol, force=True)
                    self.last_error = None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # keep recording other symbols / next cycle
                    self.last_error = str(exc)
                    logger.exception("Error en el grabador ATAS en vivo (%s).", symbol)
            await asyncio.sleep(interval)


def recorder_enabled() -> bool:
    return os.getenv("ATAS_LIVE_RECORDER", "1").strip() not in ("0", "false", "no", "")


async def record_daily_snapshot(
    symbol: str = "ES", provider: Optional[AtasLiveProvider] = None, db_path: Optional[Path] = None
) -> dict[str, Any]:
    """One end-of-day snapshot (levels, strikes and raw chain), even after the close."""
    service = AtasLiveService(provider, record=False, db_path=db_path)
    snapshot = await service.provider.collect(symbol)
    dashboard = await asyncio.to_thread(build_dashboard, snapshot)
    quotes = snapshot.get("option_quotes") or []
    recorded = service.record_snapshot(dashboard, quotes=quotes, allow_stale=True, kind="daily")
    exposure = dashboard.get("exposure") or {}
    return {
        "recorded": recorded,
        "connected": dashboard.get("connected"),
        "options": len(quotes),
        "gamma_flip": exposure.get("gamma_flip"),
        "regime": exposure.get("regime"),
        "regime_confidence": exposure.get("regime_confidence"),
        "errors": dashboard.get("errors"),
    }
