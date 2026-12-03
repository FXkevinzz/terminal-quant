"""Telegram alert when a new *operable* setup appears, without the web app.

The session recorder (``scripts.record_session``) calls ``SignalAlerter.process``
every minute with the dashboard it just read. A setup is announced once per
day (id = day + symbol + setup + direction) when:

* it passes ``live_signals.screen_setup`` (not rejected, reward/risk >= 1,
  stop outside the noise);
* its entry time is less than ``FRESH_MINUTES`` old (an old signal is history,
  not an alert).

The message carries the context that decides whether to take it: the guard
(PARAR / veda), R5 against that direction and the setup's evidence. Every
setup, operable or not, still goes to the signal ledger for the forward test.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from app.quant.auction import NEW_YORK

FRESH_MINUTES = 20
LEVELS = {"validada": "VALIDADA", "candidata": "CANDIDATA (no validada)", "sin_ventaja": "SIN VENTAJA",
          "rechazada": "RECHAZADA"}


def sent_path() -> Path:
    from app.ops.data_quality import quality_report_dir

    return quality_report_dir() / "signal_alerts_sent.json"


def _p(value: Optional[float]) -> str:
    if value is None:
        return "—"
    text = f"{value:,.2f}".replace(",", " ").replace(".", ",")
    return text[:-3] if text.endswith(",00") else text


def signal_id(day: date, symbol: str, setup: Any) -> str:
    return f"{day.isoformat()}|{symbol}|{setup.setup}|{setup.direction}"


def is_fresh(setup: Any, now: datetime, minutes: int = FRESH_MINUTES) -> bool:
    ny = now.astimezone(NEW_YORK)
    hh, mm = map(int, setup.signal_time.split(":"))
    at = datetime.combine(ny.date(), time(hh, mm), tzinfo=NEW_YORK)
    return timedelta(0) <= ny - at <= timedelta(minutes=minutes) or ny < at


def format_alert(symbol: str, setup: Any, now: datetime, no_chase: Optional[Mapping[str, Any]] = None,
                 guard: Optional[str] = None) -> str:
    long = setup.direction == "largo"
    lines = [
        f"⚡ SEÑAL {symbol} · {'▲ LARGO' if long else '▼ CORTO'} · {setup.label}",
        f"Hora {setup.signal_time} NY · {setup.status}",
        f"Entrada ~{_p(setup.entry_ref)}",
        f"Stop {_p(setup.stop)} (−{_p(setup.risk_points)} pts)",
        f"Objetivo {_p(setup.target)} (+{_p(setup.reward_points)} pts) · B/R {_p(setup.reward_risk)}",
        f"Evidencia: {LEVELS.get(setup.evidence_level, setup.evidence_level)} — {setup.evidence}",
    ]
    blocked = (no_chase or {}).get("blocked")
    if blocked and ((blocked == "largos") == long):
        lines.append(f"⚠ R5: {no_chase.get('message')}")
    if guard and guard != "OK":
        lines.append(f"⛔ Guardián: {guard} → no la tomes")
    lines.append("Alerta, no orden: el gatillo lo pones tú en el nivel.")
    return "\n".join(lines)


class SignalAlerter:
    """Builds the live signals from the recorder's dashboard and sends the new operable ones."""

    def __init__(self, db_path: Optional[Path] = None, store: Optional[Path] = None,
                 send: Optional[Callable[[str], int]] = None) -> None:
        self.db_path = db_path
        self.store = store or sent_path()
        self._send = send
        self._cache: dict[tuple[str, str], Any] = {}

    # -- inputs computed once a day (they only change with the nightly data)
    def _daily(self, name: str, symbol: str, build: Callable[[], Any]) -> Any:
        key = (f"{name}:{date.today().isoformat()}", symbol)
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def _inputs(self, symbol: str) -> dict[str, Any]:
        import duckdb

        from app.quant.auction import load_rth_sessions, run_h8
        from app.quant.live_signals import minute_bars
        from app.quant.risk_plan import build_risk_plan
        from app.quant.vwap_hvn import run_h9
        from app.storage.db import DUCKDB_PATH

        path = self.db_path or DUCKDB_PATH

        def recent():
            with duckdb.connect(str(path), read_only=True) as connection:
                rows = connection.execute(
                    "SELECT epoch(bar_timestamp), open, high, low, close, volume FROM atas_bars "
                    "WHERE symbol = ? AND bar_interval_seconds = 60 AND bar_timestamp >= now() - INTERVAL 2 DAY "
                    "ORDER BY bar_timestamp", [symbol]).fetchall()
            return minute_bars([{"time": t, "open": o, "high": h, "low": low, "close": c, "volume": v}
                                for t, o, h, low, c, v in rows])

        return {
            "studies": self._daily("studies", "*", lambda: [run_h8(path), run_h9(path)]),
            "prior": self._daily("prior", symbol, lambda: load_rth_sessions(symbol, 900, path)),
            "plan": self._daily("plan", symbol, lambda: build_risk_plan(symbol, db_path=path)),
            "recent": self._daily("recent", symbol, recent),
        }

    def _guard(self) -> Optional[str]:
        try:
            from app.quant.session_guard import guard_status, load_rules
            from app.quant.trade_journal import load_saved_items, normalize

            return guard_status(normalize(load_saved_items()), load_rules()).overall
        except Exception:
            return None

    def _sent(self, day: date) -> set[str]:
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return set(data.get("ids", [])) if data.get("day") == day.isoformat() else set()

    def _mark(self, day: date, ids: set[str]) -> None:
        self.store.parent.mkdir(parents=True, exist_ok=True)
        self.store.write_text(json.dumps({"day": day.isoformat(), "ids": sorted(ids)}), encoding="utf-8")

    def build(self, symbol: str, dashboard: Mapping[str, Any], now: Optional[datetime] = None):
        from app.quant.live_signals import build_live_signals

        inputs = self._inputs(symbol)
        return build_live_signals(symbol, dashboard, inputs["prior"], h8=inputs["studies"], plan=inputs["plan"],
                                  now=now, recent_minutes=inputs["recent"])

    def process(self, symbol: str, dashboard: Mapping[str, Any], now: Optional[datetime] = None,
                record: bool = True) -> list[str]:
        """Build, record in the ledger, and send the new operable setups. Returns the texts sent."""
        now = now or datetime.now(timezone.utc)
        signals = self.build(symbol, dashboard, now)
        if signals.session != "regular":
            return []
        if record:
            from app.quant.live_signals import record_signals

            try:
                record_signals(signals)
            except Exception:  # the web may hold the ledger right now: the next minute retries
                pass
        day = now.astimezone(NEW_YORK).date()
        sent = self._sent(day)
        fresh = [s for s in signals.setups if s.operable and is_fresh(s, now) and signal_id(day, symbol, s) not in sent]
        if not fresh:
            return []
        guard = self._guard()
        send = self._send
        if send is None:
            from app.notifications.telegram_service import send_telegram_message as send
        texts = []
        for setup in fresh:
            text = format_alert(symbol, setup, now, signals.no_chase, guard)
            send(text)  # raises if Telegram is down: not marked, retried next minute
            sent.add(signal_id(day, symbol, setup))
            self._mark(day, sent)
            texts.append(text)
        return texts
