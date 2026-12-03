"""Optional reader of the GEX Levels desktop app's local cache (no API, no licence handling).

While the app runs it keeps, in ``%APPDATA%/GEX Levels/state.json``, the last
``market-context/latest`` answer for ES and NQ, already converted from SPY and
QQQ. This module only reads that file. It is an *extra* source: the format is
not documented and the licence may end, so every failure returns ``None`` and
the pre-market goes on with the ATAS chain.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

MAX_AGE_MINUTES = 30
SOURCE = "GEX Levels (app)"


@dataclass
class ExternalLevels:
    symbol: str
    source: str
    as_of: datetime  # UTC
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    flip: Optional[float] = None
    regime: Optional[str] = None  # "positive" | "negative"
    regime_label: Optional[str] = None
    spot: Optional[float] = None
    extra: tuple[tuple[float, str], ...] = ()

    def age_minutes(self, now: Optional[datetime] = None) -> float:
        return ((now or datetime.now(timezone.utc)) - self.as_of).total_seconds() / 60

    def to_dict(self, now: Optional[datetime] = None) -> dict[str, Any]:
        return {
            "symbol": self.symbol, "source": self.source, "as_of": self.as_of.isoformat(),
            "age_minutes": round(self.age_minutes(now), 1), "call_wall": self.call_wall, "put_wall": self.put_wall,
            "flip": self.flip, "regime": self.regime, "regime_label": self.regime_label, "spot": self.spot,
            "extra": [{"price": p, "label": label} for p, label in self.extra],
        }


def state_path() -> Path:
    override = os.getenv("GEXLEVELS_APP_STATE")
    if override:
        return Path(override)
    return Path(os.getenv("APPDATA", "")) / "GEX Levels" / "state.json"


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and number > 0 else None


def parse_state(state: Mapping[str, Any], symbol: str) -> Optional[ExternalLevels]:
    cache = state.get("cache") or {}
    entry = None
    for key in (f"api:/market-context/latest?symbol={symbol}&basis=signed_flow&extended=1",
                f"api:/market-context/latest?symbol={symbol}&basis=signed_flow"):
        if isinstance(cache.get(key), Mapping):
            entry = cache[key]
            break
    if entry is None:
        return None
    value = entry.get("value") or {}
    levels = value.get("display_levels") or {}
    stamp = levels.get("timestamp") or value.get("source_snapshot_time")
    try:
        as_of = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        if not entry.get("at"):
            return None
        as_of = datetime.fromtimestamp(entry["at"] / 1000, timezone.utc)
    regime = value.get("regime") or {}
    gamma = regime.get("gamma")
    raw = value.get("raw_context_levels") or {}
    return ExternalLevels(
        symbol=symbol, source=SOURCE, as_of=as_of,
        call_wall=_number(levels.get("call_wall")), put_wall=_number(levels.get("put_wall")),
        flip=_number(levels.get("zero_dex") or raw.get("zero_dex")),
        regime="positive" if gamma == "long" else "negative" if gamma == "short" else None,
        regime_label=regime.get("label"), spot=_number(levels.get("spot")),
    )


def read_app_levels(symbol: str, now: Optional[datetime] = None, path: Optional[Path] = None,
                    max_age_minutes: float = MAX_AGE_MINUTES) -> tuple[Optional[ExternalLevels], str]:
    """(levels or None, status text). Old data counts as missing: the app is probably closed."""
    file = path or state_path()
    if not file.exists():
        return None, "app no instalada"
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
        levels = parse_state(state, symbol)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return None, f"formato no reconocido ({type(exc).__name__})"
    if levels is None:
        return None, f"sin datos de {symbol}"
    age = levels.age_minutes(now)
    if age > max_age_minutes:
        return None, f"dato viejo ({age / 60:.1f} h): abre la app GEX Levels"
    return levels, f"al día ({age:.0f} min)"
