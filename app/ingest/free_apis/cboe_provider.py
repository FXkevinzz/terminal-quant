"""Public delayed SPX options data from Cboe."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
import re
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import requests


CBOE_SPX_OPTIONS_URL = (
    "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
)
NEW_YORK = ZoneInfo("America/New_York")
OSI_OPTION_PATTERN = re.compile(
    r"^(?P<root>SPX[A-Z]{0,3})(?P<expiry>\d{6})(?P<right>[CP])(?P<strike>\d{8})$"
)
CACHE_TTL_SECONDS = 300


class CboeProviderError(RuntimeError):
    """Raised when Cboe data is unavailable or does not match the expected schema."""


@dataclass(frozen=True)
class OptionsFlowSummary:
    symbol: str
    expiry: date
    max_pain: float
    call_open_interest: int
    put_open_interest: int
    strike_count: int
    contract_count: int
    fetched_at: datetime
    source_timestamp: str | None
    source: str = "Cboe delayed quotes"


def _parse_contract(option: Any) -> tuple[date, str, float]:
    if not isinstance(option, str):
        raise CboeProviderError("Cboe option contract symbol must be a string.")
    normalized = option.strip().replace(" ", "")
    match = OSI_OPTION_PATTERN.fullmatch(normalized)
    if match is None:
        raise CboeProviderError(f"Unsupported Cboe option symbol: {option!r}.")

    try:
        expiry = datetime.strptime(match.group("expiry"), "%y%m%d").date()
    except ValueError as exc:
        raise CboeProviderError(f"Invalid expiration in option symbol {option!r}.") from exc
    strike = int(match.group("strike")) / 1000.0
    return expiry, match.group("right"), strike


def summarize_chain(
    payload: Any,
    *,
    as_of: date | None = None,
    fetched_at: datetime | None = None,
) -> OptionsFlowSummary:
    if not isinstance(payload, dict):
        raise CboeProviderError("Cboe response must be a JSON object.")
    data = payload.get("data")
    options = data.get("options") if isinstance(data, dict) else None
    if not isinstance(options, list) or not options:
        raise CboeProviderError("Cboe response contains no options.")

    reference_date = as_of or datetime.now(NEW_YORK).date()
    expiries: dict[date, dict[float, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"C": 0, "P": 0})
    )
    contract_symbols: set[str] = set()
    for row in options:
        if not isinstance(row, dict):
            raise CboeProviderError("Cboe option records must be JSON objects.")
        option = row.get("option")
        expiry, right, strike = _parse_contract(option)
        open_interest = row.get("open_interest")
        if (
            isinstance(open_interest, bool)
            or not isinstance(open_interest, (int, float))
            or not math.isfinite(float(open_interest))
            or open_interest < 0
            or not float(open_interest).is_integer()
        ):
            raise CboeProviderError(
                f"Invalid open_interest for option {option!r}."
            )
        if option in contract_symbols:
            raise CboeProviderError(f"Duplicate option contract {option!r}.")
        contract_symbols.add(option)
        expiries[expiry][strike][right] += int(open_interest)

    valid_expiries = [expiry for expiry in expiries if expiry >= reference_date]
    if not valid_expiries:
        raise CboeProviderError("Cboe chain contains no unexpired SPX options.")
    selected_expiry = min(valid_expiries)
    strikes = expiries[selected_expiry]
    candidates = sorted(strikes)

    def payout(settlement: float) -> int:
        return sum(
            call_oi * max(settlement - strike, 0)
            + put_oi * max(strike - settlement, 0)
            for strike, open_interest in strikes.items()
            for call_oi, put_oi in [
                (open_interest["C"], open_interest["P"])
            ]
        )

    max_pain = min(candidates, key=lambda strike: (payout(strike), strike))
    return OptionsFlowSummary(
        symbol="SPX",
        expiry=selected_expiry,
        max_pain=max_pain,
        call_open_interest=sum(item["C"] for item in strikes.values()),
        put_open_interest=sum(item["P"] for item in strikes.values()),
        strike_count=len(strikes),
        contract_count=sum(
            1
            for option in contract_symbols
            if _parse_contract(option)[0] == selected_expiry
        ),
        fetched_at=fetched_at or datetime.now(timezone.utc),
        source_timestamp=(
            str(payload["timestamp"]) if payload.get("timestamp") is not None else None
        ),
    )


class CboeOptionsProvider:
    """Fetch and briefly cache Cboe's anonymous delayed SPX options chain."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        cache_ttl_seconds: int = CACHE_TTL_SECONDS,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.session = session or requests.Session()
        self._cache: OptionsFlowSummary | None = None
        self._cache_expires_at = 0.0
        self._lock = threading.Lock()

    def get_summary(self, *, force_refresh: bool = False) -> OptionsFlowSummary:
        with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._cache is not None
                and now < self._cache_expires_at
            ):
                return self._cache

            try:
                response = self.session.get(
                    CBOE_SPX_OPTIONS_URL,
                    headers={"Accept": "application/json"},
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
            except requests.RequestException as exc:
                raise CboeProviderError(
                    f"Could not retrieve Cboe SPX options: {exc}"
                ) from exc
            except ValueError as exc:
                raise CboeProviderError(
                    "Cboe returned invalid JSON for the SPX options chain."
                ) from exc

            summary = summarize_chain(
                payload,
                fetched_at=datetime.now(timezone.utc),
            )
            self._cache = summary
            self._cache_expires_at = now + self.cache_ttl_seconds
            return summary
