"""Public daily market context: the VIX curve (CBOE) and the SPX GEX / DIX (SqueezeMetrics).

Sources (free, public CSV downloads, end of day):

* CBOE: VIX (1990-), VIX9D (2011-), VIX3M (2009-) closes;
* SqueezeMetrics: SPX dealer gamma exposure (GEX, $ per 1 % move) and the dark
  pool index (DIX), 2011-.

Every value belongs to the close of ``day``, so a study may only use it for the
*next* session. Stored in its own DuckDB file (``DAILY_CONTEXT_DUCKDB_PATH``) so
the web, which reads the historical database, never blocks the import.
"""

from __future__ import annotations

import csv
import io
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

import duckdb

from app.storage import db

SOURCES = {
    "vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "vix9d": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "vix3m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "squeeze": "https://squeezemetrics.com/monitor/static/DIX.csv",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_context (
    day DATE PRIMARY KEY,
    vix DOUBLE, vix9d DOUBLE, vix3m DOUBLE,
    spx DOUBLE, gex DOUBLE, dix DOUBLE
)
"""


def context_path() -> Path:
    return db._env_path("DAILY_CONTEXT_DUCKDB_PATH", db.CLEAN_DIR / "daily_context.duckdb")


def _download(url: str) -> str:
    import httpx

    with httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": "trading-quant-research/1.0"}) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.text


def parse_cboe(text: str) -> dict[date, float]:
    """CBOE index history: DATE (MM/DD/YYYY), OPEN, HIGH, LOW, CLOSE -> {day: close}."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        try:
            out[datetime.strptime(row["DATE"], "%m/%d/%Y").date()] = float(row["CLOSE"])
        except (KeyError, ValueError, TypeError):  # malformed row
            continue
    return out


def parse_squeeze(text: str) -> dict[date, tuple[float, float, float]]:
    """SqueezeMetrics DIX.csv: date, price, dix, gex -> {day: (spx, gex, dix)}."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        try:
            out[date.fromisoformat(row["date"])] = (float(row["price"]), float(row["gex"]), float(row["dix"]))
        except (KeyError, ValueError, TypeError):  # malformed row
            continue
    return out


def import_context(path: Optional[Path] = None, download: Callable[[str], str] = _download) -> dict[str, int]:
    """Download every source and upsert the table. A failing source is reported, the rest still load."""
    rows: dict[date, dict[str, float]] = {}
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    for name, url in SOURCES.items():
        try:
            text = download(url)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"[:160]
            continue
        if name == "squeeze":
            parsed = parse_squeeze(text)
            for day, (spx, gex, dix) in parsed.items():
                rows.setdefault(day, {}).update(spx=spx, gex=gex, dix=dix)
        else:
            parsed = parse_cboe(text)
            for day, close in parsed.items():
                rows.setdefault(day, {})[name] = close
        counts[name] = len(parsed)
    target = path or context_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = ("vix", "vix9d", "vix3m", "spx", "gex", "dix")
    with duckdb.connect(str(target)) as connection:
        connection.execute(SCHEMA)
        existing = {r[0]: r[1:] for r in connection.execute(f"SELECT day, {', '.join(columns)} FROM daily_context").fetchall()}
        data = []
        for day, values in rows.items():
            old = dict(zip(columns, existing.get(day, (None,) * len(columns))))
            old.update(values)  # a source that failed today keeps its stored values
            data.append((day, *[old[c] for c in columns]))
        connection.execute("DELETE FROM daily_context")
        connection.executemany(f"INSERT INTO daily_context VALUES (?, {', '.join('?' for _ in columns)})",
                               data + [(d, *v) for d, v in existing.items() if d not in rows])
    if errors:  # the sources that worked are already stored
        raise PartialImport(counts, errors)
    return counts


class PartialImport(RuntimeError):
    def __init__(self, counts: dict[str, int], errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{name}: {message}" for name, message in errors.items()))
        self.counts, self.errors = counts, errors


def load_context(path: Optional[Path] = None) -> dict[date, dict[str, Optional[float]]]:
    target = path or context_path()
    if not target.exists():
        return {}
    with duckdb.connect(str(target), read_only=True) as connection:
        rows = connection.execute("SELECT day, vix, vix9d, vix3m, spx, gex, dix FROM daily_context ORDER BY day").fetchall()
    return {r[0]: dict(zip(("vix", "vix9d", "vix3m", "spx", "gex", "dix"), r[1:])) for r in rows}
