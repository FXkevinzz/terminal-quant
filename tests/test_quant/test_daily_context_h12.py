from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.ingest import daily_context as dc
from app.quant import regime_studies as rs
from app.quant.auction import Bar

NY = ZoneInfo("America/New_York")
CBOE = "DATE,OPEN,HIGH,LOW,CLOSE\n12/01/2026,19.0,20.0,18.0,19.26\n12/02/2026,19.86,19.93,18.19,18.38\nbad,row\n"
SQUEEZE = "date,price,dix,gex\n2026-12-01,7404.2,0.466,4168246275.7\n2026-12-02,7401.26,0.454,3590415875.3\n"


def test_parsers():
    assert dc.parse_cboe(CBOE) == {date(2026, 12, 1): 19.26, date(2026, 12, 2): 18.38}
    assert dc.parse_squeeze(SQUEEZE)[date(2026, 12, 2)] == (7401.26, 3590415875.3, 0.454)


def test_import_keeps_values_of_a_failing_source(tmp_path):
    path = tmp_path / "ctx.duckdb"
    pages = {**{k: CBOE for k in ("vix", "vix9d", "vix3m")}, "squeeze": SQUEEZE}
    dc.import_context(path, download=lambda url: pages[next(k for k, u in dc.SOURCES.items() if u == url)])

    def failing(url):
        if url == dc.SOURCES["squeeze"]:
            raise OSError("offline")
        return CBOE

    with pytest.raises(dc.PartialImport):
        dc.import_context(path, download=failing)
    row = dc.load_context(path)[date(2026, 12, 2)]
    assert row["vix"] == 18.38 and row["gex"] == 3590415875.3


def _session(day, rng):
    start = datetime(day.year, day.month, day.day, 9, 30, tzinfo=NY)
    return [Bar(start + timedelta(minutes=15 * i), 100.0, 100.0 + rng, 100.0 - rng, 100.0, 1) for i in range(26)]


def test_context_days_use_the_previous_close_only():
    context = {date(2026, 3, 2): {"vix": 16.0, "vix9d": 16.0, "gex": 5e9},
               date(2026, 3, 3): {"vix": 99.0, "vix9d": 1.0, "gex": -1.0}}
    days = rs.context_days("ES", {date(2026, 3, 3): _session(date(2026, 3, 3), 1.0)}, context)
    assert days[0].gex == 5e9 and days[0].term == 1.0  # the 03-03 close is not known on 03-03


def test_h12_detects_a_planted_effect_and_outlook_line():
    days = []
    start = date(2024, 9, 2)
    for i in range(800):
        gex = float(i % 3)  # tercile 0, 1, 2
        days.append(rs.ContextDay("ES", start + timedelta(days=i), gex, 1.0, 1.2 - 0.3 * gex + (i % 7) * 0.01, 0.5))
    report = rs.evaluate_h12({"ES": days})
    cell = next(c for c in report.cells if c.predictor == "gex" and c.metric == "range_ratio")
    assert cell.passed and cell.verdict.startswith("APRUEBA")
    term_cell = next(c for c in report.cells if c.predictor == "term")
    assert term_cell.verdict.startswith("muestra insuficiente") or not term_cell.passed
    context = {date(2026, 12, 2): {"vix": 16.0, "vix9d": 15.0, "gex": 2.0}}
    line = rs.public_outlook("ES", 7000.0, context, date(2026, 12, 3), report, days)
    assert line.startswith("📊 VIX 16,0 · GEX SPX alto") and "rango típico del día" in line
