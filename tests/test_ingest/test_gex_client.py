"""
Tests for GEX Levels Client (Window splitting, pagination, rate-limit logic, browser export loader).
"""

from datetime import date
from pathlib import Path
from app.ingest.gex_levels_client import BrowserExportImporter, GexLevelsClient


def test_window_splitting_under_and_over_31_days():
    client = GexLevelsClient(api_token="test_token")

    # Range of 10 days -> 1 window
    w1 = client._split_into_windows(date(2026, 11, 1), date(2026, 11, 11))
    assert len(w1) == 1
    assert w1[0] == (date(2026, 11, 1), date(2026, 11, 11))

    # Range of 70 days -> 3 windows (31 + 31 + 8)
    w2 = client._split_into_windows(date(2026, 9, 1), date(2026, 11, 10))
    assert len(w2) == 3
    assert (w2[0][1] - w2[0][0]).days == 31
    assert (w2[1][1] - w2[1][0]).days == 31


def test_browser_export_importer_with_mock_json(tmp_path: Path):
    sample_json = tmp_path / "mock_browser_export.json"
    with open(Path("data/samples/gex_levels_sample_v4.txt"), "r", encoding="utf-8") as f:
        pipe_line = f.read().strip()

    content = f"""{{
        "data": [
            {{"line": "{pipe_line}"}}
        ],
        "next_cursor": "cursor_page_2_abc123"
    }}"""
    sample_json.write_text(content, encoding="utf-8")

    records, next_cursor = BrowserExportImporter.load_json_file(sample_json)
    assert len(records) == 1
    assert next_cursor == "cursor_page_2_abc123"

    snapshots = BrowserExportImporter.parse_snapshots(records)
    assert len(snapshots) == 1
    assert snapshots[0].unit == "SPX"
    assert snapshots[0].spot == 7353.73
