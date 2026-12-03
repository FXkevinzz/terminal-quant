"""
Robust client and importer for GEX Levels API and browser JSON exports.
Features:
- Splits requests into <= 31 day windows.
- Paginates with next_cursor (up to 1,000 rows/page).
- Rate limiter: <= 20 requests/minute with exponential backoff.
- Bearer token authentication from environment variable only.
- Strict point-in-time raw storage anti-lookahead.
- Resumes browser export (up to 10,000 rows with continuation cursor).
"""

from datetime import date, timedelta
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Generator, List, Optional, Tuple
import requests

from app.ingest.gex_levels_parser import GexLevelsV4Snapshot, parse_gex_levels_v4_line
from app.storage.db import save_raw_snapshot


MAX_DAYS_PER_WINDOW = 31
MAX_REQUESTS_PER_MINUTE = 20
MIN_SECONDS_BETWEEN_CALLS = 60.0 / MAX_REQUESTS_PER_MINUTE  # 3.0s


class GexLevelsClient:
    def __init__(
        self,
        api_token: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.api_token = api_token or os.getenv("GEX_LEVELS_API_KEY", "")
        self.base_url = (base_url or os.getenv("GEX_LEVELS_BASE_URL", "https://gexlevels.com/api")).rstrip("/")
        self.last_call_timestamp: float = 0.0

    def _wait_for_rate_limit(self):
        elapsed = time.time() - self.last_call_timestamp
        if elapsed < MIN_SECONDS_BETWEEN_CALLS:
            time.sleep(MIN_SECONDS_BETWEEN_CALLS - elapsed)
        self.last_call_timestamp = time.time()

    def _split_into_windows(self, start_date: date, end_date: date) -> List[Tuple[date, date]]:
        """
        Splits date range into chunks of at most 31 days.
        End date is EXCLUDED as per GEX Levels API contract.
        """
        windows = []
        cur_start = start_date
        while cur_start < end_date:
            cur_end = min(cur_start + timedelta(days=MAX_DAYS_PER_WINDOW), end_date)
            windows.append((cur_start, cur_end))
            cur_start = cur_end
        return windows

    def fetch_window(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetches a single page of levels from GET /backtest/levels.
        """
        if not self.api_token:
            raise ValueError("GEX Levels API token not configured. Set GEX_LEVELS_API_KEY in .env.")

        self._wait_for_rate_limit()

        url = f"{self.base_url}/backtest/levels"
        params = {
            "symbol": symbol,
            "start": start_date.isoformat(),
            "end": end_date.isoformat(),
        }
        if cursor:
            params["cursor"] = cursor

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Accept": "application/json",
        }

        # Up to 3 retries with exponential backoff
        for attempt in range(3):
            try:
                response = requests.get(url, params=params, headers=headers, timeout=20)
                if response.status_code == 429:
                    wait_time = (2 ** attempt) * 5
                    time.sleep(wait_time)
                    continue
                response.raise_for_status()
                payload = response.json()

                # Save raw snapshot inmediately
                save_raw_snapshot(
                    source="gex_levels",
                    identifier=f"{symbol}_{start_date}_{end_date}_{cursor or 'start'}",
                    payload=response.text,
                )
                return payload
            except requests.RequestException as e:
                if attempt == 2:
                    raise RuntimeError(f"GEX Levels API request failed after 3 attempts: {e}")
                time.sleep((2 ** attempt) * 2)

        return {}

    def fetch_range(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Fetches an entire date range across <= 31 day windows and cursor pagination.
        Yields individual observation dicts/records.
        """
        windows = self._split_into_windows(start_date, end_date)
        for w_start, w_end in windows:
            cursor = None
            while True:
                page_data = self.fetch_window(symbol, w_start, w_end, cursor=cursor)
                records = page_data.get("data", page_data.get("levels", []))
                for rec in records:
                    yield rec

                cursor = page_data.get("next_cursor")
                if not cursor:
                    break


class BrowserExportImporter:
    """
    Parses and ingests JSON exports downloaded directly from the GEX Levels browser interface.
    The browser export stops at 10,000 observations and preserves the continuation cursor.
    """

    @staticmethod
    def load_json_file(file_path: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Loads a browser JSON export file.
        Returns: (records, next_cursor)
        """
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Save raw copy in raw storage
        save_raw_snapshot("gex_browser_export", file_path.stem, raw_text)

        data = json.loads(raw_text)
        if isinstance(data, list):
            return data, None
        elif isinstance(data, dict):
            records = data.get("data", data.get("levels", []))
            next_cursor = data.get("next_cursor")
            return records, next_cursor
        else:
            raise ValueError(f"Unsupported JSON export structure in {file_path}")

    @staticmethod
    def parse_snapshots(records: List[Any]) -> List[GexLevelsV4Snapshot]:
        """
        Converts raw JSON records or pipe lines into validated GexLevelsV4Snapshot models.
        """
        snapshots = []
        for rec in records:
            if isinstance(rec, str):
                snapshots.append(parse_gex_levels_v4_line(rec))
            elif isinstance(rec, dict):
                # If dict contains pipe string in 'raw' or 'line'
                if "line" in rec:
                    snapshots.append(parse_gex_levels_v4_line(rec["line"]))
                elif "raw" in rec:
                    snapshots.append(parse_gex_levels_v4_line(rec["raw"]))
        return snapshots
