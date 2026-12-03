"""Import closed trades from the ATAS journal (read-only MCP) into SQLite.

    python -m scripts.import_atas_journal          # import and print the analysis
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingest.atas_mcp_provider import AtasMcpProvider  # noqa: E402
from app.quant.trade_journal import analyze, enrich, load_saved_items, normalize, save_trades  # noqa: E402


async def fetch_journal() -> list[dict]:
    async with AtasMcpProvider()._connected_client() as client:
        result = await client.call_tool("journal_get_trades", {"limit": 1000})
        if getattr(result, "structured_content", None) is not None:
            payload = result.structured_content
        else:
            payload = json.loads("\n".join(getattr(b, "text", "") for b in result.content))
    return payload.get("items", [])


def main() -> int:
    items = asyncio.run(fetch_journal())
    inserted = save_trades(items)
    print(f"ATAS journal: {len(items)} trades read, {inserted} new stored.")
    report = analyze(enrich(normalize(load_saved_items())))
    overall = report["overall"]
    if overall:
        print(
            f"Analyzed {overall['trades']} futures trades: hit {overall['hit_rate']:.0%}, "
            f"mean {overall['mean_ticks']:+.1f} ticks, P&L {overall['total_pnl']:+.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
