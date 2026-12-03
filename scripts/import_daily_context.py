"""Download the public daily context (CBOE VIX curve, SqueezeMetrics SPX GEX/DIX) into DuckDB.

    python -m scripts.import_daily_context

The nightly maintenance runs it too. See app.ingest.daily_context.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    from app.ingest.daily_context import PartialImport, context_path, import_context

    try:
        counts = import_context()
    except PartialImport as exc:
        print(f"Importación parcial: {exc}. Guardado: {exc.counts}")
        return 1
    print(f"Contexto diario en {context_path()}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
