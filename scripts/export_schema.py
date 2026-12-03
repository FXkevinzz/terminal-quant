"""
Export Pydantic BriefingContext schema to docs/briefing_context.schema.json
"""

import json
from pathlib import Path
from app.briefing.schemas import BriefingContext


def main():
    schema = BriefingContext.model_json_schema()
    out_path = Path("docs/briefing_context.schema.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)
    print(f"Schema exported successfully to {out_path.resolve()}")


if __name__ == "__main__":
    main()
