"""Discover the tools and prompts exposed by the local ATAS MCP server."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from typing import Any

from app.ingest.atas_mcp_provider import AtasMcpError, AtasMcpProvider


SEARCH_TERMS = (
    "indicator",
    "xray",
    "hedge",
    "expected_move",
    "big_trades",
    "iceberg",
    "profile",
    "markup",
    "get_chart_values",
)


def _normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _matching_terms(name: str) -> list[str]:
    normalized_name = _normalized_name(name)
    return [
        term
        for term in SEARCH_TERMS
        if _normalized_name(term) in normalized_name
    ]


async def _list_all(
    client: Any,
    method_name: str,
    result_field: str,
) -> list[Any]:
    method = getattr(client, method_name)
    items: list[Any] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()

    while True:
        result = await method(cursor=cursor) if cursor else await method()
        items.extend(getattr(result, result_field))
        next_cursor = result.next_cursor
        if not next_cursor or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    return items


def _print_tools(tools: list[Any]) -> None:
    print(f"\n=== MCP Tools ({len(tools)}) ===")
    for tool in tools:
        matches = _matching_terms(tool.name)
        match_label = f" [COINCIDE: {', '.join(matches)}]" if matches else ""
        print(f"\n- {tool.name}{match_label}")
        print(f"  Descripción: {tool.description or 'Sin descripción'}")
        print("  Parámetros aceptados:")
        print(
            json.dumps(
                tool.input_schema,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )

    matching_names = [tool.name for tool in tools if _matching_terms(tool.name)]
    print("\nHerramientas relacionadas por nombre:")
    print(", ".join(matching_names) if matching_names else "Ninguna")


def _print_prompts(prompts: list[Any]) -> None:
    print(f"\n=== MCP Prompts / Skills ({len(prompts)}) ===")
    if not prompts:
        print(
            "ATAS no anuncia prompts MCP (MCP no define una lista estándar "
            "de Skills)."
        )
        return

    for prompt in prompts:
        matches = _matching_terms(prompt.name)
        match_label = f" [COINCIDE: {', '.join(matches)}]" if matches else ""
        arguments = [
            {
                "name": argument.name,
                "description": argument.description,
                "required": argument.required,
            }
            for argument in (prompt.arguments or [])
        ]
        print(f"\n- {prompt.name}{match_label}")
        print(f"  Descripción: {prompt.description or 'Sin descripción'}")
        print("  Parámetros aceptados:")
        print(json.dumps(arguments, ensure_ascii=False, indent=2))


async def _discover() -> None:
    provider = AtasMcpProvider()
    async with provider._connected_client() as client:
        tools = await _list_all(client, "list_tools", "tools")
        prompts = await _list_all(client, "list_prompts", "prompts")

    print("Búsqueda de nombres (no distingue mayúsculas ni separadores):")
    print(", ".join(SEARCH_TERMS))
    _print_tools(tools)
    _print_prompts(prompts)


def main() -> int:
    try:
        asyncio.run(_discover())
    except AtasMcpError as exc:
        print(f"Error al consultar ATAS MCP: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
