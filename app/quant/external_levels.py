"""Levels pasted in the web from any provider, converted to ES/NQ and kept for the day.

Accepted text (one or several blocks, mixed):

* GEX Levels V4 lines: ``SPX|V=4|UNIT=SPX|...|SPOT=6850.2|CW=6900|PW=6800|REGIME=Negative_GEX|...``
* plain blocks headed by the instrument, one level per line::

      SPY
      spot 685.20
      call wall 690
      put wall 680
      flip 684.5
      hvl: 686

Conversion: SPX and SPY go to ES, NDX and QQQ to NQ, multiplying by
``future price / source spot`` taken at the moment of pasting (the live ATAS
price), so the ratio and the levels are from the same moment. ES and NQ
levels are kept as they are. A block without spot cannot be converted and is
reported, not guessed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from app.ingest.gexlevels_app import ExternalLevels

TARGET = {"SPX": "ES", "SPY": "ES", "ES": "ES", "NDX": "NQ", "QQQ": "NQ", "NQ": "NQ"}
SOURCE = "niveles pegados"
_NUMBER = r"([0-9]+(?:[.,][0-9]+)?)"
_LABELS = (
    (re.compile(r"\b(call\s*wall|cw)\b", re.I), "call_wall"),
    (re.compile(r"\b(put\s*wall|pw)\b", re.I), "put_wall"),
    (re.compile(r"\b(flip|zero\s*gamma|gamma\s*flip|zero\s*dex|hvl)\b", re.I), "flip"),
    (re.compile(r"\b(spot|precio|price|last)\b", re.I), "spot"),
)


@dataclass
class ParsedBlock:
    unit: str
    spot: Optional[float] = None
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    flip: Optional[float] = None
    regime: Optional[str] = None
    others: list[tuple[float, str]] = field(default_factory=list)


def store_path() -> Path:
    from app.ops.data_quality import quality_report_dir

    return quality_report_dir().parent / "external_levels.json"


def _num(text: str) -> float:
    return float(text.replace(",", "."))


def parse_text(text: str) -> tuple[list[ParsedBlock], list[str]]:
    """Blocks found in the pasted text and the lines that could not be read."""
    from app.ingest.gex_levels_parser import parse_gex_levels_v4_line

    blocks: list[ParsedBlock] = []
    skipped: list[str] = []
    current: Optional[ParsedBlock] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "|" in line and ("V=" in line or "CW=" in line or "SPOT=" in line):
            try:
                snap = parse_gex_levels_v4_line(line)
            except Exception:
                skipped.append(line[:60])
                continue
            regime = (snap.regime or "").lower()
            blocks.append(ParsedBlock(
                unit=snap.unit.upper(), spot=snap.spot, call_wall=snap.call_wall, put_wall=snap.put_wall,
                flip=snap.zero_dex or snap.calculate_g_flip(),
                regime="positive" if "pos" in regime else "negative" if "neg" in regime else None))
            current = None
            continue
        header = re.fullmatch(r"([A-Za-z]{2,4})\s*:?", line)
        if header and header.group(1).upper() in TARGET:
            current = ParsedBlock(unit=header.group(1).upper())
            blocks.append(current)
            continue
        match = re.search(_NUMBER + r"\s*$", line)
        if current is None or not match:
            skipped.append(line[:60])
            continue
        price = _num(match.group(1))
        label_text = line[: match.start()].strip(" :=-\t")
        for pattern, attribute in _LABELS:
            if pattern.search(label_text):
                setattr(current, attribute, price)
                break
        else:
            current.others.append((price, label_text[:24] or "nivel"))
    return blocks, skipped


def convert(block: ParsedBlock, future_price: Optional[float], now: Optional[datetime] = None) -> tuple[Optional[ExternalLevels], str]:
    target = TARGET.get(block.unit)
    if target is None:
        return None, f"{block.unit}: instrumento no reconocido"
    now = now or datetime.now(timezone.utc)
    if block.unit == target:
        factor = 1.0
    elif not block.spot:
        return None, f"{block.unit}: falta la línea 'spot' para convertir a {target}"
    elif not future_price:
        return None, f"{block.unit}: sin precio de {target} en ATAS para convertir (abre ATAS)"
    else:
        factor = future_price / block.spot
    scale = (lambda v: round(v * factor * 4) / 4 if v else None)  # noqa: E731 - one tick
    note = "" if factor == 1.0 else f" ({block.unit}→{target} ×{factor:.4f})"
    levels = ExternalLevels(
        symbol=target, source=f"{SOURCE} {block.unit}", as_of=now,
        call_wall=scale(block.call_wall), put_wall=scale(block.put_wall), flip=scale(block.flip),
        regime=block.regime, spot=scale(block.spot) if block.spot else future_price,
        extra=tuple((scale(p), label) for p, label in block.others),
    )
    return levels, f"{block.unit} → {target}{note}"


def _read_store(file: Path) -> dict[str, list[dict[str, Any]]]:
    """{day: [levels]}; understands the first format ({"day", "levels"}) too."""
    if not file.exists():
        return {}
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if "days" in payload:
        return dict(payload["days"])
    if payload.get("day"):
        return {payload["day"]: list(payload.get("levels") or [])}
    return {}


def save(levels: list[ExternalLevels], day: date, path: Optional[Path] = None) -> Path:
    """Keep every day: a new paste replaces that day's levels of the same symbol and source only."""
    file = path or store_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    days = _read_store(file)
    fresh = [lv.to_dict() for lv in levels]
    replaced = {(item["symbol"], item["source"]) for item in fresh}
    kept = [item for item in days.get(day.isoformat(), []) if (item.get("symbol"), item.get("source")) not in replaced]
    days[day.isoformat()] = kept + fresh
    payload = {"days": dict(sorted(days.items()))}
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(file)
    return file


def load_today(symbol: str, day: date, path: Optional[Path] = None) -> list[ExternalLevels]:
    """Pasted levels of ``day`` for ``symbol``."""
    items = _read_store(path or store_path()).get(day.isoformat(), [])
    return [_from_dict(item) for item in items if item.get("symbol") == symbol]


def load_history(path: Optional[Path] = None) -> dict[date, list[ExternalLevels]]:
    """Every pasted day, for the level studies."""
    return {date.fromisoformat(day): [_from_dict(item) for item in items]
            for day, items in _read_store(path or store_path()).items()}


def _from_dict(item: Mapping[str, Any]) -> ExternalLevels:
    return ExternalLevels(
        symbol=item["symbol"], source=item["source"], as_of=datetime.fromisoformat(item["as_of"]),
        call_wall=item.get("call_wall"), put_wall=item.get("put_wall"), flip=item.get("flip"),
        regime=item.get("regime"), regime_label=item.get("regime_label"), spot=item.get("spot"),
        extra=tuple((e["price"], e["label"]) for e in item.get("extra") or [] if e.get("price")),
    )
