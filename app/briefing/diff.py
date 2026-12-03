"""
Automated Diff Engine between BriefingContext snapshots.
Tracks:
- Regime shifts (gamma, term structure, VIX jumps).
- Bias changes (score delta, label change, flags added/removed).
- Wall migrations (Call Wall, Put Wall, G-Flip shifts with point deltas).
- Price level additions and deletions per instrument.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from app.briefing.formatters import format_es_number
from app.briefing.schemas import BriefingContext


@dataclass
class WallMigration:
    instrument: str
    wall_type: str  # call_wall, put_wall, g_flip
    previous_price: Optional[float]
    current_price: Optional[float]
    delta: Optional[float]
    direction: str  # subida, bajada, sin_cambio, nuevo, eliminado


@dataclass
class LevelDiff:
    instrument: str
    added_levels: List[float] = field(default_factory=list)
    removed_levels: List[float] = field(default_factory=list)


@dataclass
class BriefingDiff:
    previous_report_id: str
    current_report_id: str
    regime_changed: bool
    previous_regime: str
    current_regime: str
    vix_delta: Optional[float]
    term_structure_changed: bool
    previous_term_structure: Optional[str]
    current_term_structure: Optional[str]
    bias_score_delta: int
    bias_label_changed: bool
    previous_bias_label: str
    current_bias_label: str
    flags_added: List[str] = field(default_factory=list)
    flags_removed: List[str] = field(default_factory=list)
    wall_migrations: List[WallMigration] = field(default_factory=list)
    level_diffs: Dict[str, LevelDiff] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """
        Renders the diff as readable Markdown.
        """
        lines = [
            f"### 🔄 Diff vs Briefing Anterior (`{self.previous_report_id}`)",
            "",
        ]

        # 1. Regime & Bias shifts
        changes = []
        if self.regime_changed:
            changes.append(f"**Régimen:** Gamma cambió de `{self.previous_regime}` a `{self.current_regime}`")
        if self.vix_delta is not None and abs(self.vix_delta) >= 0.5:
            changes.append(f"**VIX:** Variación de `{self.vix_delta:+.2f}` pts")
        if self.term_structure_changed:
            changes.append(f"**Estructura VIX:** Pasó de `{self.previous_term_structure}` a `{self.current_term_structure}`")
        if self.bias_label_changed or self.bias_score_delta != 0:
            changes.append(
                f"**Sesgo:** Score `{self.bias_score_delta:+d}` pts "
                f"({self.previous_bias_label} → **{self.current_bias_label}**)"
            )
        if self.flags_added:
            changes.append(f"**Flags Nuevos:** `{'`, `'.join(self.flags_added)}`")
        if self.flags_removed:
            changes.append(f"**Flags Desactivados:** `{'`, `'.join(self.flags_removed)}`")

        if changes:
            lines.extend([f"- {c}" for c in changes])
            lines.append("")
        else:
            lines.append("- *Sin cambios en régimen macro ni sesgo.*")
            lines.append("")

        # 2. Wall Migrations
        if self.wall_migrations:
            lines.append("**Migración de Muros Clave:**")
            for m in self.wall_migrations:
                prev_str = format_es_number(m.previous_price) if m.previous_price else "—"
                curr_str = format_es_number(m.current_price) if m.current_price else "—"
                delta_str = f" ({m.delta:+.0f} pts)" if m.delta is not None else ""
                lines.append(f"- **{m.instrument} {m.wall_type.replace('_', ' ').title()}:** {prev_str} → **{curr_str}**{delta_str}")
            lines.append("")

        # 3. Levels Added / Removed
        has_level_diffs = any(ld.added_levels or ld.removed_levels for ld in self.level_diffs.values())
        if has_level_diffs:
            lines.append("**Cambios en Niveles de Soporte/Resistencia:**")
            for sym, ld in self.level_diffs.items():
                if ld.added_levels:
                    added_str = ", ".join(format_es_number(p) for p in ld.added_levels)
                    lines.append(f"- **{sym} Niveles Nuevos:** {added_str}")
                if ld.removed_levels:
                    removed_str = ", ".join(format_es_number(p) for p in ld.removed_levels)
                    lines.append(f"- **{sym} Niveles Retirados:** {removed_str}")
            lines.append("")

        return "\n".join(lines)


def compute_briefing_diff(prev: BriefingContext, curr: BriefingContext) -> BriefingDiff:
    """
    Computes deterministic diff between previous and current BriefingContext.
    """
    regime_changed = prev.regime.gamma_regime != curr.regime.gamma_regime
    vix_delta = None
    if prev.regime.vix is not None and curr.regime.vix is not None:
        vix_delta = round(curr.regime.vix - prev.regime.vix, 2)

    ts_changed = prev.regime.vix_term_structure != curr.regime.vix_term_structure
    bias_score_delta = curr.bias.score - prev.bias.score
    bias_label_changed = prev.bias.label != curr.bias.label

    prev_flags = set(prev.bias.flags)
    curr_flags = set(curr.bias.flags)
    flags_added = sorted(list(curr_flags - prev_flags))
    flags_removed = sorted(list(prev_flags - curr_flags))

    # Compare walls per instrument
    wall_migrations: List[WallMigration] = []
    all_symbols = sorted(set(prev.instruments.keys()) | set(curr.instruments.keys()))

    for sym in all_symbols:
        prev_inst = prev.instruments.get(sym)
        curr_inst = curr.instruments.get(sym)

        # Call Wall
        prev_cw = prev_inst.call_wall_major if prev_inst else None
        curr_cw = curr_inst.call_wall_major if curr_inst else None
        if prev_cw != curr_cw:
            delta = round(curr_cw - prev_cw, 2) if (prev_cw and curr_cw) else None
            dir_str = "subida" if delta and delta > 0 else "bajada" if delta else "cambio"
            wall_migrations.append(WallMigration(sym, "Call Wall", prev_cw, curr_cw, delta, dir_str))

        # Put Wall
        prev_pw = prev_inst.put_wall_major if prev_inst else None
        curr_pw = curr_inst.put_wall_major if curr_inst else None
        if prev_pw != curr_pw:
            delta = round(curr_pw - prev_pw, 2) if (prev_pw and curr_pw) else None
            dir_str = "subida" if delta and delta > 0 else "bajada" if delta else "cambio"
            wall_migrations.append(WallMigration(sym, "Put Wall", prev_pw, curr_pw, delta, dir_str))

        # G-Flip
        prev_gf = prev_inst.g_flip if prev_inst else None
        curr_gf = curr_inst.g_flip if curr_inst else None
        if prev_gf != curr_gf:
            delta = round(curr_gf - prev_gf, 2) if (prev_gf and curr_gf) else None
            dir_str = "subida" if delta and delta > 0 else "bajada" if delta else "cambio"
            wall_migrations.append(WallMigration(sym, "G-Flip", prev_gf, curr_gf, delta, dir_str))

    # Compare level sets
    level_diffs: Dict[str, LevelDiff] = {}
    for sym in all_symbols:
        prev_inst = prev.instruments.get(sym)
        curr_inst = curr.instruments.get(sym)

        prev_prices = {lvl.price for lvl in (prev_inst.resistances + prev_inst.supports)} if prev_inst else set()
        curr_prices = {lvl.price for lvl in (curr_inst.resistances + curr_inst.supports)} if curr_inst else set()

        added = sorted(list(curr_prices - prev_prices))
        removed = sorted(list(prev_prices - curr_prices))
        if added or removed:
            level_diffs[sym] = LevelDiff(instrument=sym, added_levels=added, removed_levels=removed)

    return BriefingDiff(
        previous_report_id=prev.report_id,
        current_report_id=curr.report_id,
        regime_changed=regime_changed,
        previous_regime=prev.regime.gamma_regime.value,
        current_regime=curr.regime.gamma_regime.value,
        vix_delta=vix_delta,
        term_structure_changed=ts_changed,
        previous_term_structure=prev.regime.vix_term_structure.value if prev.regime.vix_term_structure else None,
        current_term_structure=curr.regime.vix_term_structure.value if curr.regime.vix_term_structure else None,
        bias_score_delta=bias_score_delta,
        bias_label_changed=bias_label_changed,
        previous_bias_label=prev.bias.label.value,
        current_bias_label=curr.bias.label.value,
        flags_added=flags_added,
        flags_removed=flags_removed,
        wall_migrations=wall_migrations,
        level_diffs=level_diffs,
    )
