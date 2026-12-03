"""
Source Contrast Engine:
Compares quantitative levels across three distinct institutional sources:
1. Cadena Día: Options chain gamma for the front-day expiration.
2. Cadena Total: Options chain gamma across all active expiries (<= 90 days).
3. Open interest: CME open interest of the front expiration (same instrument, same points).

Applies the institutional divergence threshold:
- Verde (Green): < 0.3% difference from reference level.
- Ámbar (Amber): < 0.8% difference.
- Rojo (Red): >= 0.8% (divergent level).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Any, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ContrastCell:
    value: Optional[float]
    display: str
    diff_pct: Optional[float]
    status: str       # "green", "amber", "red", "neutral"


@dataclass
class ContrastRow:
    level_name: str
    cadena_dia: ContrastCell
    cadena_total: ContrastCell
    cme_es: ContrastCell


@dataclass
class SourceContrastResult:
    rows: List[ContrastRow]
    legend: str
    basis_note: str
    as_of: str


class SourceContrastEngine:
    @staticmethod
    def classify_divergence(val: Optional[float], ref: Optional[float]) -> Tuple[Optional[float], str]:
        if val is None or ref is None or ref == 0:
            return None, "neutral"
        diff_pct = round(abs(val - ref) / ref * 100.0, 2)
        if diff_pct < 0.3:
            return diff_pct, "green"
        elif diff_pct < 0.8:
            return diff_pct, "amber"
        else:
            return diff_pct, "red"

    def compare_sources(
        self,
        chain_summary: Any,
        cme_report: Any,
    ) -> SourceContrastResult:
        """
        Builds the complete comparison table matching Screenshot 1:
        NIVEL | CADENA DÍA | CADENA TOTAL | CME ES
        Call Wall, Major Wall, Put Wall, Max Pain, G-Flip.
        """
        # Cadena Día levels
        w_dia = getattr(chain_summary, "wall_gamma_dia", {}) or {}
        cw_dia = w_dia.get("call_wall")
        mw_dia = w_dia.get("major_wall")
        pw_dia = w_dia.get("put_wall")
        mp_dia = w_dia.get("max_pain")
        gf_dia = getattr(chain_summary, "zero_gamma_dia", None)

        # Cadena Total levels
        w_tot = getattr(chain_summary, "wall_gamma_total", {}) or {}
        cw_tot = w_tot.get("call_wall")
        mw_tot = w_tot.get("major_wall")
        pw_tot = w_tot.get("put_wall")
        mp_tot = w_tot.get("max_pain")
        gf_tot = getattr(chain_summary, "zero_gamma_total", None)

        # CME ES levels (already converted to SPX)
        cme_fd = getattr(cme_report, "front_day_summary", None)
        if cme_fd:  # same instrument and points as the chain: no basis conversion
            cw_cme = cme_fd.call_wall_es
            mw_cme = cme_fd.major_wall_es
            pw_cme = cme_fd.put_wall_es
            mp_cme = cme_fd.max_pain_es
        else:
            cw_cme = mw_cme = pw_cme = mp_cme = None

        def make_row(name: str, val_dia: Optional[float], val_tot: Optional[float], val_cme: Optional[float]) -> ContrastRow:
            # First non-None value is the reference
            ref = val_dia if val_dia is not None else (val_tot if val_tot is not None else val_cme)

            # Dia cell (always green if it is the baseline)
            c_dia = ContrastCell(
                value=val_dia,
                display=f"{val_dia:,.0f}" if val_dia else "—",
                diff_pct=0.0 if val_dia else None,
                status="neutral" if val_dia is None else "green",
            )

            # Total cell
            diff_tot, stat_tot = self.classify_divergence(val_tot, ref)
            c_tot = ContrastCell(
                value=val_tot,
                display=f"{val_tot:,.0f}" if val_tot else "—",
                diff_pct=diff_tot,
                status=stat_tot,
            )

            # CME cell
            diff_cme, stat_cme = self.classify_divergence(val_cme, ref)
            c_cme = ContrastCell(
                value=val_cme,
                display=f"{val_cme:,.0f}" if val_cme else "—",
                diff_pct=diff_cme,
                status=stat_cme,
            )

            return ContrastRow(
                level_name=name,
                cadena_dia=c_dia,
                cadena_total=c_tot,
                cme_es=c_cme,
            )

        rows = [
            make_row("Call Wall", cw_dia, cw_tot, cw_cme),
            make_row("Major Wall", mw_dia, mw_tot, mw_cme),
            make_row("Put Wall", pw_dia, pw_tot, pw_cme),
            make_row("Max Pain", mp_dia, mp_tot, mp_cme),
            make_row("G-Flip", gf_dia, gf_tot, None),
        ]

        trade_dt = getattr(cme_report, "trade_date", None) or "—"
        basis_pts = getattr(cme_report, "basis_es_spx", None)
        legend = (
            "Día y total: muros por gamma de la cadena de ATAS; la última columna, muros por open interest "
            f"(CME vía ATAS, {trade_dt}), en los mismos puntos del futuro."
        )
        basis_note = (
            f"Basis teórico futuro - índice: {basis_pts:+.1f} pts (carry r - q, no cotización del índice)"
            if basis_pts is not None else "Basis no disponible"
        )

        return SourceContrastResult(
            rows=rows,
            legend=legend,
            basis_note=basis_note,
            as_of=getattr(chain_summary, "as_of", ""),
        )
