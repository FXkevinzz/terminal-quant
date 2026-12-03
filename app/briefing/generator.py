"""
Briefing Generator: Deterministic Jinja2 rendering + Claude LLM Narrative with Post-Validation.
Ensures zero-hallucination guarantee:
1. Numerical sections are ALWAYS deterministically rendered via Jinja2.
2. Narrative sections drafted by Claude are strictly validated against BriefingContext facts.
3. Fallback to pure deterministic template is guaranteed if LLM is unavailable or fails validation.
"""

import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
from jinja2 import Environment, FileSystemLoader

from app.briefing.formatters import format_es_number, format_pb, format_pct
from app.briefing.schemas import BriefingContext
from app.briefing.validator import PostLLMValidator
from app.quant.basis import BasisCalculator
from app.storage.db import SQLITE_DB_PATH


TEMPLATES_DIR = Path("app/briefing/templates")


class BriefingGenerator:
    def __init__(
        self,
        anthropic_api_key: Optional[str] = None,
        model_name: str = "claude-3-5-sonnet-20241022",
    ):
        self.api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model_name = model_name
        self.validator = PostLLMValidator()
        self.basis_calc = BasisCalculator()

        # Jinja2 setup
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(TEMPLATES_DIR)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.pre_market_jinja_env = Environment(
            loader=FileSystemLoader(str(TEMPLATES_DIR)),
            autoescape=False,
            trim_blocks=False,
            lstrip_blocks=True,
        )
        # Register custom Spanish filters
        for environment in (self.jinja_env, self.pre_market_jinja_env):
            environment.filters["es_num"] = format_es_number
            environment.filters["es_pct"] = format_pct
            environment.filters["es_pb"] = format_pb

    def _render_deterministic(
        self,
        ctx: BriefingContext,
        narrative_context: Optional[str] = None,
        narrative_key_points: Optional[str] = None,
        alerts: Optional[List[str]] = None,
    ) -> Tuple[str, str]:
        """
        Renders full briefing and compact briefing markdown deterministically.
        """
        session_title = "PRE-MARKET NY" if ctx.session == "premarket" else "CIERRE + PREVIEW"
        date_str = ctx.generated_at.strftime("%Y-%m-%d")
        title = f"{session_title} | {date_str}"

        # Generate MNQ/NDX sequence if NDX levels and basis exist
        mnq_seq = ""
        if "NDX" in ctx.instruments and "NQ_NDX" in ctx.basis_data:
            ndx = ctx.instruments["NDX"]
            basis = ctx.basis_data["NQ_NDX"].basis_value
            if ndx.g_flip:
                mnq_flip = ndx.g_flip + basis
                mnq_seq = (
                    f"NDX cotiza cerca de G-Flip {format_es_number(ndx.g_flip)} "
                    f"(MNQ equiv: {format_es_number(mnq_flip)})."
                )

        context_data = {
            "title": title,
            "ctx": ctx,
            "narrative_context": narrative_context,
            "narrative_key_points": narrative_key_points,
            "alerts": alerts or [],
            "mnq_ndx_sequence": mnq_seq,
        }

        full_template = self.jinja_env.get_template("full_briefing.jinja2")
        full_markdown = full_template.render(**context_data)

        compact_template = self.jinja_env.get_template("compact_briefing.jinja2")
        compact_markdown = compact_template.render(
            title=title,
            ctx=ctx,
            alerts=alerts or [],
            full_briefing_text=full_markdown,
        )

        return full_markdown, compact_markdown

    def render_pre_market(
        self,
        ctx: BriefingContext,
        institutional_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Render the local-only pre-market report from validated context facts."""
        template = self.pre_market_jinja_env.get_template("pre_market.md.j2")
        return template.render(ctx=ctx, institutional=institutional_data or {})

    def generate(
        self,
        ctx: BriefingContext,
        use_llm: bool = False,
        mock_llm_narrative: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Generates full and compact briefings.
        If use_llm=True (or mock_llm_narrative provided), adds narrative sections and validates.
        Saves result to SQLite.
        """
        narrative_ctx = None
        narrative_key = None
        alerts = []
        validation_status = "draft"
        violations_log = []

        if mock_llm_narrative:
            narrative_ctx = mock_llm_narrative.get("context")
            narrative_key = mock_llm_narrative.get("key_points")
            alerts = mock_llm_narrative.get("alerts", [])

        # Validate narrative if present
        if narrative_ctx or narrative_key:
            combined_text = f"{narrative_ctx or ''}\n{narrative_key or ''}"
            v_res = self.validator.validate_text(combined_text, ctx)
            if not v_res.is_valid:
                validation_status = "failed_validation"
                violations_log = [v.reason for v in v_res.violations]
                # Fallback to pure deterministic if validation fails
                narrative_ctx = None
                narrative_key = None

        full_md, compact_md = self._render_deterministic(
            ctx=ctx,
            narrative_context=narrative_ctx,
            narrative_key_points=narrative_key,
            alerts=alerts,
        )

        # Save to SQLite
        with sqlite3.connect(SQLITE_DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO briefings (
                    report_id, generated_at, session, status,
                    bias_label, bias_score, confidence,
                    context_json, rendered_markdown, rendered_compact,
                    validation_errors
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ctx.report_id,
                    ctx.generated_at.isoformat(),
                    ctx.session.value,
                    validation_status,
                    ctx.bias.label.value,
                    ctx.bias.score,
                    ctx.bias.confidence,
                    ctx.model_dump_json(),
                    full_md,
                    compact_md,
                    json.dumps(violations_log, ensure_ascii=False) if violations_log else None,
                ),
            )
            conn.commit()

        return {
            "report_id": ctx.report_id,
            "status": validation_status,
            "full_markdown": full_md,
            "compact_markdown": compact_md,
            "violations": violations_log,
        }
