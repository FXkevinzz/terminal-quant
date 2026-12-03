"""
Tests for Automated Diff, Briefing Workflow (draft -> approved -> sent) and Exporters.
"""

from app.briefing.diff import compute_briefing_diff
from app.briefing.exporter import BriefingExporter
from app.briefing.generator import BriefingGenerator
from app.briefing.workflow import BriefingWorkflow
from tests.fixtures.golden_regimes import get_golden_normal_regime
from tests.fixtures.sample_briefing_context import get_golden_briefing_context_20261106


def test_briefing_diff_detects_shifts_and_wall_migrations():
    prev_ctx = get_golden_normal_regime()          # SPX 7485, CW 7500, PW 7450, VIX 14.5
    curr_ctx = get_golden_briefing_context_20261106()  # SPX 7366, CW 7475, PW 7350, VIX 27.0

    diff = compute_briefing_diff(prev_ctx, curr_ctx)

    assert diff.regime_changed is True
    assert diff.previous_regime == "positive"
    assert diff.current_regime == "negative"
    assert diff.vix_delta == 12.5  # 27.0 - 14.5
    assert diff.bias_score_delta == -45  # 0 - 45
    assert len(diff.flags_added) > 0

    # Wall migrations for SPX
    spx_migrations = [m for m in diff.wall_migrations if m.instrument == "SPX"]
    assert len(spx_migrations) >= 2
    cw_m = next(m for m in spx_migrations if m.wall_type == "Call Wall")
    assert cw_m.previous_price == 7500.0
    assert cw_m.current_price == 7475.0
    assert cw_m.delta == -25.0

    md = diff.to_markdown()
    assert "Diff vs Briefing Anterior" in md
    assert "Gamma cambió de `positive` a `negative`" in md
    assert "7.500 → **7.475** (-25 pts)" in md


def test_workflow_lifecycle_transitions():
    ctx = get_golden_briefing_context_20261106()
    gen = BriefingGenerator()
    gen.generate(ctx, use_llm=False)  # Saved to SQLite in draft

    wf = BriefingWorkflow()
    status = wf.get_briefing_status(ctx.report_id)
    assert status["status"] == "draft"

    # 1. Mark reviewed
    ok_rev = wf.mark_reviewed(ctx.report_id, user="trader")
    assert ok_rev is True
    assert wf.get_briefing_status(ctx.report_id)["status"] == "reviewed"

    # 2. Approve
    ok_app = wf.approve_briefing(ctx.report_id, user="trader")
    assert ok_app is True
    assert wf.get_briefing_status(ctx.report_id)["status"] == "approved"

    # 3. Mark sent
    ok_sent = wf.mark_sent(ctx.report_id, channel="telegram")
    assert ok_sent is True
    assert wf.get_briefing_status(ctx.report_id)["status"] == "sent"


def test_telegram_and_html_exporters():
    ctx = get_golden_briefing_context_20261106()
    gen = BriefingGenerator()
    res = gen.generate(ctx, use_llm=False)

    # 1. Telegram messages
    messages = BriefingExporter.to_telegram_messages(ctx, unreviewed_flag=True)
    assert len(messages) == 2
    assert "SIN REVISAR" in messages[0]
    assert len(messages[0]) < 4000
    assert len(messages[1]) < 4000
    assert "NIVEL MAESTRO" in messages[0]
    assert "SPX" in messages[1]

    # 2. HTML document
    html = BriefingExporter.to_html_document(res["full_markdown"], title="Briefing 2026-11-06")
    assert "<!DOCTYPE html>" in html
    assert "BRF-20261106-PRE-001" in html
    assert "#0d1117" in html  # Dark terminal theme styling
