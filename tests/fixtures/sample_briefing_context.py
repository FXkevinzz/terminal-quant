"""
Golden fixture for BriefingContext matching Friday 2026-11-06 real-world data.

The builder lives in ``app.briefing.reference_context`` so production code does
not import from the test package; this module re-exports it for the tests.
"""

from app.briefing.reference_context import (  # noqa: F401
    REFERENCE_REPORT_ID,
    get_golden_briefing_context_20261106,
)
