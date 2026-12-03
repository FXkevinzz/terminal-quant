"""
Workflow and Lifecycle Manager for Briefings.
Transitions:
draft -> reviewed -> approved -> sent (or failed_validation)
Audits all transitions, user actions, manual overrides, and auto-approval timeouts.
"""

from datetime import datetime, timezone
import json
import sqlite3
from typing import Any, Dict, Optional, Tuple
from app.storage.db import SQLITE_DB_PATH


class BriefingWorkflow:
    def __init__(self, db_path: str = str(SQLITE_DB_PATH)):
        self.db_path = db_path

    def _log_audit(self, event_type: str, report_id: str, user: str, details: Dict[str, Any]):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO audit_log (timestamp, event_type, report_id, user, details)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now, event_type, report_id, user, json.dumps(details, ensure_ascii=False)),
            )
            conn.commit()

    def get_briefing_status(self, report_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(
                "SELECT report_id, generated_at, status, reviewed_by, approved_at, sent_at FROM briefings WHERE report_id = ?",
                (report_id,),
            )
            row = cur.fetchone()
            if row:
                return dict(row)
            return None

    def mark_reviewed(
        self,
        report_id: str,
        user: str,
        manual_overrides: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Transitions briefing from draft to reviewed.
        """
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE briefings SET status = 'reviewed', reviewed_by = ? WHERE report_id = ? AND status = 'draft'",
                (user, report_id),
            )
            if cur.rowcount == 0:
                return False
            conn.commit()

        self._log_audit(
            event_type="REVIEWED",
            report_id=report_id,
            user=user,
            details={"manual_overrides": manual_overrides or {}},
        )
        return True

    def approve_briefing(self, report_id: str, user: str) -> bool:
        """
        Transitions briefing to approved. Prohibits approval if failed_validation.
        """
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                UPDATE briefings
                SET status = 'approved', approved_at = ?
                WHERE report_id = ? AND status IN ('draft', 'reviewed')
                """,
                (now, report_id),
            )
            if cur.rowcount == 0:
                return False
            conn.commit()

        self._log_audit(
            event_type="APPROVED",
            report_id=report_id,
            user=user,
            details={"approved_at": now},
        )
        return True

    def mark_sent(self, report_id: str, channel: str = "telegram", auto_flag: bool = False) -> bool:
        """
        Transitions briefing to sent.
        """
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE briefings SET status = 'sent', sent_at = ? WHERE report_id = ?",
                (now, report_id),
            )
            if cur.rowcount == 0:
                return False
            conn.commit()

        self._log_audit(
            event_type="SENT",
            report_id=report_id,
            user="system" if auto_flag else "trader",
            details={"channel": channel, "unreviewed_auto_sent": auto_flag},
        )
        return True

    def check_timeout_auto_send(
        self,
        report_id: str,
        timeout_minutes: int = 15,
    ) -> Tuple[bool, str]:
        """
        If timeout is exceeded and briefing remains in draft, auto-approves
        and marks for sending with the 'SIN REVISAR' tag.
        """
        status_info = self.get_briefing_status(report_id)
        if not status_info or status_info["status"] != "draft":
            return False, "Briefing no está en estado draft o no existe."

        gen_time = datetime.fromisoformat(status_info["generated_at"])
        if gen_time.tzinfo is None:
            gen_time = gen_time.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)

        elapsed_mins = (now - gen_time).total_seconds() / 60.0
        if elapsed_mins >= timeout_minutes:
            self.approve_briefing(report_id, user="auto_timeout_system")
            self.mark_sent(report_id, channel="telegram", auto_flag=True)
            return True, f"Auto-enviado con tag 'SIN REVISAR' tras {elapsed_mins:.1f} minutos sin revisión."

        return False, f"Timeout aún no alcanzado ({elapsed_mins:.1f}/{timeout_minutes} min)."
