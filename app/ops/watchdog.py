"""Watchdog of the automatic pieces: tells Telegram when something fails, and when it recovers.

Run every 15 minutes by the task "TradingQuant - Vigilante" (scripts.watchdog).
Each check returns problems as ``{key: message}``; the state file remembers
the open ones, so a problem is announced once and its recovery once.

Checks (New York time, weekdays):

* every "TradingQuant - …" scheduled task: last result is an error code;
* session 09:35–16:00: the recorder wrote a GEX snapshot in the last 5 minutes
  (otherwise ATAS is closed or the recorder stopped);
* pre-market sent today, from 09:35;
* narrative sent today, from 13:35 (this computer's clock);
* session review of the day sent, from 18:45 (this computer's clock);
* the nightly maintenance ran in the last 30 hours.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
TASK_PREFIX = "TradingQuant - "
# Task Scheduler codes that are not failures: 0 ok, 0x41301 running, 0x41303 never run, 0x41325 queued.
OK_RESULTS = {0, 267009, 267011, 267045}
RECORDER_MAX_MINUTES = 5


@dataclass
class TaskInfo:
    name: str
    state: str
    last_result: int
    last_run: Optional[datetime]


def quality_dir() -> Path:
    from app.ops.data_quality import quality_report_dir

    return quality_report_dir()


def read_tasks() -> list[TaskInfo]:
    """The project's scheduled tasks (Windows). Empty list if PowerShell is unavailable."""
    script = (
        f"Get-ScheduledTask -TaskName '{TASK_PREFIX}*' | ForEach-Object {{ $i = $_ | Get-ScheduledTaskInfo; "
        "'{0}|{1}|{2}|{3}' -f $_.TaskName, $_.State, $i.LastTaskResult, $i.LastRunTime.ToString('o') }"
    )
    try:
        done = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    tasks = []
    for line in done.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 4:
            continue
        try:
            last_run = datetime.fromisoformat(parts[3])
        except ValueError:
            last_run = None
        try:
            result = int(parts[2])
        except ValueError:
            continue
        tasks.append(TaskInfo(parts[0], parts[1], result, last_run))
    return tasks


def task_problems(tasks: list[TaskInfo]) -> dict[str, str]:
    out = {}
    for task in tasks:
        if task.last_result not in OK_RESULTS:
            short = task.name.removeprefix(TASK_PREFIX)
            out[f"task:{short}"] = (f"La tarea «{short}» terminó con error (código {task.last_result}, "
                                    f"{task.last_run:%d-%m %H:%M} hora local). Mira su log en data/clean/quality.")
    return out


def _marker(name: str, folder: Path) -> Optional[str]:
    path = folder / name
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def recorder_minutes(now: datetime, db_path: Optional[Path] = None) -> Optional[float]:
    """Minutes since the last GEX snapshot; None if unknown (no file, or the recorder holds it = writing)."""
    import duckdb

    from app.quant.atas_live import live_db_path

    path = db_path or live_db_path()
    if not path.exists():
        return None
    try:
        with duckdb.connect(str(path), read_only=True) as connection:
            last = connection.execute("SELECT max(recorded_at) FROM atas_gex_levels").fetchone()[0]
    except Exception:
        return None
    if last is None:
        return None
    return (now - last.replace(tzinfo=timezone.utc)).total_seconds() / 60


def schedule_problems(now: datetime, folder: Path, recorder_age: Optional[float],
                      local_now: Optional[datetime] = None) -> dict[str, str]:
    ny = now.astimezone(NEW_YORK)
    local = local_now or now.astimezone()
    out: dict[str, str] = {}
    if ny.weekday() >= 5:
        return out
    today_ny, today_local = ny.date().isoformat(), local.date().isoformat()
    if time(9, 35) <= ny.time() <= time(16, 0) and recorder_age is not None and recorder_age > RECORDER_MAX_MINUTES:
        out["recorder"] = (f"El grabador no guarda datos desde hace {recorder_age:.0f} min: ¿ATAS cerrado, "
                           "desconectado o sin Options Board? Sin grabación tampoco hay alertas de señal.")
    if ny.time() >= time(9, 35) and _marker("brief_last_sent.txt", folder) != today_ny:
        out["brief"] = "El premercado de hoy no se envió. Envíalo desde la web (Home → Premercado)."
    if local.time() >= time(13, 35) and _marker("narrative_last_sent.txt", folder) != today_local:
        out["narrative"] = "La narrativa del día no se envió (tarea de las 12:30). Mira narrative.log."
    if local.time() >= time(18, 45) and _marker("review_last_sent.txt", folder) != today_ny:
        out["review"] = "La revisión de la sesión de hoy no se envió (tarea de las 18:00). Mira review.log."
    log = folder / "maintenance.log"
    if log.exists():
        age = (now - datetime.fromtimestamp(log.stat().st_mtime, timezone.utc)) / timedelta(hours=1)
        if age > 30:
            out["maintenance"] = (f"El mantenimiento diario no corre desde hace {age:.0f} h: "
                                  "los datos históricos y la volatilidad se quedan viejos.")
    return out


def state_path() -> Path:
    return quality_dir() / "watchdog_state.json"


def diff(previous: Mapping[str, str], current: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    new = {k: v for k, v in current.items() if k not in previous}
    solved = {k: v for k, v in previous.items() if k not in current}
    return new, solved


def format_message(new: Mapping[str, str], solved: Mapping[str, str]) -> str:
    lines = []
    if new:
        lines.append("🚨 VIGILANTE: algo falla en la automatización")
        lines += [f"• {message}" for message in new.values()]
    if solved:
        if lines:
            lines.append("")
        lines.append("✅ Resuelto")
        lines += [f"• {message}" for message in solved.values()]
    return "\n".join(lines)


def check(now: Optional[datetime] = None, folder: Optional[Path] = None,
          tasks: Optional[list[TaskInfo]] = None, recorder_age: Optional[float] = -1.0) -> dict[str, str]:
    now = now or datetime.now(timezone.utc)
    folder = folder or quality_dir()
    problems = task_problems(read_tasks() if tasks is None else tasks)
    age = recorder_minutes(now) if recorder_age == -1.0 else recorder_age
    problems.update(schedule_problems(now, folder, age))
    return problems


def run(now: Optional[datetime] = None, send: Optional[Callable[[str], int]] = None,
        store: Optional[Path] = None, problems: Optional[dict[str, str]] = None) -> tuple[str, dict[str, str]]:
    """Check, send what changed, keep the state. Returns (message sent or '', open problems)."""
    now = now or datetime.now(timezone.utc)
    store = store or state_path()
    try:
        previous = json.loads(store.read_text(encoding="utf-8")).get("open", {})
    except (OSError, ValueError):
        previous = {}
    current = check(now) if problems is None else problems
    new, solved = diff(previous, current)
    message = format_message(new, solved) if (new or solved) else ""
    if message:
        if send is None:
            from app.notifications.telegram_service import send_telegram_message as send
        send(message)  # raises if Telegram is down: the state is not saved, so it is retried
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"checked_at": now.isoformat(), "open": current}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    return message, current

