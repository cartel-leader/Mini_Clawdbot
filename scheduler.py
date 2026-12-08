import os
import re
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

os.makedirs("data", exist_ok=True)
JOB_STORE_URL = "sqlite:///data/jobs.sqlite"
DEFAULT_TZ = "Asia/Kolkata"
MAX_JOBS_PER_USER = 10
MISFIRE_GRACE_SECONDS = 60

_slack_client = None
_user_tz_cache: dict[str, str] = {}

_jobstores = {"default": SQLAlchemyJobStore(url=JOB_STORE_URL)}
scheduler = BackgroundScheduler(
    jobstores=_jobstores,
    job_defaults={"misfire_grace_time": MISFIRE_GRACE_SECONDS, "coalesce": True},
)


def init_scheduler(slack_client) -> None:
    """Bind the live Slack WebClient at runtime and start the background scheduler."""
    global _slack_client
    _slack_client = slack_client
    if not scheduler.running:
        scheduler.start()
        print(f"[Scheduler] Started with SQLite store ({JOB_STORE_URL}). Active jobs: {len(scheduler.get_jobs())}")


def get_user_timezone(user_id: str) -> str:
    """Resolve user's IANA timezone from Slack profile (cached), defaulting to Asia/Kolkata."""
    if user_id in _user_tz_cache:
        return _user_tz_cache[user_id]
    if _slack_client and user_id and user_id != "default_user":
        try:
            info = _slack_client.users_info(user=user_id)
            tz = info.get("user", {}).get("tz") or DEFAULT_TZ
            ZoneInfo(tz)
            _user_tz_cache[user_id] = tz
            return tz
        except Exception:
            pass
    _user_tz_cache[user_id] = DEFAULT_TZ
    return DEFAULT_TZ


def _is_channel_allowed(channel_id: str) -> bool:
    return bool(re.match(r"^[CGD][A-Z0-9]{8,}$", channel_id or ""))


def _count_user_jobs(user_id: str) -> int:
    return sum(1 for job in scheduler.get_jobs() if job.kwargs.get("user_id") == user_id)


def list_reminders(user_id: str) -> str:
    """Reference implementation: lists active jobs owned by user_id."""
    tz = ZoneInfo(get_user_timezone(user_id))
    user_jobs = [j for j in scheduler.get_jobs() if j.kwargs.get("user_id") == user_id]
    if not user_jobs:
        return "You have no active reminders or scheduled jobs."

    lines = []
    for j in user_jobs:
        next_str = j.next_run_time.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S %Z") if j.next_run_time else "pending"
        kind = j.kwargs.get("kind", "job")
        ch = j.kwargs.get("channel_id", "")
        msg = j.kwargs.get("message_text", "")
        lines.append(f"- `{j.id}` [{kind}] -> next: {next_str} in <#{ch}>: \"{msg}\"")
    return "\n".join(lines)


def execute_scheduled_job(job_id: str, user_id: str, channel_id: str, message_text: str, kind: str) -> None:
    """
    TODO 4 (Fire-Time Safety + Execution):
    Note: Must remain a top-level function taking only JSON-serializable primitives so SQLAlchemyJobStore
    can persist it across restarts.
    1. Re-verify `_is_channel_allowed(channel_id)` at fire time; log and return if invalid.
    2. Check `_slack_client is not None`; log and return if uninitialized.
    3. Post to Slack via `_slack_client.chat_postMessage(channel=channel_id, text=...)` tagging `<@{user_id}>`.
    """
    # TODO: Implement fire-time allowlist guard and chat_postMessage call
    raise NotImplementedError("TODO 4: Implement execute_scheduled_job")


def set_reminder(user_id: str, channel_id: str, run_at_iso: str, message: str) -> str:
    """
    TODO 5 (One-Time Reminder with ZoneInfo):
    1. Validate `_is_channel_allowed(channel_id)` and `_count_user_jobs(user_id) < MAX_JOBS_PER_USER`.
    2. Load `tz = ZoneInfo(get_user_timezone(user_id))` and parse `run_at_iso` with `datetime.fromisoformat(...)`.
       Attach `tz` if `dt.tzinfo is None`, otherwise convert via `dt.astimezone(tz)`.
    3. Reject timestamps in the past (`dt <= datetime.now(tz)`).
    4. Generate `job_id = f"rem_{uuid.uuid4().hex[:8]}"` and register `execute_scheduled_job` on `scheduler`
       using `DateTrigger(run_date=dt)` and serializable `kwargs` (`job_id`, `user_id`, `channel_id`,
       `message_text`, `kind="reminder"`).
    5. Return a confirmation message containing `job_id` and formatted local run time.
    """
    # TODO: Implement validation, ZoneInfo parsing, and DateTrigger registration
    raise NotImplementedError("TODO 5: Implement set_reminder")


def schedule_recurring_message(user_id: str, channel_id: str, cron_expr: str, message: str) -> str:
    """
    TODO 6A (Recurring Cron Schedule):
    1. Validate `_is_channel_allowed(channel_id)` and `_count_user_jobs(user_id) < MAX_JOBS_PER_USER`.
    2. Build `trigger = CronTrigger.from_crontab(cron_expr.strip(), timezone=ZoneInfo(get_user_timezone(user_id)))`
       (catch `ValueError` and return a clear error message if invalid).
    3. Register `execute_scheduled_job` with `id=f"cron_{uuid.uuid4().hex[:8]}"`, `kind="recurring"`, and return
       the `job_id` plus `job.next_run_time`.
    """
    # TODO: Implement CronTrigger parsing and recurring job registration
    raise NotImplementedError("TODO 6A: Implement schedule_recurring_message")


def cancel_reminder(user_id: str, job_id: str) -> str:
    """
    TODO 6B (Ownership-Checked Cancellation):
    1. Look up `job = scheduler.get_job(clean_id)`. If None, return not-found message.
    2. Verify `job.kwargs.get("user_id") == user_id` so one user cannot cancel another user's job.
    3. Call `scheduler.remove_job(clean_id)` and confirm cancellation.
    """
    # TODO: Implement ownership verification and job removal
    raise NotImplementedError("TODO 6B: Implement cancel_reminder")