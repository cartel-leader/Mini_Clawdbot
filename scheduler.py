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


def _expand_weekdays(field: str) -> str:
    """Rewrite standard cron weekday numbers (0 or 7 = Sunday) as names, because APScheduler counts from Monday."""
    if field == "*" or not re.fullmatch(r"[0-9*,/-]+", field):
        return field
    names = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
    days = set()
    for part in field.split(","):
        span, _, step = part.partition("/")
        if span == "*":
            first, last = 0, 6
        else:
            first, _, last = span.partition("-")
            first, last = int(first), int(last or (6 if step else first))
        if first > last or last > 7:
            raise ValueError(f"Invalid weekday '{part}'")
        days.update(day % 7 for day in range(first, last + 1, int(step or 1)))
    return ",".join(names[day] for day in sorted(days))


def make_cron_trigger(cron_expr: str, tz: ZoneInfo) -> CronTrigger:
    """Build a trigger from a 5-field cron expression that uses standard weekday numbers."""
    fields = cron_expr.split()
    if len(fields) == 5:
        fields[4] = _expand_weekdays(fields[4])
    return CronTrigger.from_crontab(" ".join(fields), timezone=tz)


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
    if not _is_channel_allowed(channel_id):
        print(f"[Scheduler BLOCKED] Invalid channel '{channel_id}' at fire time for job {job_id}.")
        return

    if _slack_client is None:
        print(f"[Scheduler ERROR] Slack client not initialized when firing job {job_id}.")
        return

    try:
        prefix = "⏰ *Reminder*" if kind == "reminder" else "🔁 *Scheduled Update*"
        _slack_client.chat_postMessage(
            channel=channel_id,
            text=f"{prefix} (for <@{user_id}>): {message_text}",
        )
        print(f"[Scheduler] Fired {kind} job {job_id} -> channel {channel_id}")
    except Exception as e:
        print(f"[Scheduler ERROR] Failed posting job {job_id}: {e}")


def set_reminder(user_id: str, channel_id: str, run_at_iso: str, message: str) -> str:
    # 1. Scheduling-time security & quota guards
    if not _is_channel_allowed(channel_id):
        return f"Error: Target channel '{channel_id}' failed allowlist validation."
    if _count_user_jobs(user_id) >= MAX_JOBS_PER_USER:
        return f"Error: You have reached the limit of {MAX_JOBS_PER_USER} active scheduled jobs."

    # 2. Parse ISO timestamp and bind the user's local ZoneInfo timezone
    tz_name = get_user_timezone(user_id)
    tz = ZoneInfo(tz_name)
    try:
        dt = datetime.fromisoformat(run_at_iso.strip())
        if dt.tzinfo is None:
            # Naive timestamp (e.g. "2026-12-08T19:35:00") -> attach user's local timezone
            dt = dt.replace(tzinfo=tz)
        else:
            # Offset-aware timestamp -> normalize to user's timezone
            dt = dt.astimezone(tz)
    except ValueError:
        return f"Error: Invalid ISO timestamp '{run_at_iso}'. Expected format YYYY-MM-DDTHH:MM:SS."

    # 3. Reject timestamps that are already in the past
    now = datetime.now(tz)
    if dt <= now:
        return f"Error: Scheduled time {dt.isoformat()} is in the past (current time: {now.isoformat()})."

    # 4. Register one-time DateTrigger job with plain JSON-serializable kwargs
    job_id = f"rem_{uuid.uuid4().hex[:8]}"
    scheduler.add_job(
        execute_scheduled_job,
        trigger=DateTrigger(run_date=dt),
        id=job_id,
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "channel_id": channel_id,
            "message_text": message,
            "kind": "reminder",
        },
        replace_existing=True,
    )

    formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    return f"Reminder scheduled (id=`{job_id}`) for {formatted_time} in <#{channel_id}>: \"{message}\""


def schedule_recurring_message(user_id: str, channel_id: str, cron_expr: str, message: str) -> str:
    # 1. Scheduling-time channel allowlist aur per-user job limit check
    if not _is_channel_allowed(channel_id):
        return f"Error: Target channel '{channel_id}' failed allowlist validation."
    if _count_user_jobs(user_id) >= MAX_JOBS_PER_USER:
        return f"Error: You have reached the limit of {MAX_JOBS_PER_USER} active scheduled jobs."

    # 2. 5-field cron expression ko user ke local ZoneInfo timezone mein parse karo
    tz_name = get_user_timezone(user_id)
    tz = ZoneInfo(tz_name)
    try:
        trigger = make_cron_trigger(cron_expr, tz)
    except ValueError as e:
        return f"Error: Invalid 5-field cron expression '{cron_expr}': {e}"

    # 3. Recurring job ko SQLite job store mein register karo (next_run_time yahin lock ho jaata hai)
    job_id = f"cron_{uuid.uuid4().hex[:8]}"
    job = scheduler.add_job(
        execute_scheduled_job,
        trigger=trigger,
        id=job_id,
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "channel_id": channel_id,
            "message_text": message,
            "kind": "recurring",
        },
        replace_existing=True,
    )

    next_run = (
        job.next_run_time.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S %Z")
        if job.next_run_time
        else "unknown"
    )
    return (
        f"Recurring schedule created (id=`{job_id}`, cron=`{cron_expr.strip()}`, tz=`{tz_name}`) "
        f"in <#{channel_id}>. Next run: {next_run}"
    )


def cancel_reminder(user_id: str, job_id: str) -> str:
    # 1. Backticks/spaces hata kar SQLite store mein job dhundo
    clean_id = job_id.strip().strip("`")
    job = scheduler.get_job(clean_id)
    if job is None:
        return f"No active job found with id `{clean_id}`."

    # 2. Ownership verify karo taaki User A, User B ka job cancel na kar sake
    if job.kwargs.get("user_id") != user_id:
        return f"Permission denied: Job `{clean_id}` belongs to another user."

    # 3. SQLite store se job hatao
    scheduler.remove_job(clean_id)
    return f"Cancelled scheduled job `{clean_id}`."