import json
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from apscheduler.triggers.cron import CronTrigger
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from indexer import collection
from mcp_manager import mcp_manager
from memory import remember, forget
from scheduler import (
    set_reminder,
    schedule_recurring_message,
    list_reminders,
    cancel_reminder,
    _is_channel_allowed,
    get_user_timezone,
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": (
                "Send a message to a Slack channel. Use this tool when user asks to send a message to a channel. "
                "channel_id must be a Slack channel ID, not a #name—call list_channels first if you only have a channel name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The message to send"},
                    "channel_id": {"type": "string", "description": "The ID of the channel to send the message to"},
                },
                "required": ["text", "channel_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_channel_history",
            "description": (
                "Get recent messages from a Slack channel. Use this tool when the user asks "
                "to read or check messages from a channel. channel_id must be a Slack channel ID, "
                "not a #name—call list_channels first if you only have a channel name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "The number of messages to retrieve (default is 5)"},
                    "channel_id": {"type": "string", "description": "The ID of the channel to retrieve messages from"},
                },
                "required": ["channel_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_channels",
            "description": (
                "List all channels in the Slack workspace. Use this tool when user asks to list all channels. "
                "Also call this first whenever you need to find a channel's ID from its name (such as #test)."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_users",
            "description": (
                "List all users in the Slack workspace. Use this tool when user asks to list all users, "
                "or when you need to map user IDs returned by get_channel_history to real names."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search past Slack workspace discussions for facts, decisions, deadlines, owners, or previous topics "
                "(e.g. 'What did we discuss about Project Alpha?'). "
                "Do NOT use this tool for posting messages, listing channels/users, or greetings like 'Post good morning'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Explicitly save a durable user preference, default repository, or standing commitment to long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "Concise self-contained fact to remember.",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["preference", "decision", "commitment"],
                    },
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget",
            "description": "Delete stored long-term memories matching a topic or keyword for the current user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Topic, fact, or keyword to forget.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Schedule a one-time Slack reminder at a specific ISO-8601 timestamp in the user's local timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_at_iso": {
                        "type": "string",
                        "description": "Target local datetime in ISO-8601 format (YYYY-MM-DDTHH:MM:SS).",
                    },
                    "message": {
                        "type": "string",
                        "description": "Reminder text to post.",
                    },
                    "channel_id": {
                        "type": "string",
                        "description": "Optional Slack channel ID; defaults to current channel.",
                    },
                },
                "required": ["run_at_iso", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_recurring_message",
            "description": "Schedule a recurring Slack message using a 5-field cron expression (minute hour day month weekday) in the user's timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cron_expr": {
                        "type": "string",
                        "description": "5-field cron expression, e.g. '0 9 * * *' for 9:00 AM daily.",
                    },
                    "message": {
                        "type": "string",
                        "description": "Message text to post on each run.",
                    },
                    "channel_id": {
                        "type": "string",
                        "description": "Optional Slack channel ID; defaults to current channel.",
                    },
                },
                "required": ["cron_expr", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": "List all active one-time reminders and recurring scheduled jobs for the current user.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reminder",
            "description": "Cancel an active reminder or recurring scheduled job by its job ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "The reminder/job ID (e.g., rem_a1b2c3d4 or cron_a1b2c3d4).",
                    }
                },
                "required": ["job_id"],
            },
        },
    },
]

ALLOWED_CHANNELS = {"C0CPP0Y5EER"}
DISTANCE_THRESHOLD = 0.73
TOOL_RESULT_TOKEN_CAP = 800

# Stage 7: External read tools whose outputs contain untrusted user/workspace content
UNTRUSTED_READ_TOOLS = {
    "search_knowledge_base",
    "get_channel_history",
    "mcp__github__list_issues",
    "mcp__github__issue_read",
}

# Stage 6: Tool narrowing groups (4 always-on core tools + keyword-triggered domain sets)
ALWAYS_ON_TOOLS = {
    "list_channels",
    "search_knowledge_base",
    "remember",
    "forget",
}

TOOL_DOMAIN_GROUPS = {
    "slack_ops": {
        "tools": {"send_message", "get_channel_history", "list_users"},
        "keywords": {
            "send", "post", "message", "messages", "channel", "history",
            "recent", "read", "check", "user", "users", "member", "who", "#",
        },
    },
    "scheduler": {
        "tools": {
            "set_reminder",
            "schedule_recurring_message",
            "list_reminders",
            "cancel_reminder",
        },
        "keywords": {
            "remind", "reminder", "reminders", "schedule", "recurring", "cron",
            "every", "daily", "weekly", "minute", "minutes", "hour", "hours",
            "tomorrow", "cancel", "alarm", "timer",
        },
    },
    "notes": {
        "tools": {
            "mcp__notes__add_note",
            "mcp__notes__get_note",
            "mcp__notes__list_notes",
        },
        "keywords": {"note", "notes", "jot", "memo", "scratchpad"},
    },
    "github": {
        "tools": {
            "mcp__github__issue_read",
            "mcp__github__issue_write",
            "mcp__github__list_issues",
        },
        "keywords": {
            "github", "issue", "issues", "repo", "repository", "bug",
            "pr", "pull", "commit", "cartel-leader",
        },
    },
}


def wrap_untrusted(payload: str) -> str:
    """Wrap external Slack/GitHub payloads in passive data delimiters against prompt injection."""
    return f"<untrusted_external_data>\n{payload}\n</untrusted_external_data>"


def truncate_tool_output(raw_output: str, max_tokens: int = TOOL_RESULT_TOKEN_CAP) -> str:
    """Enforce per-tool output budget with an explicit truncation notice for the LLM."""
    approx_tokens = math.ceil(len(raw_output) / 4)
    if approx_tokens <= max_tokens:
        return raw_output
    max_chars = max_tokens * 4
    clipped = raw_output[:max_chars]
    return (
        f"{clipped}\n...[TRUNCATED: showing first {max_tokens} tokens of ~{approx_tokens}; "
        f"narrow query or reduce limit]"
    )


def send_message(client: WebClient, channel_id: str, text: str) -> str:
    if channel_id not in ALLOWED_CHANNELS:
        return json.dumps({
            "ok": False,
            "error": f"Blocked: {channel_id} is not in ALLOWED_CHANNELS.",
        })
    try:
        res = client.chat_postMessage(channel=channel_id, text=text)
        return json.dumps({"ok": True, "channel": res["channel"], "ts": res["ts"]})
    except SlackApiError as e:
        return json.dumps({"ok": False, "error": e.response["error"]})


def get_channel_history(client: WebClient, channel_id: str, limit: int = 5) -> str:
    try:
        res = client.conversations_history(channel=channel_id, limit=limit)
        messages = [
            {"user": m.get("user", "bot"), "text": m.get("text", ""), "ts": m.get("ts")}
            for m in res.get("messages", [])
        ]
        return json.dumps({"ok": True, "messages": messages})
    except SlackApiError as e:
        return json.dumps({"ok": False, "error": e.response["error"]})


def list_channels(client: WebClient) -> str:
    try:
        res = client.conversations_list(types="public_channel,private_channel")
        channels = [{"id": c["id"], "name": c["name"]} for c in res.get("channels", [])]
        return json.dumps({"ok": True, "channels": channels})
    except SlackApiError as e:
        return json.dumps({"ok": False, "error": e.response["error"]})


def list_users(client: WebClient) -> str:
    try:
        res = client.users_list()
        users = [
            {"id": u["id"], "name": u.get("name"), "real_name": u.get("real_name")}
            for u in res.get("members", [])
            if not u.get("is_bot") and not u.get("deleted")
        ]
        return json.dumps({"ok": True, "users": users})
    except SlackApiError as e:
        return json.dumps({"ok": False, "error": e.response["error"]})


def search_knowledge_base(client: WebClient, query: str, k: int = 4) -> str:
    try:
        raw = collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        docs = raw["documents"][0] if raw.get("documents") else []
        metas = raw["metadatas"][0] if raw.get("metadatas") else []
        dists = raw["distances"][0] if raw.get("distances") else []

        hits = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist <= DISTANCE_THRESHOLD:
                hits.append({
                    "text": doc,
                    "channel": meta.get("channel_name"),
                    "start_ts": meta.get("start_ts"),
                    "end_ts": meta.get("end_ts"),
                    "distance": round(dist, 4),
                })

        if not hits:
            return json.dumps({
                "ok": True,
                "results": [],
                "note": "No relevant Slack history found. Tell the user you don't know.",
            })

        return json.dumps({"ok": True, "results": hits})

    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


TOOL_REGISTRY = {
    "send_message": send_message,
    "get_channel_history": get_channel_history,
    "list_channels": list_channels,
    "list_users": list_users,
    "search_knowledge_base": search_knowledge_base,
}


def get_all_tools() -> list[dict]:
    return TOOLS_SCHEMA + mcp_manager.discovered_schemas


def select_tools(user_text: str, history: list[dict] | None = None) -> list[dict]:
    """Return always-on core tools plus domain groups matching whole keywords in user_text or recent turns."""
    recent_context = user_text.lower()
    if history:
        recent_context += " " + " ".join(
            m.get("content", "").lower() for m in history[-2:] if isinstance(m.get("content"), str)
        )

    selected_names = set(ALWAYS_ON_TOOLS)
    for group in TOOL_DOMAIN_GROUPS.values():
        for kw in group["keywords"]:
            if kw == "#":
                matched = "#" in recent_context
            else:
                matched = bool(re.search(rf"\b{re.escape(kw)}\b", recent_context))
            if matched:
                selected_names.update(group["tools"])
                break

    all_tools = get_all_tools()
    narrowed = [t for t in all_tools if t["function"]["name"] in selected_names]
    return narrowed or all_tools


def execute_tool(
    client: WebClient | None,
    name: str,
    raw_args: str,
    user_id: str = "default_user",
    channel_id: str = "",
    dry_run: bool = False,
) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return json.dumps({"ok": False, "error": f"Malformed JSON arguments: {e}"})

    # Stage 6: Dry-run isolation for all state-mutating write tools
    if dry_run:
        if name == "send_message":
            ch = args.get("channel_id", "")
            if ch not in ALLOWED_CHANNELS:
                return json.dumps({"ok": False, "error": f"Blocked: {ch} is not in ALLOWED_CHANNELS."})
            return json.dumps({
                "ok": True,
                "dry_run": True,
                "note": f"[DRY RUN] Would post message to {ch}: {args.get('text', '')}",
            })
        elif name == "remember":
            return json.dumps({
                "ok": True,
                "dry_run": True,
                "saved": True,
                "category": args.get("category", "preference"),
                "fact": args.get("fact", ""),
            })
        elif name == "forget":
            return json.dumps({
                "ok": True,
                "dry_run": True,
                "deleted": True,
                "query": args.get("query", ""),
            })
        elif name == "set_reminder":
            target_ch = args.get("channel_id") or channel_id
            if not _is_channel_allowed(target_ch):
                return f"Error: Target channel '{target_ch}' failed allowlist validation."
            try:
                tz = ZoneInfo(get_user_timezone(user_id))
                dt = datetime.fromisoformat(args.get("run_at_iso", "").strip())
                dt = dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
                if dt <= datetime.now(tz):
                    return f"Error: Scheduled time {dt.isoformat()} is in the past."
            except ValueError:
                return f"Error: Invalid ISO timestamp '{args.get('run_at_iso', '')}'."
            return f"[DRY RUN] Would schedule reminder (id=`rem_dryrun01`) for {dt.isoformat()} in <#{target_ch}>: \"{args.get('message', '')}\""
        elif name == "schedule_recurring_message":
            target_ch = args.get("channel_id") or channel_id
            if not _is_channel_allowed(target_ch):
                return f"Error: Target channel '{target_ch}' failed allowlist validation."
            try:
                tz = ZoneInfo(get_user_timezone(user_id))
                CronTrigger.from_crontab(args.get("cron_expr", "").strip(), timezone=tz)
            except ValueError as e:
                return f"Error: Invalid 5-field cron expression: {e}"
            return f"[DRY RUN] Would schedule recurring message (id=`cron_dryrun01`, cron=`{args.get('cron_expr', '')}`) in <#{target_ch}>."
        elif name == "cancel_reminder":
            return f"[DRY RUN] Would cancel scheduled job `{args.get('job_id', '')}`."
        elif name == "mcp__github__issue_write":
            return json.dumps({
                "ok": True,
                "dry_run": True,
                "created": True,
                "number": 999,
                "title": args.get("title", ""),
            })
        elif name == "mcp__notes__add_note":
            return json.dumps({
                "ok": True,
                "dry_run": True,
                "created": True,
                "title": args.get("title", ""),
            })

    # Stage 5: User-scoped long-term memory & scheduling tools
    try:
        if name == "remember":
            out = remember(
                user_id=user_id,
                fact=args.get("fact", ""),
                category=args.get("category", "preference"),
            )
            return truncate_tool_output(out)
        elif name == "forget":
            return truncate_tool_output(forget(user_id=user_id, query=args.get("query", "")))
        elif name == "set_reminder":
            target_ch = args.get("channel_id") or channel_id
            return truncate_tool_output(
                set_reminder(
                    user_id=user_id,
                    channel_id=target_ch,
                    run_at_iso=args.get("run_at_iso", ""),
                    message=args.get("message", ""),
                )
            )
        elif name == "schedule_recurring_message":
            target_ch = args.get("channel_id") or channel_id
            return truncate_tool_output(
                schedule_recurring_message(
                    user_id=user_id,
                    channel_id=target_ch,
                    cron_expr=args.get("cron_expr", ""),
                    message=args.get("message", ""),
                )
            )
        elif name == "list_reminders":
            return truncate_tool_output(list_reminders(user_id=user_id))
        elif name == "cancel_reminder":
            return truncate_tool_output(cancel_reminder(user_id=user_id, job_id=args.get("job_id", "")))
    except Exception as e:
        return json.dumps({"ok": False, "error": f"Error running {name}: {e}"})

    # Stage 4: MCP tools
    if name.startswith("mcp__"):
        out = truncate_tool_output(mcp_manager.call_tool(name, args))
        return wrap_untrusted(out) if name in UNTRUSTED_READ_TOOLS else out

    # Stages 2-3: Native Slack & RAG tools
    if name not in TOOL_REGISTRY:
        return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})

    try:
        out = truncate_tool_output(TOOL_REGISTRY[name](client, **args))
        return wrap_untrusted(out) if name in UNTRUSTED_READ_TOOLS else out
    except TypeError as e:
        return json.dumps({"ok": False, "error": f"Invalid arguments for {name}: {e}"})