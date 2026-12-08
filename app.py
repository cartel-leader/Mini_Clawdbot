from dotenv import load_dotenv
load_dotenv(".env", override=True)
import os
import re
import json
from indexer import start_background_indexer
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from agent import run_agent
from mcp_manager import mcp_manager
from tools import get_all_tools
from scheduler import init_scheduler


app = App(token=os.environ["SLACK_BOT_TOKEN"])
MAX_MESSAGES = 10
SYSTEM_PROMPT = (
    "You are a helpful Slack AI assistant with access to Slack tools, a workspace notes server, "
    "GitHub issue tools, long-term user memory, and task scheduling tools. Whenever the user asks to "
    "create or inspect GitHub issues, call your GitHub MCP tools (use mcp__github__issue_write with "
    "method='create' to create an issue). Resolve Slack channel names like #test to channel IDs "
    "using list_channels before calling channel-specific tools. "
    "Use `remember` and `forget` when the user explicitly asks to save or delete preferences or defaults. "
    "For reminders or recurring schedules, convert relative times (like 'in 2 minutes' or 'tomorrow 9am') "
    "into exact ISO-8601 timestamps (YYYY-MM-DDTHH:MM:SS) or 5-field cron expressions using the current "
    "local time provided in this prompt."
)

conversations = {}


@app.event("app_mention")
def handle_mention(event, say, client):
    thread_id = event.get("thread_ts") or event["ts"]
    user_id = event.get("user", "default_user")
    channel_id = event.get("channel", "")
    raw_text = event.get("text", "")
    clean_text = re.sub(r"<@[A-Z0-9]+>", "", raw_text).strip()

    if not clean_text:
        return

    history = conversations.setdefault(thread_id, [])[-MAX_MESSAGES:]
    messages_to_send = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": clean_text}]
    )

    try:
        reply = run_agent(
            client,
            messages_to_send,
            user_id=user_id,
            channel_id=channel_id,
        )
        conversations[thread_id].extend([
            {"role": "user", "content": clean_text},
            {"role": "assistant", "content": reply},
        ])
    except Exception as e:
        print(f"[ERROR] {e}")
        say(text="Sorry, something went wrong while running that request.", thread_ts=thread_id)
        return

    say(text=reply, thread_ts=thread_id)


if __name__ == "__main__":
    mcp_manager.start()
    init_scheduler(app.client)
    print(f"[Schema Cost] Total active tool schema tokens: ~{len(json.dumps(get_all_tools())) // 4}")
    start_background_indexer(app.client, interval_seconds=3600)
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()