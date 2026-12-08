from dotenv import load_dotenv
load_dotenv(".env", override=True)
import os
import re
import json
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from indexer import start_background_indexer
from mcp_manager import mcp_manager
from scheduler import init_scheduler
from tools import get_all_tools
from pipeline import process_message

app = App(token=os.environ["SLACK_BOT_TOKEN"])


@app.event("app_mention")
def handle_mention(event, say, client):
    thread_id = event.get("thread_ts") or event["ts"]
    user_id = event.get("user", "default_user")
    channel_id = event.get("channel", "")
    clean_text = re.sub(r"<@[A-Z0-9]+>", "", event.get("text", "")).strip()

    if not clean_text:
        return

    try:
        result = process_message(
            user_id=user_id,
            thread_id=thread_id,
            text=clean_text,
            channel_id=channel_id,
            slack_client=client,
            dry_run=False,
        )
        say(text=result["reply"], thread_ts=thread_id)
    except Exception as e:
        print(f"[ERROR] {e}")
        say(text="Sorry, something went wrong while running that request.", thread_ts=thread_id)


if __name__ == "__main__":
    mcp_manager.start()
    init_scheduler(app.client)
    print(f"[Schema Cost] Total active tool schema tokens: ~{len(json.dumps(get_all_tools())) // 4}")
    start_background_indexer(app.client, interval_seconds=3600)
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()