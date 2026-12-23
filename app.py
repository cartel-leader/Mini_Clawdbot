from dotenv import load_dotenv
load_dotenv(".env", override=True)

import json
import os
import re
import time
from datetime import datetime

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from indexer import start_background_indexer
from local_router import route_message
from mcp_manager import mcp_manager
from pipeline import process_message
from scheduler import init_scheduler
from tools import execute_tool, get_all_tools

app = App(token=os.environ["SLACK_BOT_TOKEN"])

_CHANNEL_CACHE: dict[str, object] = {"ids": None, "expires_at": 0.0}
_CHANNEL_CACHE_TTL_SEC = 300.0


def _get_workspace_channel_ids(client, current_channel_id: str = "") -> set[str] | None:
    """Returns cached Slack channel IDs (5-min TTL) so guardrail checks add 0 ms latency."""
    now = time.time()
    cached = _CHANNEL_CACHE["ids"]
    if cached is not None and now < float(_CHANNEL_CACHE["expires_at"]):
        ids = set(cached)
        if current_channel_id.startswith("C"):
            ids.add(current_channel_id)
        return ids

    try:
        resp = client.conversations_list(types="public_channel,private_channel", limit=200)
        ids = {ch["id"] for ch in resp.get("channels", []) if "id" in ch}
        _CHANNEL_CACHE["ids"] = ids
        _CHANNEL_CACHE["expires_at"] = now + _CHANNEL_CACHE_TTL_SEC
        if current_channel_id.startswith("C"):
            ids.add(current_channel_id)
        return ids
    except Exception as exc:
        print(f"[WARN] Could not refresh Slack channel cache: {exc}")
        return {current_channel_id} if current_channel_id.startswith("C") else None


class LocalToolRefused(Exception):
    """The tool reported a failure without acting, so the cloud pipeline can safely retry."""


def _execute_local_tool(tool_name: str, tool_args: dict, *, client, user_id: str, channel_id: str) -> str:
    """Runs a guardrail-verified local tool call through tools.py and returns the Slack reply.

    Raises LocalToolRefused if the tool reports a failure.
    """
    # execute_tool expects the arguments as a JSON string, the same as the Groq path sends them.
    result = execute_tool(
        client,
        tool_name,
        json.dumps(tool_args, ensure_ascii=False),
        user_id=user_id,
        channel_id=channel_id,
    )

    # Memory and reminder tools return plain sentences. Slack tools return JSON.
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, dict) and not data.get("ok", True):
        raise LocalToolRefused(data.get("error", "unknown error"))
    if result.startswith("Error"):
        raise LocalToolRefused(result)

    if tool_name == "send_message":
        return f"Message sent to <#{tool_args['channel_id']}>."
    return result


@app.event("app_mention")
def handle_mention(event, say, client):
    thread_id = event.get("thread_ts") or event["ts"]
    user_id = event.get("user", "default_user")
    channel_id = event.get("channel", "")
    clean_text = re.sub(r"<@[A-Z0-9]+>", "", event.get("text", "")).strip()

    if not clean_text:
        return

    now_iso = datetime.now().astimezone().replace(tzinfo=None).isoformat(timespec="seconds")
    valid_cids = _get_workspace_channel_ids(client, current_channel_id=channel_id)

    def groq_fallback(text: str, ts: str):
        return process_message(
            user_id=user_id,
            thread_id=thread_id,
            text=text,
            channel_id=channel_id,
            slack_client=client,
            dry_run=False,
        )

    try:
        decision = route_message(
            user_text=clean_text,
            now_iso=now_iso,
            groq_fallback_fn=groq_fallback,
            valid_channel_ids=valid_cids,
        )

        if decision["backend"] == "local_ollama":
            print(f"[AgentTune Local] {decision['latency_ms']} ms | reason={decision['reason']} | call={decision['call']}")

            # 1. Ambiguous / chat prompt -> reply directly with model's clarification
            if decision["call"] is None:
                reply_text = (decision.get("raw") or "").strip()
                if reply_text:
                    say(text=reply_text, thread_ts=thread_id)
                    return
                result = groq_fallback(clean_text, now_iso)
                say(text=result["reply"], thread_ts=thread_id)
                return

            tool_name = decision["call"]["tool"]
            tool_args = decision["call"]["args"]

            # 2. Read-only tools return raw data -> the pipeline reads it and writes the answer
            if tool_name in {"list_channels", "list_users", "get_channel_history", "search_knowledge_base"}:
                print("[AgentTune Local] Read-only call verified; handing off to pipeline for multi-step execution.")
                result = groq_fallback(clean_text, now_iso)
                say(text=result["reply"], thread_ts=thread_id)
                return

            # 3. Single-step tool call verified by all 5 guardrails -> execute locally ($0)
            try:
                reply_text = _execute_local_tool(
                    tool_name,
                    tool_args,
                    client=client,
                    user_id=user_id,
                    channel_id=channel_id,
                )
            except LocalToolRefused as exec_err:
                print(f"[WARN] Local tool execution fallback ({exec_err}); delegating to Groq pipeline.")
                reply_text = groq_fallback(clean_text, now_iso)["reply"]

            # Outside the try: a failed reply must not run the tool a second time.
            say(text=reply_text, thread_ts=thread_id)
            return

        # 4. Guardrail rejected or Ollama timed out -> Groq fallback already ran
        print(f"[Groq Fallback] reason={decision['reason']} (local={decision['local_latency_ms']} ms)")
        say(text=decision["result"]["reply"], thread_ts=thread_id)

    except Exception as e:
        print(f"[ERROR] {e}")
        say(text="Sorry, something went wrong while running that request.", thread_ts=thread_id)


if __name__ == "__main__":
    mcp_manager.start()
    init_scheduler(app.client)
    print(f"[Schema Cost] Total active tool schema tokens: ~{len(json.dumps(get_all_tools())) // 4}")
    start_background_indexer(app.client, interval_seconds=3600)
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()
