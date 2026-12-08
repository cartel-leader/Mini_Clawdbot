import json
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from indexer import collection
from mcp_manager import mcp_manager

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
]

ALLOWED_CHANNELS = {"C0CPP0Y5EER"}  # Add other test channel IDs here if needed
DISTANCE_THRESHOLD = 0.73  # Tune after running test_retrieval.py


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


# Must sit AFTER all tool functions are defined
TOOL_REGISTRY = {
    "send_message": send_message,
    "get_channel_history": get_channel_history,
    "list_channels": list_channels,
    "list_users": list_users,
    "search_knowledge_base": search_knowledge_base,
}


def execute_tool(client: WebClient, name: str, raw_args: str) -> str:
    

    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return json.dumps({"ok": False, "error": f"Malformed JSON arguments: {e}"})
    
    if name.startswith("mcp__"):
                return mcp_manager.call_tool(name, args)
    
    if name not in TOOL_REGISTRY:
            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
    
    try:
        return TOOL_REGISTRY[name](client, **args)
    except TypeError as e:
        return json.dumps({"ok": False, "error": f"Invalid arguments for {name}: {e}"})


def get_all_tools() -> list[dict]:
    return TOOLS_SCHEMA + mcp_manager.discovered_schemas


