import os
import time
import threading
import chromadb
from chromadb.api.types import Metadata
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

# ChromaDB local persistent storage (uses built-in all-MiniLM-L6-v2 embeddings offline)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="slack_history",
    metadata={"hnsw:space": "cosine"},  # Cosine distance: 0 = identical, 2 = opposite
)


def fetch_joined_channels(client: WebClient) -> list[dict]:
    """Plumbing: lists all public/private channels the bot is a member of, with cursor pagination."""
    channels = []
    cursor = None
    while True:
        res = client.conversations_list(
            types="public_channel,private_channel",
            limit=200,
            cursor=cursor,
        )
        for ch in res.get("channels", []):
            if ch.get("is_member"):
                channels.append({"id": ch["id"], "name": ch["name"]})
        cursor = res.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    return channels


def fetch_channel_messages(client: WebClient, channel_id: str, limit: int = 200) -> list[dict]:
    """Plumbing: fetches up to `limit` recent non-bot messages from a channel (oldest first)."""
    messages = []
    cursor = None
    while len(messages) < limit:
        batch_size = min(200, limit - len(messages))
        res = client.conversations_history(
            channel=channel_id,
            limit=batch_size,
            cursor=cursor,
        )
        for m in res.get("messages", []):
            if m.get("subtype") is None and m.get("text"):
                messages.append({
                    "user": m.get("user", "unknown"),
                    "text": m["text"],
                    "ts": m["ts"],
                })
        cursor = res.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    messages.reverse()  # Chronological order (oldest -> newest)
    return messages


def build_chunks(channel_id: str, channel_name: str, messages: list[dict], window_size: int = 5, overlap: int = 1) -> tuple[list[str], list[dict], list[str]]:
    """
    TODO 1 (AI Engineering - Questions 1 & 2: Chunking & Idempotent IDs):
    Convert raw chronological `messages` into `(ids, metadatas, documents)` for Chroma upsert.
    - Decide your chunk unit (e.g., sliding window of N messages with overlap, or thread-grouped).
    - Filter out noise-only chunks if needed.
    - Build a deterministic ID per chunk that includes BOTH `channel_id` and message `ts`
      so re-indexing the same messages overwrites in-place (idempotent) without colliding across channels.
    - Include metadata needed for citations (e.g., `channel_id`, `channel_name`, `ts`, `users`).
    """
    ids, metadatas, documents = [], [], []
    # Write your chunking + ID construction logic here
    if not messages: 
       return ids, metadatas, documents

    step = max(1,window_size - overlap)
    for i in range(0, len(messages),step):
        window = messages[i:i+window_size]
        if not window: 
            break

        chunk_id = f"{channel_id}:{window[0]['ts']}"
        chunk_text = "\n".join(f"[{m['user']}]: {m['text']}" for m in window)
        meta = {
            "channel_id": channel_id,
            "channel_name": channel_name,
            "start_ts":window[0]['ts'],
            "end_ts": window[-1]['ts'],
            "message_count": len(window),
        }
        ids.append(chunk_id)
        metadatas.append(meta)
        documents.append(chunk_text)

        if i + window_size >= len(messages):
            break
    return ids, metadatas, documents


def run_index_once(client: WebClient):
    """Plumbing: indexes all joined channels once and prints collection count."""
    print("[Indexer] Starting Slack history sync...")
    try:
        channels = fetch_joined_channels(client)
        for ch in channels:
            msgs = fetch_channel_messages(client, ch["id"], limit=200)
            ids, metadatas, documents = build_chunks(ch["id"], ch["name"], msgs)
            if ids:
                collection.upsert(ids=ids, metadatas=metadatas, documents=documents)
        print(f"[Indexer] Sync complete. Total chunks in collection: {collection.count()}")
    except SlackApiError as e:
        print(f"[Indexer ERROR] Slack API failed: {e.response['error']}")
    except Exception as e:
        print(f"[Indexer ERROR] Unexpected failure: {e}")


def start_background_indexer(client: WebClient, interval_seconds: int = 3600):
    """Plumbing: runs indexing immediately in a daemon thread and refreshes every `interval_seconds`."""
    def _loop():
        while True:
            run_index_once(client)
            time.sleep(interval_seconds)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    print("[Indexer] Background thread started (non-blocking).")