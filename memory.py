import json
import os
import uuid
from datetime import datetime, timezone
import chromadb
from groq import Groq

CHROMA_PATH = "./chroma_db"
MEMORY_COLLECTION_NAME = "user_memories"
EXTRACTION_MODEL = "openai/gpt-oss-20b"
READ_DISTANCE_THRESHOLD = 0.55
FORGET_DISTANCE_THRESHOLD = 0.60

_TRIVIAL_MESSAGES = {
    "hi", "hello", "hey", "ok", "okay", "thanks", "thank you", "done", "cool", "got it", "nice", "yes", "no"
}

_chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
_groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))


def get_memory_collection(collection_name: str = MEMORY_COLLECTION_NAME):
    return _chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _get_all_user_memories(user_id: str, collection=None) -> list[dict]:
    col = collection or get_memory_collection()
    res = col.get(where={"user_id": user_id}, include=["documents", "metadatas"])
    items = []
    for doc_id, doc, meta in zip(res.get("ids", []), res.get("documents", []), res.get("metadatas", [])):
        items.append({
            "id": doc_id,
            "fact": doc,
            "category": (meta or {}).get("category", "general"),
            "updated_at": (meta or {}).get("updated_at", ""),
        })
    return items


def remember(user_id: str, fact: str, category: str = "preference", collection=None) -> str:
    """Reference implementation: stores or updates a single explicit memory scoped to user_id."""
    col = collection or get_memory_collection()
    clean_fact = fact.strip()
    if not clean_fact:
        return "Cannot save an empty memory."

    existing = _get_all_user_memories(user_id, col)
    now = datetime.now(timezone.utc).isoformat()

    if existing:
        res = col.query(
            query_texts=[clean_fact],
            n_results=1,
            where={"user_id": user_id},
            include=["distances"],
        )
        if res["distances"][0][0] < 0.25:
            top_id = res["ids"][0][0]
            col.update(
                ids=[top_id],
                documents=[clean_fact],
                metadatas=[{"user_id": user_id, "category": category, "updated_at": now}],
            )
            return f"Updated existing memory ({top_id}): {clean_fact}"

    mem_id = f"mem_{uuid.uuid4().hex[:10]}"
    col.add(
        ids=[mem_id],
        documents=[clean_fact],
        metadatas=[{"user_id": user_id, "category": category, "updated_at": now}],
    )
    return f"Saved memory ({mem_id}) [{category}]: {clean_fact}"


def retrieve_memories(
    user_id: str,
    query: str,
    k: int = 3,
    threshold: float = READ_DISTANCE_THRESHOLD,
    collection=None,
) -> str:
    """
    TODO 1 (Read Path):
    1. Return "" early if `query.strip()` is empty or `_get_all_user_memories(user_id, col)` is empty.
    2. Query `col.query(...)` with `n_results=min(k, len(existing))` and `where={"user_id": user_id}`,
       including ["documents", "metadatas", "distances"].
    3. Keep ONLY items where `dist <= threshold` and format each as `- [<category>] <doc> (dist=<dist:.3f>)`.
    4. Print `[Memory Read] User=<user_id> | <kept>/<total> memories passed threshold (<threshold>).`
    5. Return "" if nothing passed, otherwise wrap lines inside:
       `\n\n<user_memory user_id="{user_id}">\n...\n</user_memory>`
    """

    col = collection or get_memory_collection()
    # TODO: Implement user-scoped retrieval + threshold filtering
    existing = _get_all_user_memories(user_id, col)
    if not query.strip() or not existing:
        print(f"[Memory Read] User={user_id} | 0/0 memories passed threshold ({threshold}).")
        return ""
    ### we are searching from chroma db
    res = col.query(
        query_texts = [query],
        n_results = min(k,len(existing)),
        where = {"user_id" : user_id},
        include = ["documents","metadatas","distances"],
    )
    
    docs = res.get("documents",[[]])[0]
    metas = res.get("metadatas",[[]])[0]
    dists = res.get("distances",[[]])[0]

    kept_lines = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist <= threshold:
            category = (meta or {}).get("category","general")
            kept_lines.append(f"-[{category}] {doc} (dist={dist:.3f})")

    print("[Memory Read] User = {user_id} | {len(kept_lines)}/{len(docs)} memories passed threshold {threshold}.")

    if not kept_lines:
        return ""

    body = "\n".join(kept_lines)
    return f'\n\n<user_memory user_id="{user_id}">\n{body}\n</user_memory>'


def forget(user_id: str, query: str, collection=None) -> str:
    """
    TODO 2 (Verified Deletion):
    1. Fetch `existing = _get_all_user_memories(user_id, col)`. If empty, return a message saying nothing is saved.
    2. Find matching IDs for `user_id` using BOTH:
       a) `col.query(...)` with `where={"user_id": user_id}` keeping `dist <= FORGET_DISTANCE_THRESHOLD`
       b) Case-insensitive substring fallback (`query.strip().lower() in item["fact"].lower()`)
    3. If no IDs match, return `f"No stored memories matched '{query}'."`
    4. Delete matching IDs with `col.delete(ids=to_delete_ids)`.
    5. Verify deletion directly against Chroma using `col.get(ids=to_delete_ids)`—confirm `ids` is empty.
    6. Return a confirmation string listing the exact deleted fact texts.
    """
    col = collection or get_memory_collection()
    # TODO: Implement semantic + keyword match, col.delete, and col.get verification
    raise NotImplementedError("TODO 2: Implement forget")


def extract_and_store_memories(user_id: str, user_message: str, collection=None) -> dict:
    """
    TODO 3 (Write Path + Contradiction Reconciliation):
    1. Skip trivial messages (`len(cleaned) < 8` or in `_TRIVIAL_MESSAGES`) and return:
       `{"llm_calls": 0, "tokens": 0, "actions": [], "skipped": "trivial_message"}`
    2. Load `existing = _get_all_user_memories(user_id, col)` and pass both `existing` (with IDs) and
       `user_message` to `_groq_client.chat.completions.create(...)` using `model=EXTRACTION_MODEL`,
       `temperature=0.0`, and `response_format={"type": "json_object"}`.
    3. Instruct the model to return `{"actions": [{"op": "add|update|delete", "target_id": "...", "fact": "...", "category": "preference|decision|commitment"}]}`
       - Extract ONLY durable preferences, project defaults, or commitments (ignore questions/chatter).
       - Use `update` or `delete` with `target_id` when `user_message` contradicts/revokes an existing memory.
    4. Safely parse JSON (handle invalid JSON without crashing) and validate `target_id in valid_ids` before
       calling `col.add`, `col.update`, or `col.delete` with `user_id` metadata.
    5. Return `{"llm_calls": 1, "tokens": usage_tokens, "actions": applied}`.
    """
    col = collection or get_memory_collection()
    # TODO: Implement LLM extraction, JSON validation, and add/update/delete reconciliation
    raise NotImplementedError("TODO 3: Implement extract_and_store_memories")