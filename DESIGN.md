# Stage 1 Design Decisions

## 1. Conversation ID

I used `thread_ts` when present and fell back to `ts` (`event.get("thread_ts") or event["ts"]`), because `ts` uniquely identifies the parent message that starts a thread and every reply inside that thread shares the same `thread_ts`. Using `user_id` instead would mix my separate threads across different topics into one history while splitting replies from different users in the same thread. Using `channel_id` would collide unrelated threads started by different people in the same channel into a single mixed context.

## 2. Storage

History currently lives in an in-memory Python dictionary (`conversations = {}`) that maps each `thread_id` string to a list of message dictionaries. Restarting the bot wipes the dictionary completely because it is only stored in RAM. Even though slicing `[-MAX_MESSAGES:]` limits how many messages are sent to Groq per request, the underlying lists keep appending and old `thread_id` keys are never deleted, so 100 threads over a month will stay in memory indefinitely until a restart.

## 3. Bounding

Slicing by `MAX_MESSAGES` is unreliable because message length varies drastically—if a user pastes a 4,000-word error log, fewer than 10 messages can still exceed the model's context or rate limit, whereas 10 short replies like "ok" waste most of the context window. Because trimming drops the oldest messages from the front of the list first, early facts shared at the start of the thread (like my name or the main goal) get lost once the thread passes `MAX_MESSAGES`.

## 4. Failure

If the LLM call fails halfway, `conversations[thread_id]` remains completely unchanged in its last valid state before the failed turn. I saved the user message and assistant reply together _after_ `llm.chat.completions.create()` succeeded inside the `try` block, which was the right order—saving the user message before the call would leave a dangling `"user"` turn without an `"assistant"` reply, causing two consecutive `"user"` messages on the next attempt and breaking turn-alternation rules.

## Stage 2 Design Decisions

### 1. Termination

The loop stops when the model returns no `tool_calls` (meaning it has a final answer), when `MAX_ITERATIONS` (5) is reached, or if an unhandled exception occurs. When the 5-iteration cap is hit, the user receives the fallback message: `"Sorry, I couldn't finish within the maximum step limit."`

### 2. Message Structure

After the model requests tools, I append two message types in strict order before the next Groq call: first the assistant turn (`role: "assistant"` with `tool_calls`), followed by one `role: "tool"` message per executed tool containing `tool_call_id` (matching `tc.id`) and `content` (the JSON result string).

### 3. Bad Arguments

`execute_tool` catches JSON decode, argument type, and Slack API errors and returns them as `{"ok": false, "error": ...}` JSON strings instead of raising exceptions. Feeding the error back as a tool observation keeps the loop alive and lets the LLM self-correct on the next iteration (such as calling `list_channels` to find a valid ID).

### 4. Names vs. IDs

Letting the model resolve `#test` via `list_channels` requires zero channel-parsing code in Python and handles fuzzy references, at the cost of one extra LLM round-trip and extra tokens. Resolving names in Python code would save tokens and latency, but requires maintaining a workspace channel cache and intercepting arguments before API calls.

### 5. History Interaction

Only the user message and final assistant reply are saved to `conversations[thread_id]`, leaving out intermediate `tool_calls` and `tool` messages. If intermediate tool turns were stored and message trimming sliced between an assistant `tool_call` and its `tool` result, the orphaned `role: "tool"` message would violate API turn-structure rules and fail on the next request.

### 6. Guardrail

Before calling `chat_postMessage`, `send_message` checks `channel_id in ALLOWED_CHANNELS` (allowlisted only to `#test` on day one) and returns a blocked error JSON for any other channel.

## Stage 3 Design Decisions (RAG over Slack History)

### 1. Embedding Model, Chunk Unit & Metadata

- **Embedding Model:** ChromaDB's built-in local `all-MiniLM-L6-v2` (384-dim ONNX CPU model, $0 API cost, runs completely offline).
- **Chunk Unit:** Sliding window of **5 consecutive messages with 1-message overlap** (`window_size=5, overlap=1`, `step=4`). Single-message chunks fail on short Slack replies like `"ok"` or `"got it"` that have no standalone meaning, whereas 10-message chunks bundle unrelated topics together and dilute the embedding vector.
- **Metadata Stored:** `channel_id`, `channel_name`, `start_ts`, `end_ts`, and `message_count` so `search_knowledge_base` can return exact channel and timestamp citations.

### 2. Idempotency

- **ID Scheme:** `f"{channel_id}:{window[0]['ts']}"` (combining `channel_id` and the first message's `ts`, since Slack timestamps are unique only within a single channel).
- **Sync Behavior:** The indexer fetches the latest 200 messages per joined channel every hour and calls `collection.upsert()`. Re-running the indexer overwrites existing chunks in place without creating duplicates (`collection.count()` stayed `10 -> 10` across two consecutive runs).
- **Edits & Deletes:** Edited Slack messages keep the same `ts`, so `upsert()` updates their text automatically on the next hourly sync. Deleted Slack messages remain in ChromaDB until explicit deletion pruning is implemented.

### 3. Tool Output Format, `k`, and Threshold

- **Output Format:** `search_knowledge_base` queries ChromaDB with **`k = 4`** and returns a JSON object containing matching hits with `text`, `channel`, `start_ts`, `end_ts`, and cosine `distance`.
- **Hallucination Prevention:** Hits with `distance > DISTANCE_THRESHOLD` (`0.73`, tuned from `0.65`) are filtered out. When no chunk passes the threshold, `results` is returned as `[]` with a note instructing the model to honestly say `"I don't know"` instead of guessing.

### 4. Background Indexing

- **Execution:** `start_background_indexer` runs `run_index_once` in a `daemon=True` background thread inside `app.py`, isolated from the main Socket Mode listener loop.
- **Mid-Index Queries & Failures:** Incoming Slack mentions read concurrently from ChromaDB without blocking or crashing while indexing runs (newly indexed channels become searchable as soon as their upsert finishes). `try/except` inside `run_index_once` ensures a halfway Slack API error logs the failure and keeps already-upserted chunks intact without crashing the bot.

### 5. Evaluation Plan & Retrieval Benchmark (Stage 7 Ablation Baseline)

- **Dataset & Metric:** 10 Q&A pairs defined prior to tuning (covering Project Alpha status, team meeting, backend owner, report deadline, annual leaves, database stack, budget, Priya's tasks, bug reporting channel, and deployment strategy) plus 1 out-of-scope query (`Mars relocation`). A query passes if at least one of the top `k = 4` chunks below `DISTANCE_THRESHOLD` contains the ground-truth fact from the expected channel.

| Chunking Config                                          |  `k`  | `DISTANCE_THRESHOLD` | Q&A Recall (out of 10) |   Avg Top-1 Distance (Valid)   | Out-of-Scope Rejected? (Q11) | Idempotent Count (Run 1 → Run 2) |
| :------------------------------------------------------- | :---: | :------------------: | :--------------------: | :----------------------------: | :--------------------------: | :------------------------------: |
| Single message (`window_size=1, overlap=0`)              |   4   |         0.73         |   Baseline (`1`-msg)   | High variance on short replies |             Yes              |             `N -> N`             |
| Sliding window (`window_size=5, overlap=1`)              |   4   |         0.65         |     `6 / 10` (60%)     |            `0.6040`            |        Yes (`0.7421`)        |            `10 -> 10`            |
| **Sliding window (`window_size=5, overlap=1`) [Chosen]** | **4** |       **0.73**       |  **`10 / 10` (100%)**  |          **`0.6040`**          |      **Yes (`0.7421`)**      |          **`10 -> 10`**          |

# Mini_Clawdbot Architecture & Design Decisions

## Stage 4: MCP Tool Integration & Security Guardrails

1. **Transport & Discovery**
   External tool servers (`notes` via Python stdio and `github` via Go `github-mcp-server` stdio) are declared in `mcp_servers.json` and spawned at startup over stdio, dynamically converting discovered JSON schemas into Groq function-calling schemas prefixed as `mcp__<server>__<tool>`.

2. **Allowlist & Principle of Least Privilege**
   `ALLOWED_MCP_TOOLS` restricts exposed tools to an explicit allowlist (`mcp__notes__add_note`, `mcp__notes__get_note`, `mcp__notes__list_notes`, `mcp__github__issue_read`, `mcp__github__issue_write`, `mcp__github__list_issues`), blocking unapproved write operations like `add_issue_comment` and keeping total active schema overhead at ~2,743 tokens across 11 tools.

3. **Fault & Crash Isolation**
   Each MCP server initializes inside an isolated `try/except` block during startup so a missing binary, bad token, or crashed child process logs `[MCP ERROR]` without preventing healthy MCP servers or the Slack Bolt app from running.

---

## Stage 5: Cross-Thread Long-Term Memory & Proactive Scheduling

### Memory Design

1. **What counts as durable?**
   Durable facts are explicit user preferences, ongoing project defaults (such as default repositories), and standing commitments, extracted as structured JSON actions (`add`, `update`, `delete`) with `fact` and `category` (`preference | decision | commitment`). If the extractor returns invalid JSON or an empty action list, the write path logs a skip and leaves ChromaDB unchanged without failing the user's turn.

2. **Cost**
   Extraction runs post-turn only on substantive user messages (skipping trivial greetings/acknowledgments under 8 characters or stop-phrases) using the lighter `openai/gpt-oss-20b` model while main reasoning uses `openai/gpt-oss-120b`. This trades one extra lightweight LLM call per substantive turn and occasional missed implicit subtext for lower token cost and zero end-of-thread latency.

3. **Contradictions**
   Existing memories for that `user_id` are passed into the extraction prompt alongside the new user message so conflicting preferences (such as switching from short to detailed answers) emit an `update` or `delete` action targeting the existing vector ID instead of accumulating contradictory duplicates.

4. **Scope**
   All memory vectors live in a dedicated `user_memories` ChromaDB collection with `user_id` stored in metadata, and every read, reconciliation, and `forget` query enforces `where={"user_id": user_id}`. This isolates User A's memories from User B even in shared multi-user Slack channels.

5. **Trust**
   Only direct Slack messages authored by the requesting `user_id` feed the extraction pipeline. Bot replies, MCP/Slack tool outputs, and retrieved RAG channel chunks are excluded so untrusted external content cannot poison long-term memory.

6. **Retrieval**
   Stage 3 showed that small `k` (`k=3`) paired with a calibrated distance cutoff is required to prevent false positives; `user_memories` uses cosine distance (`hnsw:space: cosine`) with a strict threshold (`<= 0.55`) so unrelated queries inject zero memories. Passing memories are injected into the system prompt inside a clearly delimited `<user_memory>` block.

7. **Forget**
   `forget` runs a `user_id`-scoped semantic similarity query (`distance <= 0.60`, plus case-insensitive substring fallback), deletes matching IDs from `user_memories`, verifies removal via `collection.get(ids=deleted_ids)`, and reports the exact deleted fact strings back to the user.

### Scheduling Design

1. **Time**
   The model converts relative expressions (`"in 2 minutes"`, `"tomorrow 9am"`) into ISO-8601 timestamps or 5-field cron strings using the current localized timestamp and the user's IANA timezone (`tz` fetched from Slack `users.info`, defaulting to `Asia/Kolkata`) injected into the system prompt. Python's `zoneinfo.ZoneInfo` parses and validates the resulting schedule before registering it with APScheduler.

2. **Persistence and safety**
   APScheduler 3.x persists jobs in SQLite (`sqlite:///data/jobs.sqlite`) using only JSON-serializable primitives (`job_id`, `user_id`, `channel_id`, `message_text`), resolving the global Slack `WebClient` inside a top-level function at execution time rather than pickling live clients or closures. Jobs missed while the bot was offline use `misfire_grace_time=60` (firing once if recent or dropping if stale), channel allowlist validation runs at both scheduling and firing time, and each `user_id` is capped at 10 active jobs.

  
 ## Context Budget & Schema Token Growth

| Stage | Active Tools | Schema Tokens (approx) | Delta | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Stage 4 (MCP Integration) | 11 | ~2743 | — | 5 native Slack/RAG + 3 Notes MCP + 3 GitHub MCP |
| Stage 5 (Memory + Scheduler) | 17 | ~3359 | +616 | Added `remember`, `forget`, and 4 scheduler tools |
| Stage 6 (Budget & Pruning) | — | — | — | Target: cap history + RAG + memory context budget |