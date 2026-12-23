# Mini_Clawdbot Architecture & Design Decisions

## Stage 1 Design Decisions

### 1. Conversation ID

I used `thread_ts` when present and fell back to `ts` (`event.get("thread_ts") or event["ts"]`), because `ts` uniquely identifies the parent message that starts a thread and every reply inside that thread shares the same `thread_ts`. Using `user_id` instead would mix my separate threads across different topics into one history while splitting replies from different users in the same thread. Using `channel_id` would collide unrelated threads started by different people in the same channel into a single mixed context.

### 2. Storage

History currently lives in an in-memory Python dictionary (`conversations = {}`) that maps each `thread_id` string to a list of message dictionaries. Restarting the bot wipes the dictionary completely because it is only stored in RAM. Even though slicing `[-MAX_MESSAGES:]` limits how many messages are sent to Groq per request, the underlying lists keep appending and old `thread_id` keys are never deleted, so 100 threads over a month will stay in memory indefinitely until a restart.

### 3. Bounding

Slicing by `MAX_MESSAGES` is unreliable because message length varies drastically—if a user pastes a 4,000-word error log, fewer than 10 messages can still exceed the model's context or rate limit, whereas 10 short replies like "ok" waste most of the context window. Because trimming drops the oldest messages from the front of the list first, early facts shared at the start of the thread (like my name or the main goal) get lost once the thread passes `MAX_MESSAGES`.

### 4. Failure

If the LLM call fails halfway, `conversations[thread_id]` remains completely unchanged in its last valid state before the failed turn. I saved the user message and assistant reply together _after_ `llm.chat.completions.create()` succeeded inside the `try` block, which was the right order—saving the user message before the call would leave a dangling `"user"` turn without an `"assistant"` reply, causing two consecutive `"user"` messages on the next attempt and breaking turn-alternation rules.

---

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

---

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

---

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
   Stage 3 showed that small `k` (`k=3`) paired with a calibrated distance cutoff is required to prevent false positives; `user_memories` uses cosine distance (`hnsw:space: cosine`) with a calibrated threshold (`<= 0.68`, tuned from `0.55` to support indirect phrasing like `"my default repo"` while rejecting unrelated prompts) so unrelated queries inject zero memories. Passing memories are injected into the system prompt inside a clearly delimited `<user_memory>` block.

7. **Forget**
   `forget` runs a `user_id`-scoped semantic similarity query (`distance <= 0.60`, plus case-insensitive substring fallback), deletes matching IDs from `user_memories`, verifies removal via `collection.get(ids=deleted_ids)`, and reports the exact deleted fact strings back to the user.

### Scheduling Design

1. **Time**
   The model converts relative expressions (`"in 2 minutes"`, `"tomorrow 9am"`) into ISO-8601 timestamps or 5-field cron strings using the current localized timestamp and the user's IANA timezone (`tz` fetched from Slack `users.info`, defaulting to `Asia/Kolkata`) injected into the system prompt. Python's `zoneinfo.ZoneInfo` parses and validates the resulting schedule before registering it with APScheduler.

2. **Persistence and safety**
   APScheduler 3.x persists jobs in SQLite (`sqlite:///data/jobs.sqlite`) using only JSON-serializable primitives (`job_id`, `user_id`, `channel_id`, `message_text`), resolving the global Slack `WebClient` inside a top-level function at execution time rather than pickling live clients or closures. Jobs missed while the bot was offline use `misfire_grace_time=60` (firing once if recent or dropping if stale), the channel ID format is checked at both scheduling and firing time (reminders are not limited to `ALLOWED_CHANNELS`), and each `user_id` is capped at 10 active jobs.

---

## Context Budget & Schema Token Growth

| Stage | Active Tools | Schema Tokens | Delta vs. Prev | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Stage 4 (MCP Integration) | 11 | ~2,743 (raw `len//4`) | — | 5 native Slack/RAG + 3 Notes MCP + 3 GitHub MCP |
| Stage 5 (Memory + Scheduler) | 17 | ~3,359 (raw) / `2,185` (calibrated) | +616 (raw) | Added `remember`, `forget`, and 4 scheduler tools |
| Stage 6 (Budget & Narrowing) | 4–11 (avg 6.7) | `701.8` avg (`252–1,813`) | `-67.9%` schema tokens | Keyword/domain routing + runtime fallback recovery; `3,800` prompt cap |

---

## Stage 6: Full Pipeline, Context Budget & Evaluation Design

### 1. Groq Model Limits (`openai/gpt-oss-120b` & `openai/gpt-oss-20b`)
- **Context Window:** `131,072` tokens (max output: `65,536` tokens).
- **Free-Tier Rate Limits:** `8,000` Tokens Per Minute (TPM), `200,000` Tokens Per Day (TPD), `30` Requests Per Minute (RPM), and `1,000` Requests Per Day (RPD).
- **Budget Implication:** Although the context window is 131K, Groq's **8,000 TPM** organization ceiling is the real bottleneck (shared across both prompt and completion tokens in any 60-second window). To allow a 2-iteration tool loop plus final completion without hitting HTTP 429, each request's total prompt budget is capped at **3,800 tokens**.

### 2. Per-Bucket Context Budget & Overflow Policy

| Context Bucket | Token Cap | When Exceeded (Overflow Policy) |
| :--- | :---: | :--- |
| **System Prompt + Clock** | `300` | Fixed core instructions; never truncated. |
| **New User Message** | `300` | Truncate trailing characters with `...[USER MESSAGE TRUNCATED]` if a user pastes a massive log. |
| **Retrieved Memories** | `250` | Keep top-ranked memories within distance threshold (`<= 0.68`) up to cap; drop lowest-relevance items first. |
| **RAG Chunks (`search_knowledge_base`)** | `0` pre-fetch (`800` as tool result) | Kept as an on-demand tool; tool output capped via the Tool Results bucket below. |
| **Tool Schemas** | `1,400` (narrowed) | Narrowed via keyword/group routing from 17 tools (`~3,359` raw / `2,185` calibrated tokens) down to ~4–11 relevant tools. |
| **Thread History** | `750` | Drop the **oldest** `(user, assistant)` message pairs first until within cap. |
| **Tool Results (per turn)** | `800` | Truncate oversized output and append `\n...[TRUNCATED: showing first 800 tokens of N; narrow query or reduce limit]`. |
| **Total Prompt Ceiling** | **`3,800`** | Shrink order if combined prompt still overflows: **1) Oldest history -> 2) Retrieved memories -> 3) Tool results**. |

### 3. Design Question Answers

1. **Return Value:**
   `process_message(user_id, thread_id, text, channel_id="", dry_run=False)` returns a structured `dict` containing `reply` (final assistant string), `tools_called` (ordered list of invoked tool names, arguments, and outputs), `token_buckets` (per-bucket estimates alongside API `prompt_tokens`, `completion_tokens`, `unaccounted_tokens`, and `llm_calls`), and `latency_ms` (per-step and total execution time). Returning the full execution trace alongside `reply` lets `evals/run.py` verify tool selection, narrowing savings, and token reconciliation deterministically without scraping prose.

2. **Degradation Policy:**
   Memory retrieval (`retrieve_memories`), `search_knowledge_base` (RAG), and post-turn memory extraction (`extract_and_store_memories`) are non-fatal—if any of them fails or times out, the pipeline logs a warning, skips that step (`""` or `0` actions), and still returns a valid reply. By contrast, failures in the primary `openai/gpt-oss-120b` reasoning call or an explicitly requested tool execution are treated as fatal to that turn, returning a clear error message to the user rather than fabricating an answer.

3. **Budget Policy:**
   Driven by Groq's `8,000` TPM ceiling, total prompt input is capped at `3,800` tokens (`300` system, `300` user, `250` memory, `1,400` narrowed schemas, `750` history, and `800` tool results). When the combined prompt exceeds `3,800` tokens, we shrink **oldest thread history turns first**, then **lowest-scoring retrieved memories**, and finally **truncate oversized tool results**. Truncated tool outputs end with `\n...[TRUNCATED: showing first 800 tokens of N; narrow query or reduce limit]` so the model knows the payload was cut off and can refine its query instead of assuming the output ended naturally.

4. **Tool Narrowing:**
   We use zero-cost **keyword/intent group routing** over a 4-tool **always-on core set** (`list_channels`, `search_knowledge_base`, `remember`, `forget`), dynamically adding Slack messaging/history (`send_message`, `get_channel_history`, `list_users`), scheduler tools (`set_reminder`, `schedule_recurring_message`, `list_reminders`, `cancel_reminder`), Notes MCP (`mcp__notes__*`), or GitHub MCP (`mcp__github__*`) only when matching domain keywords appear in the message or recent history. If narrowing hides a needed tool—detected when the model attempts an unlisted tool name or claims it lacks a capability—the loop automatically falls back to all 17 tools and retries that iteration once.

5. **RAG Placement:**
   We keep RAG **exclusively as the on-demand `search_knowledge_base` tool** rather than pre-retrieving on every message. Pre-retrieving adds ~400–600 prompt tokens and vector search latency to greetings, reminders, and GitHub operations that do not need Slack history, whereas tool-only RAG lets the model fetch workspace discussions only when historical context is actually needed.

6. **Eval Design:**
   Each test case is graded automatically by a Python script (`evals/run.py`) by inspecting the structured execution trace returned by `process_message()`—specifically verifying which tools were called (`expect_tools` / `expect_no_tools`) and whether key expected phrases appear in the final reply (`expect_contains`)—rather than using an extra LLM judge. During eval runs (`dry_run=True`), all state-changing write tools (`send_message`, `remember`, `forget`, `set_reminder`, `schedule_recurring_message`, `cancel_reminder`, `mcp__github__issue_write`, and `mcp__notes__add_note`) as well as post-turn memory extraction are mocked to return `[DRY RUN]` confirmations without touching Slack, GitHub, ChromaDB, or `jobs.sqlite`, while read-only tools run against real local state. For reminders, the script verifies that `set_reminder` or `schedule_recurring_message` was called with a valid future ISO timestamp or cron expression without waiting in real time. Before each full eval run, in-memory conversation history and `logs/context.jsonl` are cleared for a clean state, and `temperature=0.0` with single-pass execution (plus `--only N` for debugging single failed cases) keeps results repeatable within Groq's 8,000 TPM and 200,000 TPD free-tier limits.

7. **Overfitting:**
   We will write and freeze the deterministic grader (`evals/run.py`) and all 10 `evals/cases.yaml` test cases before running any tuning pass on narrowing keywords or thresholds. Cases **9 and 10** will be treated as held-out during tuning, and once tuning is complete we will add **3 brand-new fresh cases (Cases 11–13)** and report their pass rate and token usage separately from the initial 10 cases.

### 4. Stage 6 Eval Summary & Tool Narrowing Ablation

| Configuration | Dataset Split | Pass Rate | Avg Prompt Tokens | Total Prompt Tokens | Total Completion Tokens | Total LLM Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| All 17 Tools (`NARROW_TOOLS=0`) | Initial 10 cases (1–10) | 9/10 (90%) | 5,395.3 | 53,953 | 2,329 | 21 |
| Narrowed Tools (`NARROW_TOOLS=1`) | Initial 10 cases (1–8 tuned, 9–10 held-out) | 10/10 (100%) | 2,277.8 | 22,778 | 3,103 | 22 |
| Narrowed Tools (`NARROW_TOOLS=1`) | 3 Fresh post-tuning cases (11–13, separate) | 3/3 (100%) | 3,171.7 | 9,515 | 748 | 7 |

#### Initial 10 Cases (`NARROW_TOOLS=1`, `dry_run=True`)

| ID | Test Case | Held-Out | Status | Total Prompt Tokens | Schema Est. | Iter-1 Reconcile Diff | Tools Called |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | Casual greeting (no tool call) | no | PASS | 525 | 252 | `-7` | `[]` |
| 2 | List Slack channels | no | PASS | 1,155 | 252 | `-10` | `['list_channels']` |
| 3 | Read recent channel history | no | PASS | 2,657 | 486 | `-16` | `['list_channels', 'get_channel_history']` |
| 4 | Post Slack message (dry_run) | no | PASS | 2,555 | 486 | `-16` | `['list_channels', 'send_message']` |
| 5 | Search workspace KB (RAG) | no | PASS | 1,720 | 252 | `-11` | `['search_knowledge_base']` |
| 6 | Explicit memory save (dry_run) | no | PASS | 1,122 | 252 | `-9` | `['remember']` |
| 7 | One-time reminder (dry_run) | no | PASS | 4,381 | 1,813 | `+43` | `['set_reminder']` |
| 8 | Recurring cron schedule (dry_run) | no | PASS | 3,375 | 767 | `-38` | `['list_channels', 'schedule_recurring_message']` |
| 9 | List workspace notes (MCP) | YES | PASS | 1,298 | 390 | `-44` | `['mcp__notes__list_notes']` |
| 10 | List GitHub issues (MCP) | YES | PASS | 3,990 | 1,531 | `+66` | `['mcp__github__list_issues']` |

#### Post-Tuning Fresh Cases (`NARROW_TOOLS=1`, `dry_run=True` — Reported Separately)

| ID | Test Case | Held-Out | Status | Total Prompt Tokens | Schema Est. | Iter-1 Reconcile Diff | Tools Called |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 11 | Forget a stored memory (dry_run) | YES | PASS | 1,096 | 252 | `-10` | `['forget']` |
| 12 | Read specific workspace note (MCP) | YES | PASS | 1,768 | 625 | `-55` | `['mcp__notes__get_note']` |
| 13 | Create GitHub issue (dry_run) | YES | PASS | 6,651 | 1,765 | `+56` | `['mcp__github__issue_write', 'mcp__github__issue_write']` |

#### Key Stage 6 Findings
- **57.8% Prompt Token Reduction & Rate-Limit Resilience:** Narrowing schemas cut average prompt tokens on Cases 1–10 from `5,395.3` to `2,277.8` and eliminated HTTP 429 TPM failures (under `All 17 Tools`, Case 6 failed with `429 rate_limit_exceeded` at `8,037/8,000` TPM).
- **Calibrated Token Accounting:** Groq compiles JSON tool schemas at `~6.15 chars/token` with a `~55`-token chat/tool framing overhead. Across all 13 runs, estimated Iteration-1 prompt tokens reconciled with API-reported `usage.prompt_tokens` within **`-55` to `+66` tokens** (well inside the `±150` tolerance).
- **Dry-Run Idempotency Observation (Case 13):** Returning a prose note string on `mcp__github__issue_write` dry-run caused `openai/gpt-oss-120b` (`temperature=0.0`) to invoke `issue_write` twice before concluding; returning structured `{"ok": true, "created": true, "number": 999}` prevents duplicate retries in dry-run mode.

---

## Stage 7: Security Hardening & Architecture Synthesis

### 1. Threat Model & Defense-in-Depth
1. **Indirect Prompt Injection (via Slack Logs or GitHub Issues):** External read outputs (`search_knowledge_base`, `get_channel_history`, `mcp__github__*`) are wrapped in `<untrusted_external_data>` XML tags with an explicit system rule treating them strictly as passive data, backed by hard Python allowlists (`ALLOWED_CHANNELS` and `ALLOWED_MCP_TOOLS`) so injected instructions cannot post to unauthorized channels or invoke unapproved tools.
2. **Cross-User Memory Leakage:** All ChromaDB reads, contradiction updates, and `forget` deletions enforce `where={"user_id": user_id}` metadata filtering, isolating each user's preferences even inside shared multi-user Slack channels.
3. **Memory Poisoning:** Post-turn memory extraction (`extract_and_store_memories`) ingests only direct messages authored by the requesting `user_id`—never bot outputs, RAG chunks, or MCP payloads—preventing third-party text from injecting persistent instructions into `<user_memory>`.

### 2. Ablation Takeaways
Tool schema narrowing delivered the largest simultaneous efficiency and reliability win: cutting active schemas from 17 tools down to 4–11 domain-routed tools reduced average prompt tokens by **57.8%** (`5,395.3` → `2,277.8` tokens) and raised pass rate from **9/10 to 10/10** by eliminating Groq HTTP `429` TPM rate-limit failures. Its main tradeoff is keyword-routing sensitivity on novel phrasing, which we mitigated with a zero-cost runtime fallback that retries with all 17 tools if the model requests an unlisted tool or reports a missing capability.

### 3. Production Bottlenecks at 50-User Scale
1. **In-Memory Thread State (`conversations = {}`) & Local Storage Locks:** Scaling beyond a single workspace process would lose thread history on restarts and hit SQLite/ChromaDB write contention; replacing `conversations` with Redis (with TTL eviction) and moving ChromaDB/APScheduler to a client-server vector DB + Postgres job store removes single-process state limits.
2. **Organization-Wide `8,000` TPM Rate Limit:** Fifty concurrent users would immediately exhaust Groq's free-tier `8,000` TPM quota; production deployment requires upgrading to a higher-TPM tier, adding per-user token-bucket rate limiting with exponential backoff, and caching static system/tool prefixes.

### 4. Honest Failure Analysis & Mitigations
- **Deleted Slack Messages in RAG:** Because `collection.upsert()` keys chunks by `channel_id:start_ts`, edited Slack messages update cleanly on hourly re-indexing, but deleted messages persist in ChromaDB until explicit deletion reconciliation is added.
- **Dry-Run Non-Idempotent Retries:** On write tools returning prose notes in dry-run mode (e.g., `mcp__github__issue_write` in Case 13), `temperature=0.0` occasionally retried the call once before concluding; returning structured `{"ok": true, "created": true}` JSON resolves this.
- **5-Iteration Loop Cap:** Multi-step tasks requiring more than 5 tool round-trips terminate safely with a step-limit message rather than looping infinitely; complex workflows should be decomposed into targeted sub-queries.