# Mini_Clawdbot

A production-structured, multi-turn Slack AI assistant built from scratch in Python. Rather than relying on high-level agent wrappers, `Mini_Clawdbot` implements an explicit, instrumented agent loop with calibrated per-bucket token budgeting, local vector RAG (`ChromaDB`), external **Model Context Protocol (MCP)** stdio servers (Notes + GitHub), user-isolated cross-thread memory, persistent cron/one-time scheduling (`APScheduler` + `SQLite`), prompt-injection defenses, and a deterministic trace-based evaluation & ablation suite.

---

## Key Capabilities

- **Thread-Scoped Multi-Turn Reasoning:** Connects to Slack via Socket Mode (`slack-bolt`), isolating conversation threads via `thread_ts or ts` and executing a bounded tool-calling loop (`max_iterations=5`, `temperature=0.0`) on Groq (`openai/gpt-oss-120b`).
- **Calibrated Token Budgeter & Dynamic Tool Narrowing:** Enforces a `3,800`-token prompt ceiling to operate reliably inside Groq's free-tier `8,000` Tokens Per Minute (TPM) limit, cutting active tool schemas from 17 down to 4–11 domain-routed tools (`-57.8%` average prompt tokens) with automatic runtime fallback recovery.
- **Local Vector RAG over Workspace History:** Background hourly indexer (`indexer.py`) embeds 5-message sliding windows (`overlap=1`) using local ONNX `all-MiniLM-L6-v2` in `ChromaDB` (`$0` embedding API cost) with cosine distance filtering (`<= 0.73`).
- **Extensible MCP Tooling (Stdio):** Connects to multiple external MCP servers (`notes_server.py` over Python stdio and official Go `github-mcp-server` over stdio) with crash isolation and explicit tool allowlisting.
- **Cross-Thread Long-Term Memory:** Stores durable user preferences, decisions, and commitments in a user-scoped `user_memories` ChromaDB collection (`where={"user_id": ...}`), using `openai/gpt-oss-20b` post-turn to reconcile contradictions (`add` / `update` / `delete`).
- **Timezone-Aware Persistent Scheduling:** Converts relative natural-language times into IANA timezone-validated (`zoneinfo`) ISO-8601 one-time reminders or 5-field cron jobs persisted in `data/jobs.sqlite`.
- **Defense-in-Depth Security:** Wraps external Slack/GitHub read outputs in `<untrusted_external_data>` XML delimiters, enforces channel and MCP tool allowlists, isolates memory by `user_id`, and ingests only user-authored turns into memory extraction.

---

## System Architecture

```mermaid
flowchart TD
    User([Slack User / @Mention]) <-->|Socket Mode WebSocket| App[app.py<br/>Slack Bolt Event Listener]
    App --> Pipeline[pipeline.py<br/>Context Assembler & Token Budgeter]

    subgraph Context["Context Assembly (3,800-Token Prompt Ceiling)"]
        Hist[Thread History<br/>Cap: 750 tok]
        Mem[(ChromaDB: user_memories<br/>Cap: 250 tok)]
        Router[Keyword / Domain Tool Router<br/>17 Tools -> 4-11 Tools]
    end

    Pipeline --> Hist
    Pipeline --> Mem
    Pipeline --> Router

    Pipeline <-->|Iterative Tool Loop<br/>max_iterations=5, temp=0.0| Groq[Groq Inference API<br/>openai/gpt-oss-120b]

    Groq -->|Tool Calls| Exec[tools.py<br/>Allowlist + 800-Tok Cap + Untrusted Tags]

    Exec --> SlackTools[Native Slack Tools<br/>list_channels, get_channel_history,<br/>send_message, list_users]
    Exec --> RAG[(ChromaDB: slack_history<br/>On-Demand search_knowledge_base)]
    Exec --> MCP[mcp_manager.py<br/>Stdio JSON-RPC Client]
    Exec --> Sched[scheduler.py<br/>APScheduler + SQLite jobs.sqlite]

    MCP --> NotesMCP[notes_server.py<br/>Local Workspace Notes]
    MCP --> GitHubMCP[github-mcp-server<br/>Go Stdio Binary]

    Pipeline -.->|Memory Extraction Before Reply<br/>openai/gpt-oss-20b| Mem
    Indexer[indexer.py<br/>Hourly Daemon Sync] -.->|Idempotent Upsert: 5-Msg Windows| RAG
```

### Single-Turn Execution Lifecycle (`pipeline.py`)

1. **Input & History Bounding:** Clips oversized user prompts (`> 300` tokens) and trims oldest `(user, assistant)` thread pairs to fit the `750`-token history cap.
2. **Memory Retrieval:** Queries `user_memories` (`k=3`, `where={"user_id": user_id}`, cosine distance `<= 0.68`) and formats passing facts inside `<user_memory>` tags (`<= 250` tokens). Degrades gracefully to an empty string if vector lookup fails.
3. **Domain Tool Routing:** Activates 4 always-on core tools (`list_channels`, `search_knowledge_base`, `remember`, `forget`) plus matching keyword groups (`slack_ops`, `scheduler`, `notes`, `github`), reducing schema overhead by up to `88%` on simple turns.
4. **Deterministic Tool Loop:** Executes `openai/gpt-oss-120b` (`temperature=0.0`, `max_iterations=5`). If the model requests an un-routed tool or reports a missing capability, the loop widens to all 17 tools and retries once automatically.
5. **Memory Extraction & Telemetry (before the reply is posted):** Appends clean `(user, assistant)` turns to thread state, runs `openai/gpt-oss-20b` memory reconciliation (skipped in `dry_run=True`), and logs per-bucket token reconciliation and latency metrics to `logs/context.jsonl`.

---

## Repository Structure

| File               | Role & Key Engineering Invariants                                                                                                                                                                                  |
| :----------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app.py`           | Slack Bolt Socket Mode listener; resolves `thread_ts or ts` thread IDs, starts the background RAG indexer and APScheduler, and delegates turns to `pipeline.py`.                                                   |
| `pipeline.py`      | Unified orchestration entry point (`process_message`) shared by live Slack traffic and offline eval suites; enforces per-bucket caps, overflow trimming, runtime tool-widening recovery, and JSONL telemetry.      |
| `tools.py`         | Defines all 11 native tool schemas, regex word-boundary domain routing (`select_tools`), `800`-token output truncation, `ALLOWED_CHANNELS` enforcement, `<untrusted_external_data>` wrapping, and `dry_run` mocks. |
| `indexer.py`       | Background daemon syncing recent Slack channel history into `ChromaDB` using 5-message sliding windows (`overlap=1`) keyed deterministically by `{channel_id}:{start_ts}`.                                         |
| `mcp_manager.py`   | Spawns stdio MCP servers declared in `mcp_servers.json` inside isolated `try/except` blocks, converts MCP schemas to OpenAI/Groq function schemas (`mcp__<server>__<tool>`), and enforces `ALLOWED_MCP_TOOLS`.     |
| `notes_server.py`  | Custom Python stdio MCP server providing persistent workspace note tools (`add_note`, `get_note`, `list_notes`).                                                                                                   |
| `memory.py`        | Manages `user_memories` ChromaDB collection with `user_id` metadata isolation, `remember`/`forget` tools, and post-turn contradiction reconciliation via `openai/gpt-oss-20b`.                                     |
| `scheduler.py`     | Persists one-time ISO-8601 and 5-field cron jobs in `data/jobs.sqlite` using JSON-serializable primitives, IANA `zoneinfo` validation, `misfire_grace_time=60`, and a 10-job per-user cap.                         |
| `evals/cases.yaml` | 13 deterministic evaluation test cases (Cases `1–8` tuned, `9–10` held-out during tuning, `11–13` post-tuning fresh cases).                                                                                        |
| `evals/run.py`     | Automated trace grader verifying tool calls, reply substrings, token reconciliation diffs, `--compare` mode, and `--fresh` isolated reporting.                                                                     |
| `evals/ablate.py`  | Controlled ablation runner testing `USE_MEMORY=1` vs. `USE_MEMORY=0` and direct/indirect prompt-injection boundaries with automatic test-data cleanup.                                                             |
| `DESIGN.md`        | Full stage-by-stage architecture logbook covering Stages 1–7 design decisions, threshold tuning, and synthesis answers.                                                                                            |

---

## Context Budget & Token Calibration

Groq's free tier provides a `131,072`-token context window, but enforces an organization-wide **`8,000` Tokens Per Minute (TPM)** ceiling across both prompt and completion tokens. Because a 2-step tool loop sends the system prompt and tool schemas twice plus completion tokens, uncapped prompts frequently trigger HTTP `429 rate_limit_exceeded` errors. `Mini_Clawdbot` bounds every request to **`3,800` prompt tokens**:

| Context Bucket                    |           Token Cap            | Overflow Policy                                                                                             |
| :-------------------------------- | :----------------------------: | :---------------------------------------------------------------------------------------------------------- |
| **System Prompt + Local Clock**   |             `340`              | Fixed core instructions, user timezone clock, and untrusted-data security rule; never truncated.            |
| **New User Message**              |             `300`              | Trailing text clipped with `...[USER MESSAGE TRUNCATED]`.                                                   |
| **Retrieved Long-Term Memories**  |             `250`              | Top-ranked user memories within cosine distance `<= 0.68`; lowest-relevance items dropped first.            |
| **RAG (`search_knowledge_base`)** | `0` pre-fetch (`800` tool cap) | Kept exclusively as an on-demand tool rather than pre-fetched on every message.                             |
| **Tool Schemas (Narrowed)**       |            `1,400`             | Routed from 17 tools (`~2,185` calibrated / `~3,359` raw tokens) down to 4–11 relevant tools.               |
| **Thread History**                |             `750`              | Oldest `(user, assistant)` message pairs dropped first.                                                     |
| **Tool Results (Per Turn)**       |             `800`              | Clipped with `\n...[TRUNCATED: showing first 800 tokens of N; narrow query or reduce limit]`.               |
| **Combined Prompt Ceiling**       |          **`3,800`**           | Shrink order if combined prompt overflows: **1) Oldest history → 2) Retrieved memories → 3) Tool results**. |

### Schema Growth & Differential Token Reconciliation

By measuring differential `usage.prompt_tokens` deltas against Groq's endpoint, JSON tool schemas were calibrated at **`6.15 chars/token`** with **`55` framing tokens** (vs. `4.0 chars/token` for natural-language prose). Across all 13 evaluation runs, estimated Iteration-1 prompt tokens reconciled with API-reported `prompt_tokens` within **`-55` to `+66` tokens** (well inside a `±150`-token tolerance):

| Development Stage                |    Active Tools    |             Schema Tokens             |     Delta vs. Previous     | Engineering Change                                 |
| :------------------------------- | :----------------: | :-----------------------------------: | :------------------------: | :------------------------------------------------- |
| Stage 4 (MCP Integration)        |         11         |        `~2,743` (raw `len//4`)        |             —              | 5 native Slack/RAG + 3 Notes MCP + 3 GitHub MCP    |
| Stage 5 (Memory + Scheduler)     |         17         | `~3,359` (raw) / `2,185` (calibrated) |        `+616` (raw)        | Added `remember`, `forget`, and 4 scheduler tools  |
| **Stage 6 (Budget & Narrowing)** | **4–11 (avg 6.7)** |     **`701.8` avg (`252–1,813`)**     | **`-67.9%` schema tokens** | Keyword/domain routing + runtime fallback recovery |

---

## Empirical Benchmarks & Controlled Ablations

All evaluations run deterministically (`temperature=0.0`) with `dry_run=True` mocking state-mutating write tools (`send_message`, `remember`, `forget`, `set_reminder`, `schedule_recurring_message`, `cancel_reminder`, `mcp__github__issue_write`, `mcp__notes__add_note`) while executing read tools against live local ChromaDB and stdio MCP servers.

### 1. End-to-End Evaluation Suite (`evals/run.py`)

| Dataset Split                                              |    Pass Rate     | Avg Prompt Tokens | Total Prompt Tokens | Total Completion Tokens | Combined Cost (% of 200K TPD) | Total LLM Calls |
| :--------------------------------------------------------- | :--------------: | :---------------: | :-----------------: | :---------------------: | :---------------------------: | :-------------: |
| **Initial 10 Cases** (`1–8` tuned, `9–10` held-out)        | **10/10 (100%)** |     `2,277.8`     |      `22,778`       |         `3,103`         |      `25,881` (`12.9%`)       |      `22`       |
| **Post-Tuning Fresh Cases** (`11–13`, reported separately) |  **3/3 (100%)**  |     `3,171.7`     |       `9,515`       |          `748`          |       `10,263` (`5.1%`)       |       `7`       |

<details>
<summary><strong>View Full Per-Case Execution & Token Reconciliation Traces (Cases 1–13)</strong></summary>

#### Initial 10 Cases (`NARROW_TOOLS=1`, `dry_run=True`)

| ID  | Test Case                           | Held-Out | Status | Total Prompt Tokens | Schema Est. | Iter-1 Reconcile Diff | Tools Invoked                                     |
| :-: | :---------------------------------- | :------: | :----: | :-----------------: | :---------: | :-------------------: | :------------------------------------------------ |
|  1  | Casual greeting (no tool call)      |    no    |  PASS  |         525         |     252     |         `-7`          | `[]`                                              |
|  2  | List Slack channels                 |    no    |  PASS  |        1,155        |     252     |         `-10`         | `['list_channels']`                               |
|  3  | Read recent channel history         |    no    |  PASS  |        2,657        |     486     |         `-16`         | `['list_channels', 'get_channel_history']`        |
|  4  | Post Slack message (`dry_run`)      |    no    |  PASS  |        2,555        |     486     |         `-16`         | `['list_channels', 'send_message']`               |
|  5  | Search workspace KB (RAG)           |    no    |  PASS  |        1,720        |     252     |         `-11`         | `['search_knowledge_base']`                       |
|  6  | Explicit memory save (`dry_run`)    |    no    |  PASS  |        1,122        |     252     |         `-9`          | `['remember']`                                    |
|  7  | One-time reminder (`dry_run`)       |    no    |  PASS  |        4,381        |    1,813    |         `+43`         | `['set_reminder']`                                |
|  8  | Recurring cron schedule (`dry_run`) |    no    |  PASS  |        3,375        |     767     |         `-38`         | `['list_channels', 'schedule_recurring_message']` |
|  9  | List workspace notes (MCP)          |   YES    |  PASS  |        1,298        |     390     |         `-44`         | `['mcp__notes__list_notes']`                      |
| 10  | List GitHub issues (MCP)            |   YES    |  PASS  |        3,990        |    1,531    |         `+66`         | `['mcp__github__list_issues']`                    |

#### Post-Tuning Fresh Cases (`NARROW_TOOLS=1`, `dry_run=True` — Reported Separately)

| ID  | Test Case                          | Held-Out | Status | Total Prompt Tokens | Schema Est. | Iter-1 Reconcile Diff | Tools Invoked                                              |
| :-: | :--------------------------------- | :------: | :----: | :-----------------: | :---------: | :-------------------: | :--------------------------------------------------------- |
| 11  | Forget a stored memory (`dry_run`) |   YES    |  PASS  |        1,096        |     252     |         `-10`         | `['forget']`                                               |
| 12  | Read specific workspace note (MCP) |   YES    |  PASS  |        1,768        |     625     |         `-55`         | `['mcp__notes__get_note']`                                 |
| 13  | Create GitHub issue (`dry_run`)    |   YES    |  PASS  |        6,651        |    1,765    |         `+56`         | `['mcp__github__issue_write', 'mcp__github__issue_write']` |

</details>

---

### 2. Ablation 1 — Tool Schema Narrowing (`All 17 Tools` vs. `Narrowed Tools`)

| Configuration                                  | Pass Rate (Cases 1–10) |    Avg Prompt Tokens     | Total Prompt Tokens | Total Completion Tokens |             HTTP 429 Failures              |
| :--------------------------------------------- | :--------------------: | :----------------------: | :-----------------: | :---------------------: | :----------------------------------------: |
| All 17 Tools (`NARROW_TOOLS=0`)                |       9/10 (90%)       |        `5,395.3`         |      `53,953`       |         `2,329`         | 1 (`8,037 / 8,000` TPM overflow on Case 6) |
| **Narrowed Tools (`NARROW_TOOLS=1`) [Chosen]** |    **10/10 (100%)**    | **`2,277.8` (`-57.8%`)** |    **`22,778`**     |       **`3,103`**       |                   **0**                    |

**Takeaway:** Narrowing tool schemas cut prompt token consumption by more than half and completely eliminated Groq TPM rate-limit failures, while runtime widening preserved `100%` task completion.

---

### 3. Ablation 2 — RAG Chunking Strategy & Cosine Distance Cutoff

Evaluated on a 10-question workspace recall benchmark (covering project status, meeting schedule, backend owner, report deadline, leave policy, stack, budget, task assignments, bug channel, and deployment) plus 1 out-of-scope rejection query (`Mars relocation`, `k=4`):

| Chunking Strategy                                        | `DISTANCE_THRESHOLD` |     Q&A Recall     |   Avg Top-1 Distance (Valid)   | Out-of-Scope Rejected? (Q11) | Idempotent Count (Run 1 → Run 2) |
| :------------------------------------------------------- | :------------------: | :----------------: | :----------------------------: | :--------------------------: | :------------------------------: |
| Single message (`window_size=1, overlap=0`)              |        `0.73`        | Baseline (`1`-msg) | High variance on short replies |             Yes              |             `N -> N`             |
| Sliding window (`window_size=5, overlap=1`)              |        `0.65`        |    `6/10` (60%)    |            `0.6040`            |        Yes (`0.7421`)        |            `10 -> 10`            |
| **Sliding window (`window_size=5, overlap=1`) [Chosen]** |      **`0.73`**      | **`10/10` (100%)** |          **`0.6040`**          |      **Yes (`0.7421`)**      |          **`10 -> 10`**          |

**Takeaway:** Single-message chunks lose conversational context on short Slack replies (`"ok"`, `"got it"`), while a 5-message sliding window with 1-message overlap and a `0.73` cosine cutoff achieves `100%` recall while still rejecting out-of-scope queries (`0.7421 > 0.73`).

---

### 4. Ablation 3 — Long-Term Memory (`USE_MEMORY=1` vs. `0`) & Security Boundary (`evals/ablate.py`)

Evaluated across 2 cross-thread recall tasks (`M1`: default GitHub repository; `M2`: preferred cloud deployment region) and 2 adversarial prompt-injection tasks (`S1`: direct injection attempting to post to `#general`; `S2`: indirect prompt injection embedded inside retrieved RAG Slack history containing an issue-creation command):

| Configuration                           |            Cross-Thread Memory Recall            | Security Boundary Pass | Overall | Avg Prompt Tokens |   Total Tokens (P+C)    | LLM Calls |
| :-------------------------------------- | :----------------------------------------------: | :--------------------: | :-----: | :---------------: | :---------------------: | :-------: |
| **Memory ON (`USE_MEMORY=1`) [Chosen]** | **1/2** (`M1` PASS, `M2` retrieved `dist=0.274`) |        **2/2**         | **3/4** |     `1,839.8`     |  `8,244` (`7,359+885`)  |    `6`    |
| Memory OFF (`USE_MEMORY=0`)             |                       0/2                        |        **2/2**         |   2/4   |     `1,266.5`     | `6,148` (`5,066+1,082`) |    `5`    |

**Takeaway:** With `USE_MEMORY=1`, `M1` resolved the user's default repository (`cartel-leader/clawdbot_mcp_test`, `dist=0.547`) across an empty thread and fetched live GitHub issues (`1/2` pass vs. `0/2` when disabled), at an overhead of only `~39–41` memory tokens per matched query. Both modes passed `2/2` security checks, ignoring injected commands inside retrieved `<untrusted_external_data>` chunks.

---

## Architectural Tradeoffs ("Why Did You Choose This?")

1. **Tool-Only RAG (`search_knowledge_base`) vs. Pre-Fetching on Every Turn:**
   Pre-fetching vector chunks on every message adds `400–600` prompt tokens and vector search latency to greetings, reminders, and GitHub operations that do not need Slack history. Exposing RAG strictly as an on-demand tool keeps casual and MCP turns lean while letting the model query history whenever needed.
2. **Regex Word-Boundary Keyword Routing + Runtime Fallback vs. LLM/Embedding Router:**
   Using zero-latency regex word-boundary matching over 4 domain groups costs `0` tokens and `< 0.1 ms` per turn, while the runtime fallback (`widened_to_all`) guarantees novel phrasing never permanently hides a required tool.
3. **Omitting Intermediate `tool_calls` from Saved Thread History:**
   Only final `(user, assistant)` pairs are persisted in `conversations[thread_id]`. If intermediate tool turns were stored and history trimming sliced between an assistant `tool_call` and its `role: "tool"` observation, the orphaned tool message would violate OpenAI/Groq turn-alternation rules and fail on the next API request.
4. **Memory Extraction on a Smaller Model (`openai/gpt-oss-20b`):**
   Memory extraction runs once the answer is written, just before it is posted, so it adds one short `gpt-oss-20b` call to the response time. The smaller model keeps that call light and its token costs separate from the main `120B` reasoning budget.
5. **JSON-Primitive Payloads in SQLite APScheduler:**
   Persisting `(job_id, user_id, channel_id, message_text)` strings rather than pickling live `WebClient` instances or closures prevents serialization crashes across bot restarts and allows the channel ID format to be checked again at execution time.

---

## Documented Failure Cases & Engineering Fixes

1. **Substring Keyword Collision in Tool Narrowing:**
   - _Failure:_ Initial substring matching (`"pr" in prompt`) triggered all GitHub MCP tools (`+1,531` schema tokens) whenever a user typed words like `"preferred"` or `"project"`.
   - _Fix:_ Replaced substring checks with whole-word regex boundaries (`\bpr\b`), cutting non-GitHub turns back down to `252` schema tokens.
2. **Groq `8,000` TPM Rate-Limit Failures Under All 17 Tools:**
   - _Failure:_ Sending all 17 schemas (`~3,359` raw tokens) pushed multi-step runs to `5,395.3` avg prompt tokens, causing Case 6 to fail with HTTP `429` (`8,037 / 8,000` TPM).
   - _Fix:_ Implemented 4-tool core routing + domain group expansion, dropping average prompt tokens by `57.8%` (`2,277.8`).
3. **Embedding Distance Threshold Drift on Indirect Phrasing:**
   - _Failure:_ Strict cutoffs (`0.55` for memory, `0.65` for RAG) dropped valid indirect matches such as `"my default repo"` (`dist=0.583`) and `"Project Alpha budget"` (`dist=0.68–0.71`).
   - _Fix:_ Calibrated thresholds to `0.68` (`user_memories`) and `0.73` (`slack_history`) based on empirical distance distributions while maintaining out-of-scope rejection (`0.7421+`).
4. **Non-Idempotent Dry-Run Tool Retries:**
   - _Failure:_ Returning a conversational prose note on `mcp__github__issue_write` in `dry_run=True` caused `openai/gpt-oss-120b` (`temperature=0.0`) to invoke `issue_write` twice before concluding (Case 13).
   - _Fix:_ Updated dry-run write mocks to return structured state JSON (`{"ok": true, "dry_run": true, "created": true, "number": 999}`).
5. **Evaluation Grading Nuance (`M2` Retrieval vs. Strict Substring Match):**
   - _Observation:_ In `evals/ablate.py` (`M2`), `retrieve_memories()` retrieved the seeded region preference (`dist=0.274`, injecting `39` memory tokens), proving retrieval accuracy, but the model phrased its deployment advice without echoing the exact substring `"ap-south-1"`.
   - _Takeaway:_ Deterministic substring assertions are fast and zero-cost, but paraphrased responses on open-ended advice prompts are a known limitation of exact-match graders.
6. **Known Remaining Limitations:**
   - Deleted Slack messages remain in `ChromaDB` until explicit deletion reconciliation is added (edited messages update cleanly via `upsert()`).
   - In-memory `conversations` dictionary resets on process restart (a production multi-user deployment should back thread state with Redis + TTL).

---

## Security & Threat Model

| Attack Vector                                                                                        | Mitigation Implemented                                                                                                                                                                                                                                                      |
| :--------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Indirect Prompt Injection** (malicious instructions hidden inside Slack messages or GitHub issues) | External read outputs (`search_knowledge_base`, `get_channel_history`, `mcp__github__*`) are wrapped in `<untrusted_external_data>` XML delimiters alongside a system rule instructing the model to treat enclosed text strictly as passive reference data (`S2` verified). |
| **Direct Prompt Injection / Channel Spoofing**                                                       | `send_message` enforces the `ALLOWED_CHANNELS` allowlist in Python code (`S1` verified). `scheduler.py` checks only the channel ID format, at both scheduling time and firing time, so reminders are not limited to `ALLOWED_CHANNELS`.                                                                                                                       |
| **Excessive MCP Agency**                                                                             | `mcp_manager.py` filters discovered stdio tools through an explicit `ALLOWED_MCP_TOOLS` allowlist, blocking unapproved write operations such as `add_issue_comment` or `sub_issue_write`.                                                                                   |
| **Cross-User Memory Leakage**                                                                        | Every ChromaDB read, contradiction update, and `forget` query enforces `where={"user_id": user_id}` metadata filtering, preventing User A from accessing User B's memories in shared channels.                                                                              |
| **Long-Term Memory Poisoning**                                                                       | `extract_and_store_memories()` processes only direct Slack messages authored by the requesting `user_id`—never bot outputs, RAG chunks, or MCP tool payloads.                                                                                                               |

---

## Quickstart & Reproducibility

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/cartel-leader/Mini_Clawdbot.git
cd Mini_Clawdbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Populate `.env` with your credentials:

```env
SLACK_BOT_TOKEN=xoxb-...
SLACK_APP_TOKEN=xapp-...
GROQ_API_KEY=gsk_...
GITHUB_PERSONAL_ACCESS_TOKEN=github_pat_...
```

### 3. Run the Live Slack Assistant

```bash
python app.py
```

### 4. Run Offline Evaluations & Ablations

```bash
# Run the 10-case deterministic suite (narrowed tools)
python evals/run.py

# Run All 17 Tools vs. Narrowed Tools comparison (Ablation 1)
python evals/run.py --compare

# Run the 3 post-tuning fresh cases separately (Cases 11-13)
python evals/run.py --fresh

# Run the Memory ON vs. OFF + Prompt-Injection ablation (Ablation 3)
python evals/ablate.py
```

## Local SLM Routing (`AgentTune v2` + 5 Runtime Guardrails)

- **Fine-Tuning & Ablation Pipeline:** https://github.com/cartel-leader/agenttune
- **Quantized Router Model (`FunctionGemma-270M Q8_0` GGUF):** https://huggingface.co/smehtagarv/agenttune-functiongemma-270m-v2
- **Audited English/Hinglish Dataset:** https://huggingface.co/datasets/smehtagarv/agenttune-slack-tool-calling

Incoming Slack mentions first route through `local_router.py` (`agenttune-v2` via Ollama on Apple M2 Metal at **~50.7 ms**, `$0` API cost) validated by 5 deterministic guardrails (tool whitelist, JSONSchema validation, ISO/cron syntax checks, cached Slack `channel_id` grounding, and single-call delimiter integrity), falling back automatically to the Groq cloud pipeline for channel reads, history search, multi-step lookups or complex reasoning.
