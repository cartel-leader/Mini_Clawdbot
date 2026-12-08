import os
from datetime import datetime
from zoneinfo import ZoneInfo
from groq import Groq
from slack_sdk import WebClient
from tools import execute_tool, get_all_tools
from memory import retrieve_memories, extract_and_store_memories
from scheduler import get_user_timezone

llm = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-120b"
MAX_ITERATIONS = 5


def call_groq_with_tools(messages: list):
    """Plumbing: calls Groq with all active tools and returns (assistant_message, total_tokens)."""
    active_tools = get_all_tools()
    print(f"[Agent] Active tools ({len(active_tools)}): {[t['function']['name'] for t in active_tools]}")
    response = llm.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=active_tools,
        tool_choice="auto",
    )
    usage_tokens = getattr(response.usage, "total_tokens", 0)
    return response.choices[0].message, usage_tokens


def format_assistant_tool_call(msg) -> dict:
    """Plumbing: converts Groq's assistant message object into the strict dict format required on the next turn."""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ],
    }


def format_tool_result(tool_call_id: str, result_str: str) -> dict:
    """Plumbing: strict message format Groq expects for each executed tool result."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": result_str,
    }


def run_agent(
    slack_client: WebClient,
    messages: list,
    user_id: str = "default_user",
    channel_id: str = "",
) -> str:
    latest_user_text = next(
        (
            m["content"]
            for m in reversed(messages)
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ),
        "",
    )

    # 1. Read path: inject localized user clock + relevant user-scoped memories into system prompt
    tz_name = get_user_timezone(user_id)
    now_local = datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M:%S %A")
    memory_block = retrieve_memories(user_id=user_id, query=latest_user_text)

    if messages and messages[0].get("role") == "system":
        messages[0]["content"] += (
            f"\n\nCurrent local time for user ({tz_name}): {now_local}."
            f"{memory_block}"
        )

    main_llm_calls = 0
    main_tokens = 0
    final_reply = "Sorry, I couldn't complete your request after max step limits."

    for i in range(MAX_ITERATIONS):
        print(f"\n[Agent] --- Iteration {i + 1} / {MAX_ITERATIONS} ---")
        msg, tokens = call_groq_with_tools(messages)
        main_llm_calls += 1
        main_tokens += tokens

        if not msg.tool_calls:
            print("[Agent] Decision : Final answer ready.")
            final_reply = msg.content or "Done."
            break

        print(f"[Agent] Decision: Requested {len(msg.tool_calls)} tool call(s).")
        messages.append(format_assistant_tool_call(msg))

        for tc in msg.tool_calls:
            tool_name = tc.function.name
            tool_args = tc.function.arguments
            print(f"[Agent] Executing tool: {tool_name} with args: {tool_args}")

            result = execute_tool(
                slack_client,
                tool_name,
                tool_args,
                user_id=user_id,
                channel_id=channel_id,
            )
            print(f"[Agent] Tool result: {result}")
            messages.append(format_tool_result(tc.id, result))

    # 2. Write path: extract durable facts from user-authored text only
    ext_stats = extract_and_store_memories(user_id=user_id, user_message=latest_user_text)
    print(
        f"[Turn Cost] Main calls: {main_llm_calls} ({MODEL}, {main_tokens} tokens) | "
        f"Extraction calls: {ext_stats['llm_calls']} ({ext_stats['tokens']} tokens)"
    )
    return final_reply