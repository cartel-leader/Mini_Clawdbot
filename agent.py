import os
from groq import Groq
from slack_sdk import WebClient
from tools import execute_tool, get_all_tools

llm = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-120b"
MAX_ITERATIONS = 5



def call_groq_with_tools(messages: list):
    """Plumbing: calls Groq with TOOLS_SCHEMA and returns the assistant message object."""
    active_tools = get_all_tools()
    print(f"[Agent] Active tools ({len(active_tools)}): {[t['function']['name'] for t in active_tools]}")
    response = llm.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=active_tools,
        tool_choice="auto",
    )
    return response.choices[0].message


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


def run_agent(slack_client: WebClient, messages: list) -> str:
   

    for i in range(MAX_ITERATIONS):
        print(f"\n[Agent] --- Iteration {i + 1} / {MAX_ITERATIONS} ---")
        msg = call_groq_with_tools(messages)

        if not msg.tool_calls:
            print("[Agent] Decision : Final answer ready.")
            return msg.content or "Done."

        print(f"[Agent] Decision: Requested {len(msg.tool_calls)} tool call(s).")
        messages.append(format_assistant_tool_call(msg))

        for tc in msg.tool_calls:
            tool_name = tc.function.name
            tool_args = tc.function.arguments
            print(f"[Agent] Executing tool: {tool_name} with args: {tool_args}")

            result = execute_tool(slack_client, tool_name, tool_args)
            print(f"[Agent] Tool result: {result}")

            messages.append(format_tool_result(tc.id, result))

    print("[Agent] Reached maximum iterations without a final answer.")
    return "Sorry, I couldn't complete your request after max step limits. "


    