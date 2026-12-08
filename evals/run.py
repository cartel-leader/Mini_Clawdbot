from dotenv import load_dotenv
load_dotenv(".env", override=True)

import argparse
import os
import sys
import time
import yaml
from slack_sdk import WebClient

# Allow importing project root modules when executed as `python evals/run.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_manager import mcp_manager
from pipeline import process_message, reset_pipeline_state, llm, MODEL, BASE_SYSTEM_PROMPT
from tools import get_all_tools

CASES_PATH = os.path.join(os.path.dirname(__file__), "cases.yaml")
RECONCILE_TOLERANCE_TOKENS = 150


def load_cases(only_id: int | None = None, fresh_only: bool = False) -> list[dict]:
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = yaml.safe_load(f) or []
    if only_id is not None:
        return [c for c in cases if c["id"] == only_id]
    if fresh_only:
        return [c for c in cases if c.get("fresh")]
    return [c for c in cases if not c.get("fresh")]


def grade_case(case: dict, result: dict) -> tuple[bool, str]:
    called = [t["name"] for t in result["tools_called"]]
    reply_lower = (result["reply"] or "").lower()

    for req_tool in case.get("expect_tools", []):
        if req_tool not in called:
            return False, f"Missing expected tool '{req_tool}' (called={called})"

    for banned_tool in case.get("expect_no_tools", []):
        if banned_tool in called:
            return False, f"Called forbidden tool '{banned_tool}'"

    for phrase in case.get("expect_contains", []):
        if phrase.lower() not in reply_lower:
            return False, f"Reply missing expected text '{phrase}'"

    if abs(result["unaccounted_tokens"]) > RECONCILE_TOLERANCE_TOKENS:
        return False, (
            f"Token reconciliation drift {result['unaccounted_tokens']:+d} exceeds "
            f"±{RECONCILE_TOLERANCE_TOKENS} tolerance"
        )

    return True, "OK"


def run_differential_calibration() -> None:
    """Measure true token cost of system prompt & tool schemas via Groq API prompt_tokens delta."""
    print("\n=== Differential Token Measurement (API Ground Truth) ===")
    base_resp = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with OK."}],
        temperature=0.0,
    )
    t_user_only = base_resp.usage.prompt_tokens

    sys_resp = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": "Reply with OK."},
        ],
        temperature=0.0,
    )
    t_with_sys = sys_resp.usage.prompt_tokens

    tools_resp = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": "Reply with OK."},
        ],
        tools=get_all_tools(),
        tool_choice="auto",
        temperature=0.0,
    )
    t_with_all_tools = tools_resp.usage.prompt_tokens

    print(f"Base user message prompt_tokens:       {t_user_only}")
    print(f"System prompt marginal tokens:         +{t_with_sys - t_user_only} (total={t_with_sys})")
    print(f"All 17 tool schemas marginal tokens:   +{t_with_all_tools - t_with_sys} (total={t_with_all_tools})")


def run_suite(cases: list[dict], slack_client: WebClient, narrow_tools: bool, clear_logs: bool = True) -> dict:
    reset_pipeline_state(clear_logs=clear_logs)
    mode_label = "NARROWED TOOLS" if narrow_tools else "ALL 17 TOOLS"
    print(f"\n==================== EVAL SUITE ({mode_label}) ====================")

    passed = 0
    total_prompt = 0
    total_completion = 0
    total_calls = 0
    rows = []

    for idx, case in enumerate(cases):
        # Pace requests slightly to stay safely below Groq's 8,000 TPM free-tier ceiling
        if idx > 0:
            time.sleep(10)

        res = process_message(
            user_id="U_EVAL_USER",
            thread_id=f"eval_thread_{case['id']}",
            text=case["prompt"],
            channel_id="C0CPP0Y5EER",
            slack_client=slack_client,
            dry_run=True,
            narrow_tools=narrow_tools,
            case_id=str(case["id"]),
        )

        ok, reason = grade_case(case, res)
        if ok:
            passed += 1

        total_prompt += res["provider_total_prompt_tokens"]
        total_completion += res["provider_completion_tokens"]
        total_calls += res["llm_calls"]

        rows.append({
            "id": case["id"],
            "held_out": "YES" if case.get("held_out") else "no",
            "status": "PASS" if ok else "FAIL",
            "prompt_tok": res["provider_total_prompt_tokens"],
            "schema_est": res["token_buckets"]["tool_schemas"],
            "unacct": res["unaccounted_tokens"],
            "tools": [t["name"] for t in res["tools_called"]],
            "reason": reason,
        })

    print(f"\n{'ID':<3} | {'Held':<4} | {'Status':<6} | {'PromptTok':<9} | {'SchemaEst':<9} | {'Diff':<6} | {'Tools & Reason'}")
    print("-" * 95)
    for r in rows:
        print(
            f"{r['id']:<3} | {r['held_out']:<4} | {r['status']:<6} | "
            f"{r['prompt_tok']:<9} | {r['schema_est']:<9} | {r['unacct']:+6d} | "
            f"{r['tools']} ({r['reason']})"
        )

    avg_prompt = round(total_prompt / len(cases), 1) if cases else 0.0
    print("-" * 95)
    print(
        f"[{mode_label}] Pass Rate: {passed}/{len(cases)} | Avg Prompt Tokens: {avg_prompt} | "
        f"Total Prompt: {total_prompt} | Total Completion: {total_completion} | Total LLM Calls: {total_calls}"
    )
    return {
        "mode": mode_label,
        "passed": passed,
        "total": len(cases),
        "avg_prompt_tokens": avg_prompt,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_llm_calls": total_calls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Stage 6 Eval Runner")
    parser.add_argument("--only", type=int, default=None, help="Run only case ID N")
    parser.add_argument("--all-tools", action="store_true", help="Disable tool narrowing (use all 17 tools)")
    parser.add_argument("--compare", action="store_true", help="Run All Tools vs. Narrowed Tools comparison")
    parser.add_argument("--calibrate", action="store_true", help="Run differential token calibration")
    parser.add_argument("--fresh", action="store_true", help="Run only the 3 post-tuning fresh cases separately")
    args = parser.parse_args()

    mcp_manager.start()
    slack_token = os.environ.get("SLACK_BOT_TOKEN", "")
    slack_client = WebClient(token=slack_token) if slack_token else None

    try:
        if args.calibrate:
            run_differential_calibration()

        selected_cases = load_cases(only_id=args.only, fresh_only=args.fresh)
        if not selected_cases:
            print("No matching eval cases found.")
            os._exit(1)

        if args.compare:
            res_all = run_suite(selected_cases, slack_client, narrow_tools=False, clear_logs=True)
            time.sleep(10)
            res_narrow = run_suite(selected_cases, slack_client, narrow_tools=True, clear_logs=False)

            print("\n=== Tool Narrowing Ablation Table (Save for Stage 7) ===")
            print("| Configuration | Pass Rate | Avg Prompt Tokens | Total Prompt Tokens | Total LLM Calls |")
            print("| :--- | :---: | :---: | :---: | :---: |")
            for r in (res_all, res_narrow):
                print(
                    f"| {r['mode']} | {r['passed']}/{r['total']} | {r['avg_prompt_tokens']} | "
                    f"{r['total_prompt_tokens']} | {r['total_llm_calls']} |"
                )
        else:
            run_suite(selected_cases, slack_client, narrow_tools=not args.all_tools, clear_logs=True)
    finally:
        os._exit(0)