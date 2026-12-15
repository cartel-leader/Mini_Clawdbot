"""Local FunctionGemma-270M (Ollama) router with 5 runtime hallucination guardrails
and automatic fallback to Groq for Mini_Clawdbot."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests
from jinja2 import BaseLoader, Environment
from jsonschema import ValidationError, validate

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "agenttune-v2")
OLLAMA_TIMEOUT_SEC = float(os.getenv("OLLAMA_TIMEOUT_SEC", "2.5"))

# Resolves /Users/garv/aiml_projects/agenttune automatically
_DEFAULT_AGENTTUNE = Path(__file__).resolve().parent.parent / "agenttune"
AGENTTUNE_ROOT = Path(os.getenv("AGENTTUNE_ROOT", str(_DEFAULT_AGENTTUNE)))
TOOLS_PATH = AGENTTUNE_ROOT / "data" / "tools.json"
ADAPTER_DIR = AGENTTUNE_ROOT / "adapter_v2"

# Matches FunctionGemma output with or without Ollama-stripped <end_function_call>
CALL_RE = re.compile(
    r"^<start_function_call>call:([a-zA-Z0-9_]+)\{(.*)\}(?:<end_function_call>)?$",
    re.DOTALL,
)
ARG_RE = re.compile(r"([a-zA-Z0-9_]+):(?:<escape>(.*?)<escape>|([^,}]*))", re.DOTALL)


def _load_template():
    cfg = json.loads((ADAPTER_DIR / "tokenizer_config.json").read_text())
    jinja_file = ADAPTER_DIR / "chat_template.jinja"
    template_str = jinja_file.read_text() if jinja_file.exists() else cfg["chat_template"]

    def _raise_exc(msg: str):
        raise ValueError(msg)

    env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    env.globals["raise_exception"] = _raise_exc
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env.from_string(template_str), cfg.get("bos_token", "<bos>")


_TEMPLATE, _BOS = _load_template()
_TOOLS = json.loads(TOOLS_PATH.read_text())
_SCHEMA_MAP = {
    (t["function"]["name"] if "function" in t else t["name"]): (
        t["function"]["parameters"] if "function" in t else t["parameters"]
    )
    for t in _TOOLS
}


def build_prompt(user_text: str, now_iso: str) -> str:
    dev_msg = (
        "You are a model that can do function calling with the following functions.\n"
        f"Current datetime: {now_iso}\n"
        "Rules:\n"
        "- Use channel_id (e.g. CXXXXXXXXXX), never a #channel name. If only a #name is given, call list_channels first.\n"
        "- If required details (channel, time, query, or message text) are missing or ambiguous, do not call any tool—ask a clarifying question instead."
    )
    rendered = _TEMPLATE.render(
        messages=[
            {"role": "developer", "content": dev_msg},
            {"role": "user", "content": user_text},
        ],
        tools=_TOOLS,
        add_generation_prompt=True,
        bos_token=_BOS,
    )
    return rendered[len(_BOS):] if rendered.startswith(_BOS) else rendered


def _parse_args(raw_args: str) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if not raw_args:
        return args
    for am in ARG_RE.finditer(raw_args):
        key = am.group(1)
        if am.group(2) is not None:
            args[key] = am.group(2)
        else:
            val = am.group(3).strip()
            if val.isdigit():
                args[key] = int(val)
            elif val in ("true", "false"):
                args[key] = val == "true"
            else:
                args[key] = val
    return args


def parse_and_validate(
    raw_output: str,
    valid_channel_ids: set[str] | None = None,
    valid_job_ids: set[str] | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Runs all 5 deterministic runtime hallucination checks (<1 ms)."""
    text = raw_output.strip()

    # Check 5a: Valid clarifying/direct text response (no function call tags)
    if "<start_function_call>" not in text and "<end_function_call>" not in text:
        if not text:
            return False, None, "empty_response"
        return True, None, "clarification_or_chat"

    # Check 5b: Single well-formed call (rejects truncated or multi-call outputs)
    if text.count("<start_function_call>") != 1 or text.count("<end_function_call>") > 1:
        return False, None, "malformed_or_multi_call"

    m = CALL_RE.match(text)
    if not m:
        return False, None, "syntax_parse_error"

    tool_name, raw_args = m.group(1), m.group(2).strip()

    # Check 1: Allowed tool name (catches invented tools)
    if tool_name not in _SCHEMA_MAP:
        return False, None, f"hallucinated_tool:{tool_name}"

    args = _parse_args(raw_args)
    schema = _SCHEMA_MAP[tool_name]

    # Check 2 & 3: JSONSchema validation (invented keys, missing required keys, types, enums)
    extra_keys = set(args.keys()) - set(schema.get("properties", {}).keys())
    if extra_keys:
        return False, None, f"hallucinated_arg_keys:{sorted(extra_keys)}"
    try:
        validate(instance=args, schema=schema)
    except ValidationError as exc:
        return False, None, f"schema_violation:{exc.message}"

    # Check 3b: Domain format checks (ISO timestamp & 5-field cron)
    if "run_at_iso" in args:
        try:
            datetime.fromisoformat(str(args["run_at_iso"]))
        except ValueError:
            return False, None, f"invalid_iso:{args['run_at_iso']}"
    if "cron_expr" in args and len(str(args["cron_expr"]).split()) != 5:
        return False, None, f"invalid_cron:{args['cron_expr']}"

    # Check 4: Live Slack entity / job ID grounding (prevents fabricated IDs)
    if "channel_id" in args:
        cid = str(args["channel_id"])
        if not re.match(r"^C[A-Z0-9]{8,}$", cid):
            return False, None, f"invalid_channel_format:{cid}"
        if valid_channel_ids is not None and cid not in valid_channel_ids:
            return False, None, f"hallucinated_channel_id:{cid}"

    if "job_id" in args and valid_job_ids is not None and str(args["job_id"]) not in valid_job_ids:
        return False, None, f"hallucinated_job_id:{args['job_id']}"

    return True, {"tool": tool_name, "args": args}, "ok"


def route_message(
    user_text: str,
    now_iso: str,
    groq_fallback_fn: Callable[[str, str], Any],
    valid_channel_ids: set[str] | None = None,
    valid_job_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Routes via local Ollama first; falls back to Groq on any guardrail failure or timeout."""
    t0 = time.perf_counter()
    try:
        prompt = build_prompt(user_text, now_iso)
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "30m"},
            timeout=OLLAMA_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        raw_out = resp.json().get("response", "")
        ok, parsed, reason = parse_and_validate(raw_out, valid_channel_ids, valid_job_ids)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if ok:
            return {
                "backend": "local_ollama",
                "latency_ms": lat_ms,
                "call": parsed,
                "raw": raw_out,
                "reason": reason,
            }
        fallback_reason = f"guardrail:{reason}"
    except Exception as exc:
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fallback_reason = f"ollama_error:{type(exc).__name__}"

    groq_result = groq_fallback_fn(user_text, now_iso)
    return {
        "backend": "groq_fallback",
        "local_latency_ms": lat_ms,
        "reason": fallback_reason,
        "result": groq_result,
    }
