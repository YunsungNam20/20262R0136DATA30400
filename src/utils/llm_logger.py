"""GPT-4o mini wrapper: enforces the 1,000-call limit and logs every prompt/output.

Thread-safe: a call number is reserved under a lock before the request is sent,
so concurrent workers can never exceed the limit. Failed requests are logged too.
"""
import json
import threading
import time
from pathlib import Path

MODEL = "gpt-4o-mini"
MAX_CALLS = 1000
LOG_PATH = Path("llm_logs/calls.jsonl")
_lock = threading.Lock()
_reserved = None


def count_calls() -> int:
    if not LOG_PATH.exists():
        return 0
    with open(LOG_PATH, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _reserve() -> int:
    global _reserved
    with _lock:
        if _reserved is None:
            _reserved = count_calls()
        if _reserved >= MAX_CALLS:
            raise RuntimeError(f"LLM call budget exhausted ({_reserved}/{MAX_CALLS})")
        _reserved += 1
        return _reserved


def _log(rec):
    with _lock:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call_llm(messages, max_tokens=12000, json_mode=True, temperature=0.7, seed=42):
    from openai import OpenAI

    n = _reserve()
    client = OpenAI(max_retries=5)  # backs off on rate limits (429)
    kwargs = dict(model=MODEL, messages=messages, max_tokens=max_tokens,
                  temperature=temperature, seed=seed)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    rec = {"call_no": n, "time": t0, "model": MODEL, "messages": messages}
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:
        _log({**rec, "output": None, "error": repr(e)})
        raise
    output = resp.choices[0].message.content
    usage = resp.usage.model_dump() if resp.usage else {}
    _log({**rec, "output": output, "usage": usage})
    return output, usage
