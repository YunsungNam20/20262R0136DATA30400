"""GPT-4o mini wrapper: enforces the 1,000-call limit and logs every prompt/output."""
import json
import time
from pathlib import Path

MODEL = "gpt-4o-mini"
MAX_CALLS = 1000
LOG_PATH = Path("llm_logs/calls.jsonl")


def count_calls() -> int:
    if not LOG_PATH.exists():
        return 0
    with open(LOG_PATH, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def call_llm(messages, max_tokens=12000, json_mode=True, temperature=0.7, seed=42):
    from openai import OpenAI

    n = count_calls()
    if n >= MAX_CALLS:
        raise RuntimeError(f"LLM call budget exhausted ({n}/{MAX_CALLS})")

    client = OpenAI()
    kwargs = dict(model=MODEL, messages=messages, max_tokens=max_tokens,
                  temperature=temperature, seed=seed)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    resp = client.chat.completions.create(**kwargs)
    output = resp.choices[0].message.content
    usage = resp.usage.model_dump() if resp.usage else {}

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"call_no": n + 1, "time": t0, "model": MODEL,
                            "messages": messages, "output": output, "usage": usage},
                           ensure_ascii=False) + "\n")
    return output, usage
