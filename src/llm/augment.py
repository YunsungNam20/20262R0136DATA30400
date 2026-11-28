"""GPT-4o mini augmentation from product metadata only (no review text is sent)."""
import argparse
import json
from pathlib import Path

from src.utils.cands import load_data
from src.utils.llm_logger import MAX_CALLS, count_calls, call_llm

OUT = Path("llm_outputs")
RAW = OUT / "raw.jsonl"

SYSTEM = (
    "You help build a product search engine for a home & kitchen store. "
    "Given product listings written by sellers, write how real customers would talk about "
    "each product in their reviews. Use only the listing information; you may infer typical "
    "usage scenarios, related everyday expressions and synonyms. Do not invent brand names "
    "or specs that contradict the listing."
)

INSTR = (
    "For EACH product below, return:\n"
    '- "k": 8 short phrases a customer might use for this product (synonyms, casual names, '
    "use cases, notable attributes like color/material/size)\n"
    '- "r": 2 short realistic customer reviews (1-2 sentences each, varied tone)\n'
    'Return JSON: {"items": {"<id>": {"k": [...], "r": [...]}, ...}} with every id exactly once.'
)


def clip(s, n):
    w = (s or "").split()
    return " ".join(w[:n])


def product_block(i, it):
    parts = [f"id: {i}", f"title: {clip(it['title'], 40)}"]
    if it["store"]:
        parts.append(f"store: {clip(it['store'], 8)}")
    if it["features"]:
        parts.append(f"features: {clip(it['features'], 60)}")
    if it["description"]:
        parts.append(f"description: {clip(it['description'], 50)}")
    return "\n".join(parts)


def load_done():
    done = {}
    if RAW.exists():
        for line in open(RAW, encoding="utf-8"):
            done.update(json.loads(line))
    return done


def write_outputs(done):
    exp, syn = {}, {}
    for k, v in done.items():
        kw = [x for x in v.get("k", []) if isinstance(x, str)]
        rv = [x for x in v.get("r", []) if isinstance(x, str)]
        exp[k] = " ; ".join(kw) + (" | " + " ".join(rv) if rv else "")
        syn[k] = rv
    (OUT / "expansions.json").write_text(json.dumps(exp, ensure_ascii=False))
    (OUT / "synthetic.json").write_text(json.dumps(syn, ensure_ascii=False))
    print(f"saved: expansions {len(exp):,}, synthetic {len(syn):,} items")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_call", type=int, default=60, help="items per request")
    p.add_argument("--max_calls", type=int, default=0, help="max API calls in this run")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--train_items_last", action="store_true", default=True,
                   help="process items without training reviews first")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data = load_data()
    items = data["items"]
    done = load_done()
    train_items = set(r["gold"] for r in data["splits"]["full"])
    order = sorted(range(len(items)), key=lambda i: (args.train_items_last and i in train_items, i))
    todo = [i for i in order if str(i) not in done]
    batches = [todo[s:s + args.per_call] for s in range(0, len(todo), args.per_call)]

    used = count_calls()
    print(f"remaining items {len(todo):,} -> {len(batches)} calls needed | used {used}/{MAX_CALLS}")
    if args.dry_run:
        if batches:
            user = INSTR + "\n\n" + "\n\n".join(product_block(i, items[i]) for i in batches[0])
            n_words = len((SYSTEM + user).split())
            print("----- first request -----\n" + user[:3000] + "\n...")
            print(f"per call: ~{n_words * 1.4:,.0f} input / ~{args.per_call * 110:,} output tokens (est.)")
            print(f"total: ~{n_words * 1.4 * len(batches) / 1e6:.1f}M input, "
                  f"~{args.per_call * 110 * len(batches) / 1e6:.1f}M output tokens")
        return
    if used + len(batches) > MAX_CALLS:
        print(f"warning: {MAX_CALLS - used} calls left, not enough for all items")

    budget = min(args.max_calls or 0, MAX_CALLS - used)
    for bi, batch in enumerate(batches[:budget]):
        user = INSTR + "\n\n" + "\n\n".join(product_block(i, items[i]) for i in batch)
        try:
            out, usage = call_llm([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": user}])
            got = json.loads(out).get("items", {})
        except Exception as e:
            print(f"[{bi}] failed: {e}")
            continue
        got = {k: v for k, v in got.items() if k.isdigit() and int(k) in set(batch)}
        with open(RAW, "a", encoding="utf-8") as f:
            f.write(json.dumps(got, ensure_ascii=False) + "\n")
        done.update(got)
        print(f"[{bi + 1}/{budget}] {len(got)}/{len(batch)} items, usage={usage}")

    write_outputs(done)
    print(f"total calls used: {count_calls()}/{MAX_CALLS}")


if __name__ == "__main__":
    main()
