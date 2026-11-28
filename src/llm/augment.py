"""GPT-4o mini augmentation from product metadata only (no review text is sent)."""
import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.utils.cands import load_data
from src.utils.llm_logger import LOG_PATH, MAX_CALLS, count_calls, call_llm

OUT = Path("llm_outputs")
RAW = OUT / "raw.jsonl"

SYSTEM = (
    "You help build a product search engine for an online store. "
    "Many listings are near-duplicates of each other (e.g. many similar bar stools), so the "
    "search engine must tell them apart. Given product listings written by sellers, write how "
    "real customers would talk about each product in their reviews, focusing on what makes "
    "this exact product different from similar ones. Use only the listing information; you may "
    "infer typical usage scenarios, everyday expressions and synonyms. Do not invent brand "
    "names or specs that contradict the listing."
)

INSTR = (
    "For EACH product below, return:\n"
    '- "k": 10 short phrases a customer might use for this product: first the distinguishing '
    "details (brand, model, color, material, size/dimensions, quantity, compatible devices), "
    "then casual names, synonyms and use cases\n"
    '- "r": 2 short realistic customer reviews (1-2 sentences each, varied tone)\n'
    'Return JSON: {"items": {"<id>": {"k": [...], "r": [...]}, ...}} with every id exactly once.\n'
    "Never use the double-quote character inside a string (write inches as in, e.g. 20 in x 30 in)."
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


def parse_output(out):
    """Strict JSON first; fall back to a lenient repair (e.g. unescaped inch marks)."""
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        import json_repair
        return json_repair.loads(out)


def clean(got, ids):
    if not isinstance(got, dict):
        return {}
    got = got.get("items", {})
    if not isinstance(got, dict):
        return {}
    return {k: v for k, v in got.items()
            if isinstance(k, str) and k.isdigit() and int(k) in ids
            and isinstance(v, dict) and isinstance(v.get("k"), list)}


def recover_from_logs(done):
    """Re-parse every logged output (including ones that failed to parse) without new calls."""
    if not LOG_PATH.exists():
        return {}
    found = {}
    for line in open(LOG_PATH, encoding="utf-8"):
        rec = json.loads(line)
        if not rec.get("output"):
            continue
        ids = {int(x) for x in re.findall(r"^id: (\d+)$", rec["messages"][-1]["content"], re.M)}
        try:
            got = clean(parse_output(rec["output"]), ids)
        except Exception:
            continue
        found.update({k: v for k, v in got.items() if k not in done})
    return found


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
    p.add_argument("--max_calls", type=int, default=0, help="max API calls in this run (0 = all)")
    p.add_argument("--workers", type=int, default=6, help="parallel requests")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--train_items_last", action="store_true", default=True,
                   help="process items without training reviews first")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    data = load_data()
    items = data["items"]
    done = load_done()
    rec = recover_from_logs(done)
    if rec:
        with open(RAW, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done.update(rec)
        print(f"recovered {len(rec):,} items from logged outputs (no new calls)")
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
            print(f"per call: ~{n_words * 1.4:,.0f} input / ~{args.per_call * 130:,} output tokens (est.)")
            print(f"total: ~{n_words * 1.4 * len(batches) / 1e6:.1f}M input, "
                  f"~{args.per_call * 130 * len(batches) / 1e6:.1f}M output tokens")
        return
    if used + len(batches) > MAX_CALLS:
        print(f"warning: {MAX_CALLS - used} calls left, not enough for all items")

    budget = min(args.max_calls or len(batches), MAX_CALLS - used, len(batches))
    lock = threading.Lock()

    def run(bi, batch):
        user = INSTR + "\n\n" + "\n\n".join(product_block(i, items[i]) for i in batch)
        out, usage = call_llm([{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": user}])
        return clean(parse_output(out), set(batch)), usage

    n_ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run, bi, b): (bi, b) for bi, b in enumerate(batches[:budget])}
        for fut in as_completed(futs):
            bi, batch = futs[fut]
            try:
                got, usage = fut.result()
            except Exception as e:
                print(f"[{bi}] failed: {e!r}", flush=True)
                continue
            with lock:
                with open(RAW, "a", encoding="utf-8") as f:
                    f.write(json.dumps(got, ensure_ascii=False) + "\n")
                done.update(got)
                n_ok += 1
            print(f"[{n_ok}/{budget}] {len(got)}/{len(batch)} items, "
                  f"out_tokens={usage.get('completion_tokens')}", flush=True)

    write_outputs(done)
    print(f"total calls used: {count_calls()}/{MAX_CALLS}")


if __name__ == "__main__":
    main()
