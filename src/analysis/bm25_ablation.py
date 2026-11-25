"""BM25 ablation on all labeled queries (BM25 has no training, so the full 20k set is a fair test).

python -m src.analysis.bm25_ablation --group all --split full
→ prints a table and writes cache/bm25_ablation.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.retrieval.bm25 import BM25Index, Tokenizer, retrieve
from src.utils.cands import load_data, recall_at
from src.utils.data import all_item_texts

BASE = {"qtf": "raw", "k3": 1.5, "prune": 0, "mode": "concat", "combine": "zmean"}

GROUPS = {
    "qtf": [{"qtf": q} for q in ["raw", "binary", "log", "sat", "revfreq"]]
           + [{"qtf": "sat", "k3": k3} for k3 in [0.5, 3.0]],
    "prune": [{"prune": n} for n in [20, 50, 100]]
             + [{"qtf": "revfreq", "prune": n} for n in [50, 100]],
    "combine": [{"mode": "per_review", "combine": c} for c in ["zmean", "zmax", "rrf"]],
    "params": [{"k1": k1, "b": b} for k1 in [0.9, 1.2, 1.5, 2.0] for b in [0.5, 0.75, 0.9]],
    "stem": [{"stem": False}],
    "params2": [{"k1": k1, "b": b} for k1 in [2.0, 2.5, 3.0, 4.0] for b in [0.9, 0.95, 1.0]],
    "combo": [{"qtf": q, "prune": n, "k1": k1, "b": b}
              for k1, b in [(2.0, 0.9), (3.0, 0.95), (3.0, 1.0)]
              for q in ["raw", "revfreq"]
              for n in [30, 50, 70]],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="full")
    p.add_argument("--group", nargs="+", default=["all"], choices=["all", *GROUPS])
    p.add_argument("--limit", type=int, default=0, help="use only the first N queries (quick test)")
    p.add_argument("--out", default="cache/bm25_ablation.csv")
    args = p.parse_args()

    data = load_data()
    rows = data["splits"][args.split]
    if args.limit:
        rows = rows[:args.limit]
    gold = [r["gold"] for r in rows]
    texts = all_item_texts(data, False, max_desc_words=0)
    groups = list(GROUPS) if "all" in args.group else args.group

    configs = [("baseline", {})] + [(g, c) for g in groups for c in GROUPS[g]]
    cache = {}
    results = []
    for group, change in configs:
        stem = change.get("stem", True)
        k1, b = change.get("k1", 1.2), change.get("b", 0.75)
        key = (stem, k1, b)
        if key not in cache:
            tok = Tokenizer(stem)
            cache = {key: (tok, BM25Index([tok(t) for t in texts], k1=k1, b=b))}
        tok, index = cache[key]
        cfg = {**BASE, **{k: v for k, v in change.items() if k in BASE}}
        t0 = time.time()
        idx, _ = retrieve(index, tok, rows, cfg, k=100)
        r = recall_at(idx, gold, ks=(10, 50, 100))
        desc = ", ".join(f"{k}={v}" for k, v in change.items()) or "default"
        results.append({"group": group, "setting": desc, **{f"R@{k}": round(v, 4) for k, v in r.items()},
                        "sec": round(time.time() - t0, 1)})
        print(f"{group:9s} {desc:32s} R@10={r[10]:.4f} R@50={r[50]:.4f} R@100={r[100]:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    best = max(results, key=lambda x: (x["R@10"], x["R@100"]))
    print(f"\nbest: [{best['group']}] {best['setting']}  R@10={best['R@10']}  → {args.out}")
    print(f"n={len(rows):,} queries; R@10 std. error ≈ {np.sqrt(0.35 * 0.65 / len(rows)):.4f}")


if __name__ == "__main__":
    main()
