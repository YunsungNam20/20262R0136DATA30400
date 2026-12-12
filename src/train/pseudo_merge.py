"""Round-3 pseudo-labels from the full pipeline (rerank + memory + time + assignment).

A test query is labeled with its top-1 item when either
  - the assignment probability of that item is at least --min_prob, or
  - the earlier pseudo-label (--prev, from rerank8) names the same item.
Items claimed by more than one query are dropped, so every labeled item is unique.

    python -m src.train.pseudo_merge --final r8_m10_t15_asg --prev cache/pseudo/pseudo2.json \
        --min_prob 0.9 --out cache/pseudo/pseudo3.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.utils.cands import load_cands, load_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", required=True, help="assignment output (scores = probabilities)")
    p.add_argument("--prev", required=True, help="earlier pseudo-label json")
    p.add_argument("--min_prob", type=float, default=0.9)
    p.add_argument("--out", default="cache/pseudo/pseudo3.json")
    args = p.parse_args()

    qids, idx, sc = load_cands(args.final, "test")
    top1 = {q: int(idx[i, 0]) for i, q in enumerate(qids)}
    sel = {q: top1[q] for i, q in enumerate(qids) if sc[i, 0] >= args.min_prob}
    prev = {e["qid"]: int(e["item"]) for e in json.loads(Path(args.prev).read_text())}
    agree = {q: it for q, it in prev.items() if top1.get(q) == it}
    merged = {**sel, **agree}
    cnt = Counter(merged.values())
    merged = {q: it for q, it in merged.items() if cnt[it] == 1}

    labeled = {r["gold"] for r in load_data()["splits"]["train"]}
    share = sum(it in labeled for it in merged.values()) / max(len(merged), 1)
    print(f"prob>={args.min_prob}: {len(sel):,}, agree with {Path(args.prev).name}: {len(agree):,}, "
          f"unique union: {len(merged):,} (labeled items {share:.0%})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps([{"split": "test", "qid": q, "item": it}
                                          for q, it in merged.items()]))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
