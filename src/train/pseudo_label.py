"""Confidence-thresholded pseudo-labels for test queries (self-training)."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.utils.cands import load_cands, load_data


def margins(sc):
    # confidence = gap between top-1 and top-2 z-scored scores
    z = (sc - sc.mean(1, keepdims=True)) / (sc.std(1, keepdims=True) + 1e-6)
    return z[:, 0] - z[:, 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cands", default="rerank")
    p.add_argument("--target_precision", type=float, default=0.9)
    p.add_argument("--unique", action="store_true", default=True,
                   help="drop items predicted as top-1 by multiple queries")
    p.add_argument("--out", default="cache/pseudo/pseudo.json")
    args = p.parse_args()
    data = load_data()

    # pick the smallest margin whose valid top-1 precision reaches the target
    qids, idx, sc = load_cands(args.cands, "valid")
    gold = {r["qid"]: r["gold"] for r in data["splits"]["valid"]}
    correct = np.array([idx[i, 0] == gold[q] for i, q in enumerate(qids)])
    m = margins(sc)
    order = np.argsort(-m)
    prec = np.cumsum(correct[order]) / (np.arange(len(order)) + 1)
    ok = np.where(prec >= args.target_precision)[0]
    if len(ok) == 0:
        raise SystemExit("no threshold reaches the target precision")
    cut = ok.max()
    t = m[order][cut]
    print(f"threshold margin={t:.3f}: valid coverage {(cut + 1) / len(m):.1%}, "
          f"precision {prec[cut]:.3f} (overall top-1 acc {correct.mean():.3f})")

    qids, idx, sc = load_cands(args.cands, "test")
    m = margins(sc)
    sel = [(q, int(idx[i, 0])) for i, q in enumerate(qids) if m[i] >= t]
    if args.unique:
        cnt = Counter(it for _, it in sel)
        sel = [(q, it) for q, it in sel if cnt[it] == 1]
    out = [{"split": "test", "qid": q, "item": it} for q, it in sel]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"test pseudo-labels {len(out):,}/{len(qids):,} -> {args.out}")


if __name__ == "__main__":
    main()
