"""Test-time one-to-one assignment: no item is the gold of two test queries.

Labeled gold items are all distinct, and the share of test golds that are labeled items
(~40%) matches the share of labeled items in the catalog, which is what independent
sampling without replacement would give. If test golds are likewise distinct, an item that
several test queries rank at the top can be the answer for at most one of them.

Per query, the top-K scores become a softmax distribution; Sinkhorn-style updates then cap
every item's total mass over all queries at 1 and renormalise each query. Ranking inside the
top-K follows the adjusted mass; candidates below K keep their order.

    python -m src.retrieval.assign --base rerank8_mem --temp 1.0
"""
import argparse
from collections import Counter

import numpy as np

from src.utils.cands import load_cands, load_data, recall_at, save_cands


def zrows(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def sinkhorn(idx, sc, k, temp, iters):
    top, s = idx[:, :k], zrows(sc[:, :k]) / temp
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    flat = top.ravel()
    uniq, inv = np.unique(flat, return_inverse=True)
    for _ in range(iters):
        col = np.bincount(inv, weights=p.ravel(), minlength=len(uniq))
        scale = np.minimum(1.0, 1.0 / np.maximum(col, 1e-12))
        p = p * scale[inv].reshape(p.shape)
        p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, 1)
    new_top = np.take_along_axis(top, order, 1)
    new_p = np.take_along_axis(p, order, 1)
    out = np.concatenate([new_top, idx[:, k:]], 1)
    rest = new_p[:, -1:] - 1e-6 * (1 + np.arange(idx.shape[1] - k))[None, :]
    return out, np.concatenate([new_p, rest], 1).astype(np.float32)


def collisions(idx):
    c = Counter(idx[:, 0].tolist())
    shared = np.mean([c[i] > 1 for i in idx[:, 0].tolist()])
    return shared, len(c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="rerank8_mem")
    p.add_argument("--name", default=None)
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--valid_base", default="rerank8", help="sanity check on valid (no harm expected)")
    args = p.parse_args()
    name = args.name or f"{args.base}_asg{args.temp:g}"
    data = load_data()

    # sanity: valid golds are distinct too, but 2k queries rarely compete for the same item
    if args.valid_base:
        qv, iv, sv = load_cands(args.valid_base, "valid")
        gold = {r["qid"]: r["gold"] for r in data["splits"]["valid"]}
        g = [gold[q] for q in qv]
        nv, _ = sinkhorn(iv, sv, args.k, args.temp, args.iters)
        print(f"valid R@10 {recall_at(iv, g, ks=(10,))[10]:.4f} -> {recall_at(nv, g, ks=(10,))[10]:.4f}")

    qt, it, st = load_cands(args.base, "test")
    sh, nu = collisions(it)
    nt, ns = sinkhorn(it, st, args.k, args.temp, args.iters)
    sh2, nu2 = collisions(nt)
    changed = np.mean(nt[:, 0] != it[:, 0])
    print(f"test: top-1 shared with another query {sh:.1%} -> {sh2:.1%}, "
          f"distinct top-1 items {nu:,} -> {nu2:,} of {len(qt):,}, top-1 changed {changed:.1%}")
    save_cands(name, "test", qt, nt, ns)
    print(f"saved {name}")


if __name__ == "__main__":
    main()
