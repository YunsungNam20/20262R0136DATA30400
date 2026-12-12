"""Weighted ensemble of reranked runs (no review memory, so valid is a fair judge).

Scores are z-normalised over each run's own reranked window (first k), summed with weights
over the union of candidates; a candidate missing from a run gets that run's lowest z - 1.
The weight of the second run is tuned on valid.

    python -m src.retrieval.ensemble --inputs rerank8 rerank5_30 --name ens85
"""
import argparse

import numpy as np

from src.utils.cands import load_cands, load_data, recall_at, save_cands


def combine(runs, weights, k, width=100):
    qids = runs[0][0]
    out_i = np.empty((len(qids), width), dtype=np.int64)
    out_s = np.empty((len(qids), width), dtype=np.float32)
    for q in range(len(qids)):
        parts = []
        for (_, idx, sc), w in zip(runs, weights):
            z = sc[q, :k]
            z = (z - z.mean()) / (z.std() + 1e-6)
            parts.append((dict(zip(idx[q, :k].tolist(), z)), z.min() - 1, w))
        cand = set().union(*(d for d, _, _ in parts))
        score = {c: sum(w * d.get(c, lo) for d, lo, w in parts) for c in cand}
        top = sorted(score, key=score.get, reverse=True)
        rest = []
        for _, idx, _ in runs:
            rest += [c for c in idx[q].tolist() if c not in score and c not in rest]
        while len(top) + len(rest) < width:  # only with duplicated candidates
            rest.append(rest[-1] if rest else top[-1])
        s_top = [score[c] for c in top]
        out_i[q] = (top + rest)[:width]
        out_s[q] = (s_top + [s_top[-1] - 1 - j for j in range(len(rest))])[:width]
    return qids, out_i, out_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs=2, default=["rerank8", "rerank5_30"])
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--weight", type=float, default=None, help="weight of the second run")
    p.add_argument("--name", default="ens")
    args = p.parse_args()
    data = load_data()
    gold = {r["qid"]: r["gold"] for r in data["splits"]["valid"]}

    runs_v = [load_cands(n, "valid") for n in args.inputs]
    assert runs_v[0][0] == runs_v[1][0]
    g = [gold[q] for q in runs_v[0][0]]
    if args.weight is None:
        best = (-1, 0.0)
        for w in (0, 0.25, 0.5, 0.75, 1.0):
            r = recall_at(combine(runs_v, [1.0, w], args.k)[1], g, ks=(10,))[10]
            print(f"w={w:<5} valid R@10={r:.4f}", flush=True)
            if r > best[0]:
                best = (r, w)
        w = best[1]
    else:
        w = args.weight
    print(f"weight of {args.inputs[1]} = {w}")
    qv, iv, sv = combine(runs_v, [1.0, w], args.k)
    save_cands(args.name, "valid", qv, iv, sv)
    runs_t = [load_cands(n, "test") for n in args.inputs]
    qt, it, st = combine(runs_t, [1.0, w], args.k)
    save_cands(args.name, "test", qt, it, st)
    print(f"saved {args.name}")


if __name__ == "__main__":
    main()
