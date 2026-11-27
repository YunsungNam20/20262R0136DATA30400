"""Score fusion of multiple runs; weights tuned on valid."""
import argparse
import itertools
import json

import numpy as np

from src.utils.cands import CAND_DIR, load_cands, load_data, recall_at, report, save_cands


def _norm(sc):
    # per-query z-score so runs with different score scales can be summed
    mu, sd = sc.mean(1, keepdims=True), sc.std(1, keepdims=True) + 1e-6
    return (sc - mu) / sd


def fuse(runs, weights, k):
    n = len(runs[0][0])
    out_idx = np.zeros((n, k), dtype=np.int32)
    out_sc = np.zeros((n, k), dtype=np.float32)
    normed = [_norm(r[2]) for r in runs]
    for qi in range(n):
        agg = {}
        # an item missing from a run gets that run's lowest score
        floors = [ns[qi].min() for ns in normed]
        cand = set()
        for r in runs:
            cand.update(r[1][qi].tolist())
        for c in cand:
            agg[c] = 0.0
        for w, r, ns, fl in zip(weights, runs, normed, floors):
            pos = {c: s for c, s in zip(r[1][qi].tolist(), ns[qi].tolist())}
            for c in cand:
                agg[c] += w * pos.get(c, fl)
        top = sorted(agg.items(), key=lambda x: -x[1])[:k]
        out_idx[qi, :len(top)] = [c for c, _ in top]
        out_sc[qi, :len(top)] = [s for _, s in top]
    return out_idx, out_sc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--name", default="fused")
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--weights", nargs="+", type=float, default=None,
                   help="grid-searched on valid if omitted")
    p.add_argument("--weights_from", default=None, help="load weights saved by a previous run")
    args = p.parse_args()
    data = load_data()

    weights = args.weights
    if args.weights_from:
        saved = json.loads(open(args.weights_from).read())
        weights = [saved[n] for n in args.inputs]
        print(f"weights from {args.weights_from}: {saved}")
    if weights is None:
        runs = [load_cands(n, "valid") for n in args.inputs]
        assert all(r[0] == runs[0][0] for r in runs)
        gold_map = {q["qid"]: q["gold"] for q in data["splits"]["valid"]}
        gold = [gold_map[q] for q in runs[0][0]]
        # wide grid: a run may deserve more weight than the first one
        grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
        best = (None, None)
        for rest in itertools.product(grid, repeat=len(runs) - 1):
            w = [1.0, *rest]
            r = recall_at(fuse(runs, w, 100)[0], gold, ks=(10, 100))
            key = (r[10], r[100])
            if best[0] is None or key > best[0]:
                best = (key, w)
                print(f"  w={w}  R@10={key[0]:.4f}  R@100={key[1]:.4f}", flush=True)
        weights = best[1]
        print(f"best weights {dict(zip(args.inputs, weights))}  valid R@10={best[0][0]:.4f}")
    (CAND_DIR / f"{args.name}_weights.json").write_text(
        json.dumps(dict(zip(args.inputs, weights))))

    for split in args.splits:
        runs = [load_cands(n, split) for n in args.inputs]
        assert all(r[0] == runs[0][0] for r in runs), "qid order mismatch across runs"
        idx, sc = fuse(runs, weights, args.k)
        save_cands(args.name, split, runs[0][0], idx, sc)
        report(args.name, split, data)


if __name__ == "__main__":
    main()
