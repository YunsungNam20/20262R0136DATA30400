"""Weighted reciprocal-rank blend of several finished rankings (each already assigned).

score(d) = sum_r w_r / (rank_r(d) + 10) over the top-30 of every run; the blend keeps the
top 30. The final submission blends four views of Stage 3:

    python -m src.retrieval.blend --name final \\
        --runs final_sym:1 final_plain:0.25 final_hand:0.25 final_hand50:0.125
"""
import argparse

import numpy as np

from src.utils.cands import load_cands, save_cands


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="name:weight, first run first")
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--c", type=float, default=10.0, help="rank offset of the reciprocal rank")
    args = p.parse_args()
    runs = []
    for spec in args.runs:
        name, w = spec.rsplit(":", 1)
        runs.append((load_cands(name, "test"), float(w)))
    qids = runs[0][0][0]
    assert all(r[0][0] == qids for r in runs)
    K = args.k
    idx = np.zeros((len(qids), K), np.int64)
    sc = np.zeros((len(qids), K), np.float32)
    for i in range(len(qids)):
        s = {}
        for (_, ranking, _), w in runs:
            for r, c in enumerate(ranking[i, :K]):
                s[int(c)] = s.get(int(c), 0) + w / (r + args.c)
        top = sorted(s, key=s.get, reverse=True)[:K]
        idx[i] = top
        sc[i] = [s[c] for c in top]
    save_cands(args.name, "test", qids, idx, sc)
    print(f"[{args.name}/test] saved, blend of {len(runs)} runs")


if __name__ == "__main__":
    main()
