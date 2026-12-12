"""Labeled-item prior: add a constant bonus to candidates that are gold items of labeled queries.

Control experiment for the review memory: if a text-free bonus gives the same gain, the
memory mostly acts as a prior towards labeled items rather than matching the same product.

    python -m src.retrieval.prior --base rerank8 --delta 0.5
"""
import argparse

import numpy as np

from src.utils.cands import load_cands, load_data, save_cands


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="rerank8")
    p.add_argument("--base_k", type=int, default=30, help="reranked window of the base run")
    p.add_argument("--delta", type=float, default=0.5, help="bonus in z-score units")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or f"{args.base}_prior{args.delta:g}"

    data = load_data()
    labeled = np.zeros(len(data["items"]), dtype=bool)
    labeled[[r["gold"] for r in data["splits"]["full"]]] = True

    qids, idx, sc = load_cands(args.base, "test")
    k = args.base_k
    top = idx[:, :k]
    z = sc[:, :k]
    z = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-6)
    z = z + args.delta * labeled[top]
    order = np.argsort(-z, 1)
    new_top = np.take_along_axis(top, order, 1)
    new_z = np.take_along_axis(z, order, 1)
    rest = new_z[:, -1:] - 1 - np.arange(idx.shape[1] - k)[None, :]
    new_idx = np.concatenate([new_top, idx[:, k:]], 1)
    save_cands(name, "test", qids, new_idx, np.concatenate([new_z, rest], 1).astype(np.float32))

    share = labeled[idx[:, :10]].mean()
    share2 = labeled[new_idx[:, :10]].mean()
    print(f"labeled items in top-10: {share:.1%} -> {share2:.1%} "
          f"(labeled share of catalog {labeled.mean():.1%}); saved {name}")


if __name__ == "__main__":
    main()
