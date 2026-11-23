"""Checks whether train/test instances share products."""
import argparse

import numpy as np

from src.utils.cands import load_cands, load_data, recall_at


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cands", default=None)
    args = p.parse_args()
    d = load_data()
    full = [r["gold"] for r in d["splits"]["full"]]
    print(f"train instances {len(full):,}, unique items {len(set(full)):,}")

    tr = set(r["gold"] for r in d["splits"]["train"])
    va = [r["gold"] for r in d["splits"]["valid"]]
    ov = np.mean([g in tr for g in va])
    print(f"valid gold items also in train: {ov:.2%}")
    n_items, n_test = len(d["item_ids"]), len(d["splits"]["test"])
    print(f"catalog {n_items:,} - train items {len(set(full)):,} = {n_items - len(set(full)):,} "
          f"(test instances {n_test:,})")

    if args.cands:
        qids, idx, _ = load_cands(args.cands, "valid")
        gmap = {r["qid"]: r["gold"] for r in d["splits"]["valid"]}
        gold = [gmap[q] for q in qids]
        base = recall_at(idx, gold, ks=(10,))[10]
        filt = [[c for c in row if c not in tr][:10] + [-1] * 10 for row in idx.tolist()]
        filt = np.array([f[:10] for f in filt])
        new = recall_at(filt, gold, ks=(10,))[10]
        print(f"[{args.cands}] valid R@10: {base:.4f} -> excluding train items {new:.4f}")


if __name__ == "__main__":
    main()
