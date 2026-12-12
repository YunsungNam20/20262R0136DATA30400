"""Store-level review time for items without labeled reviews.

Items of the same store tend to be sold in the same years. For every store, the review years
of its labeled items give an activity period; an unlabeled candidate inherits its store's
period, and candidates whose period is far from the query's review time are pushed down.

Valid is a faithful check here: valid golds are never train items, exactly like the test
golds that have no labeled reviews. The weight is therefore tuned on valid.

    python -m src.retrieval.storetime --valid_base rerank8 --test_base r8_mem10_t10
"""
import argparse
from collections import defaultdict

import numpy as np

from src.utils.cands import load_cands, load_data, recall_at, save_cands
from src.utils.data import load_test, load_train


def years(rows):
    out = {}
    for r in rows:
        ts = [float(v["timestamp"]) for v in r["reviews"] if v.get("timestamp")]
        if ts:
            out[r["query_id"]] = np.median(ts) / 1000 / 86400 / 365.25 + 1970
    return out


def store_periods(data, mem_rows, q_year, min_n):
    by_store = defaultdict(list)
    for r in mem_rows:
        s = (data["items"][r["gold"]].get("store") or "").strip().lower()
        if s and r["qid"] in q_year:
            by_store[s].append(q_year[r["qid"]])
    return {s: np.median(v) for s, v in by_store.items() if len(v) >= min_n}


def item_times(data, periods, exclude):
    t = np.full(len(data["items"]), np.nan)
    for i, it in enumerate(data["items"]):
        s = (it.get("store") or "").strip().lower()
        if s in periods and i not in exclude:
            t[i] = periods[s]
    return t


def zrow(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def apply(idx, sc, k, t_query, t_item, gamma):
    out_idx, out_sc = idx.copy(), sc.astype(np.float32).copy()
    for i in range(len(idx)):
        top = idx[i, :k]
        z = zrow(sc[i, :k])
        if gamma:
            ti = t_item[top]
            m = ~np.isnan(ti)
            if m.sum() > 1:
                d = -np.abs(t_query[i] - ti[m])
                z[m] += gamma * zrow(d)
        o = np.argsort(-z)
        out_idx[i, :k] = top[o]
        out_sc[i, :k] = z[o]
        out_sc[i, k:] = z[o][-1] - 1 - np.arange(idx.shape[1] - k)
    return out_idx, out_sc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--valid_base", default="rerank8")
    p.add_argument("--test_base", default="r8_mem10_t10")
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--min_n", type=int, default=2, help="labeled items needed to trust a store")
    p.add_argument("--gamma", type=float, default=None, help="skip the valid search")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or f"{args.test_base}_st"

    data = load_data()
    S = data["splits"]
    raw_year = years(load_train())
    raw_year.update(years(load_test()))

    # ---- valid: store periods from train items only; valid golds never have own reviews
    per = store_periods(data, S["train"], raw_year, args.min_n)
    train_items = {r["gold"] for r in S["train"]}
    t_item = item_times(data, per, exclude=train_items)
    qv, iv, sv = load_cands(args.valid_base, "valid")
    tq = np.array([raw_year.get(q, np.nan) for q in qv])
    tq = np.where(np.isnan(tq), np.nanmedian(tq), tq)
    gold = {r["qid"]: r["gold"] for r in S["valid"]}
    g = [gold[q] for q in qv]
    cov = np.mean([not np.isnan(t_item[x]) for x in g])
    print(f"stores with a period: {len(per):,}; valid golds covered: {cov:.1%}")

    if args.gamma is None:
        best = (-1, 0.0)
        for gm in (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
            r = recall_at(apply(iv, sv, args.k, tq, t_item, gm)[0], g, ks=(10,))[10]
            print(f"gamma={gm:<4} valid R@10={r:.4f}", flush=True)
            if r > best[0]:
                best = (r, gm)
        gamma = best[1]
    else:
        gamma = args.gamma
    print(f"gamma={gamma}")

    # ---- test: store periods from all labeled items; labeled candidates keep their own time
    per = store_periods(data, S["full"], raw_year, args.min_n)
    labeled = {r["gold"] for r in S["full"]}
    t_item = item_times(data, per, exclude=labeled)
    qt, it, st = load_cands(args.test_base, "test")
    tq = np.array([raw_year.get(q, np.nan) for q in qt])
    tq = np.where(np.isnan(tq), np.nanmedian(tq), tq)
    ni, ns = apply(it, st, args.k, tq, t_item, gamma)
    save_cands(name, "test", qt, ni, ns)
    print(f"saved {name}")


if __name__ == "__main__":
    main()
