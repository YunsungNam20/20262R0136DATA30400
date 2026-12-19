"""Late fusion with a review memory: match queries against the reviews of labeled items.

About half of the test gold items also appear as gold items of labeled queries, so their
labeled reviews are a second description of the product. Each labeled item gets a memory
document (its labeled reviews); a test query is scored against these with BM25 and the
memory score is added to the final ranking:  final = z(base) + beta * z(memory).

Valid cannot show this directly (valid items never repeat train items), so beta is chosen
on a simulation: for a random `mem_frac` of valid queries, `n_mem` of their own reviews
become the memory document of their gold item and the query keeps the remaining reviews.
The base ranking itself is not recomputed.

    python -m src.retrieval.memfuse --base rerank5_30
"""
import argparse
import random

import numpy as np

from src.retrieval.bm25 import BM25Index, Tokenizer, retrieve
from src.utils.cands import load_cands, load_data, recall_at, save_cands

CFG = {"qtf": "revfreq", "k3": 1.5, "prune": 70, "mode": "concat", "combine": "zmean"}


def zrow(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def memory_scores(tok, docs, rows, k):
    """docs: {item: text}. Returns per-query (items, scores) over memory documents."""
    items = np.array(sorted(docs))
    index = BM25Index([tok(docs[i]) for i in items], k1=3.0, b=1.0)
    idx, sc = retrieve(index, tok, rows, CFG, k=k)
    return items[idx], sc


def fuse(base_idx, base_sc, mem_items, mem_sc, beta, topk, base_k, return_scores=False,
         t_query=None, t_item=None, gamma=0.0, rho=0.0, time_mode="median", mem_only_gap=10.0):
    """Scores are z-normalised only over the base's own reranked window (first base_k):
    rerank stores placeholder scores below it, which would squash the z-scores."""
    out = np.empty((len(base_idx), topk), dtype=np.int64)
    out_sc = np.empty((len(base_idx), topk), dtype=np.float32)
    for i in range(len(base_idx)):
        row = base_idx[i].tolist()
        zt = zrow(base_sc[i, :base_k])
        lo_b = zt.min()
        zb = {c: (zt[j] if j < base_k else lo_b - 0.01 * (j - base_k + 1)) for j, c in enumerate(row)}
        zm = dict(zip(mem_items[i].tolist(), zrow(mem_sc[i])))
        lo_m = min(zm.values())
        cand = set(row[:topk]) | set(zm)
        # memory hits outside the base list start mem_only_gap below the base window's floor
        score = {c: zb.get(c, lo_b - mem_only_gap) + beta * zm.get(c, lo_m) for c in cand}
        if (gamma or rho) and t_query is not None:
            # same product: reviews written in the same period, similar star ratings
            timed = [c for c in cand if c in t_item]
            if len(timed) > 1:
                qm, qs, qr = t_query[0][i], t_query[1][i], t_query[2][i]
                st = np.array([t_item[c] for c in timed])
                if gamma:
                    gap = np.abs(qm - st[:, 0])
                    if time_mode == "tstat":
                        gap = gap / np.sqrt(qs ** 2 + st[:, 1] ** 2 + 0.05)
                    for c, v in zip(timed, zrow(-gap)):
                        score[c] += gamma * v
                if rho:
                    for c, v in zip(timed, zrow(-np.abs(qr - st[:, 2]))):
                        score[c] += rho * v
        top = sorted(score, key=score.get, reverse=True)[:topk]
        seen = set(top)
        rest = [c for c in row if c not in seen]
        out[i] = (top + rest)[:topk]
        s_top = [score[c] for c in top]
        out_sc[i] = (s_top + [s_top[-1] - 1 - j for j in range(len(rest))])[:topk]
    return (out, out_sc) if return_scores else out


def review_stats(test_qids):
    """Per test query and per labeled gold item: median review year, year spread, mean rating."""
    from src.utils.data import load_test, load_train

    def stats(rows):
        out = {}
        for r in rows:
            ts = [float(v["timestamp"]) / 1000 / 86400 / 365.25 + 1970
                  for v in r["reviews"] if v.get("timestamp")]
            rt = [float(v["rating"]) for v in r["reviews"] if v.get("rating")]
            if ts:
                out[r["query_id"]] = (np.median(ts), np.std(ts), np.mean(rt) if rt else 4.0)
        return out

    data = load_data()
    train = load_train()
    lab = stats(train)
    qid2gold = {r["qid"]: r["gold"] for r in data["splits"]["full"]}
    t_item = {qid2gold[q]: v for q, v in lab.items() if q in qid2gold}
    test = stats(load_test())
    arr = np.array([test.get(q, (np.nan, np.nan, np.nan)) for q in test_qids], dtype=float)
    for j in range(3):
        arr[:, j] = np.where(np.isnan(arr[:, j]), np.nanmedian(arr[:, j]), arr[:, j])

    v = np.array(list(lab.values()))
    rng = np.random.default_rng(0)
    a, b = rng.integers(len(v), size=5000), rng.integers(len(v), size=5000)
    print(f"time: within-query spread median {np.median(v[:, 1]):.2f} y, "
          f"random labeled pair gap median {np.median(np.abs(v[a, 0] - v[b, 0])):.2f} y")
    print(f"rating: random labeled pair gap of mean rating median {np.median(np.abs(v[a, 2] - v[b, 2])):.2f}")
    return (arr[:, 0], arr[:, 1], arr[:, 2]), t_item


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="rerank5_30", help="final ranking to fuse into")
    p.add_argument("--name", default=None)
    p.add_argument("--topk", type=int, default=100)
    p.add_argument("--mem_k", type=int, default=50)
    p.add_argument("--mem_frac", type=float, default=0.5, help="share of valid items given memory")
    p.add_argument("--n_mem", type=int, default=2, help="reviews moved to memory in simulation")
    p.add_argument("--beta", type=float, default=None, help="skip the valid search")
    p.add_argument("--base_k", type=int, default=30, help="reranked window of the base run")
    p.add_argument("--gamma", type=float, default=0.0,
                   help="weight of review-time closeness to labeled items (test only)")
    p.add_argument("--time_mode", default="median", choices=["median", "tstat"],
                   help="tstat divides the gap by the combined spread of review years")
    p.add_argument("--mem_only_gap", type=float, default=10.0,
                   help="base-score penalty for memory hits outside the base top-k (10 = effectively excluded)")
    p.add_argument("--rho", type=float, default=0.0,
                   help="weight of mean-rating closeness to labeled items (test only)")
    args = p.parse_args()
    name = args.name or f"{args.base}_mem"
    rng = random.Random(42)

    data = load_data()
    S = data["splits"]
    tok = Tokenizer(True)
    join = lambda revs: " ".join(r for r in revs if r)

    # ---- valid simulation
    docs = {r["gold"]: join(r["reviews"]) for r in S["train"]}
    sim_rows = []
    for r in S["valid"]:
        revs = [x for x in r["reviews"] if x]
        if rng.random() < args.mem_frac and len(revs) > args.n_mem:
            rng.shuffle(revs)
            docs[r["gold"]] = join(revs[:args.n_mem])
            revs = revs[args.n_mem:]
        sim_rows.append({**r, "reviews": revs})
    mi, ms = memory_scores(tok, docs, sim_rows, args.mem_k)
    qids, bi, bs = load_cands(args.base, "valid")
    assert qids == [r["qid"] for r in S["valid"]]
    gold = [r["gold"] for r in S["valid"]]
    in_mem = np.array([r["gold"] in docs for r in S["valid"]])

    if args.beta is None:
        best = (-1, 0.0)
        for beta in (0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5):
            r = recall_at(fuse(bi, bs, mi, ms, beta, args.topk, args.base_k), gold, ks=(10,))
            print(f"beta={beta:<4} valid-sim R@10={r[10]:.4f}", flush=True)
            if r[10] > best[0]:
                best = (r[10], beta)
        beta = best[1]
    else:
        beta = args.beta
    new = fuse(bi, bs, mi, ms, beta, args.topk, args.base_k)
    hit = lambda idx, m: np.mean([g in row[:10] for g, row, k in zip(gold, idx, m) if k])
    print(f"beta={beta}: R@10 on simulated in-memory queries {hit(bi, in_mem):.4f} -> "
          f"{hit(new, in_mem):.4f}, others {hit(bi, ~in_mem):.4f} -> {hit(new, ~in_mem):.4f}")

    # ---- test: memory = all labeled reviews
    docs = {r["gold"]: join(r["reviews"]) for r in S["full"]}
    mi, ms = memory_scores(tok, docs, S["test"], args.mem_k)
    qids, bi, bs = load_cands(args.base, "test")
    t_query = t_item = None
    if args.gamma or args.rho:
        t_query, t_item = review_stats(qids)
    new, new_sc = fuse(bi, bs, mi, ms, beta, args.topk, args.base_k, return_scores=True,
                       t_query=t_query, t_item=t_item, gamma=args.gamma, rho=args.rho,
                       time_mode=args.time_mode, mem_only_gap=args.mem_only_gap)
    save_cands(name, "test", qids, new, new_sc)
    changed = np.mean([set(a[:10]) != set(b[:10]) for a, b in zip(new, bi)])
    print(f"[{name}/test] saved, top-10 changed for {changed:.1%} of queries")


if __name__ == "__main__":
    main()
