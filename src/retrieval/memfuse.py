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


def fuse(base_idx, base_sc, mem_items, mem_sc, beta, topk, base_k, return_scores=False):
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
        score = {c: zb.get(c, lo_b - 10) + beta * zm.get(c, lo_m) for c in cand}
        top = sorted(score, key=score.get, reverse=True)[:topk]
        seen = set(top)
        rest = [c for c in row if c not in seen]
        out[i] = (top + rest)[:topk]
        s_top = [score[c] for c in top]
        out_sc[i] = (s_top + [s_top[-1] - 1 - j for j in range(len(rest))])[:topk]
    return (out, out_sc) if return_scores else out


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
    new, new_sc = fuse(bi, bs, mi, ms, beta, args.topk, args.base_k, return_scores=True)
    save_cands(name, "test", qids, new, new_sc)
    changed = np.mean([set(a[:10]) != set(b[:10]) for a, b in zip(new, bi)])
    print(f"[{name}/test] saved, top-10 changed for {changed:.1%} of queries")


if __name__ == "__main__":
    main()
