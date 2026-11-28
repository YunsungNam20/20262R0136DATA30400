"""Query-to-query retrieval: match a test query to labeled queries and reuse their gold items.

Labeled items are unique, but test items can repeat labeled ones. A test query whose reviews
are very close to a labeled query's reviews is likely about the same product.

Valid cannot measure the gain (valid items never repeat train items), but it gives the
null distribution: how strong the best match looks when no true partner exists.
We insert a matched item only when its match strength exceeds a high valid quantile,
so valid R@10 directly measures the cost of false insertions.

    python -m src.retrieval.qq --base rerank3 --method dense --model checkpoints/bi2
"""
import argparse
from collections import Counter

import numpy as np

from src.models.encoder import BiEncoder, encode_texts, get_device
from src.retrieval.bm25 import BM25Index, Tokenizer, retrieve
from src.utils.cands import load_cands, load_data, recall_at, save_cands, topk_chunked
from src.utils.data import query_text

K = 50
TAIL = 5  # strength = z-score against ranks TAIL..K, so a lone strong match stands out


def neighbours(method, memory, queries, args):
    """Returns (idx into memory, scores), each (n_queries, K)."""
    if method == "dense":
        model = BiEncoder(args.model)
        dev = get_device()
        enc = lambda rows, d: encode_texts(model, [query_text(r["reviews"], args.wpr) for r in rows],
                                           args.max_len, 128, dev, d)
        m_emb, q_emb = enc(memory, "memory"), enc(queries, "queries")
        return topk_chunked(q_emb, m_emb, K, device=dev)
    tok = Tokenizer(stem=True)
    index = BM25Index([tok(" ".join(r["reviews"])) for r in memory], k1=1.2, b=0.75)
    cfg = {"qtf": "revfreq", "k3": 1.5, "prune": 70, "mode": "concat", "combine": "zmean"}
    return retrieve(index, tok, queries, cfg, k=K)


def strength(sc):
    tail = sc[:, TAIL:]
    return (sc - tail.mean(1, keepdims=True)) / (tail.std(1, keepdims=True) + 1e-6)


def insert(base_idx, nb_items, z, tau, max_insert):
    out = np.empty_like(base_idx)
    n_ins = np.zeros(len(base_idx), dtype=int)
    for i, row in enumerate(base_idx.tolist()):
        ins = [int(c) for c, s in zip(nb_items[i, :max_insert], z[i, :max_insert]) if s > tau]
        seen = set(ins)
        rest = [c for c in row if c not in seen]
        out[i] = (ins + rest)[:len(row)]
        n_ins[i] = len(ins)
    return out, n_ins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="rerank3", help="ranking to insert matches into")
    p.add_argument("--method", default="dense", choices=["dense", "bm25"])
    p.add_argument("--model", default="checkpoints/bi2")
    p.add_argument("--wpr", type=int, default=50)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--quantile", type=float, default=0.99, help="valid null quantile used as threshold")
    p.add_argument("--max_insert", type=int, default=1)
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or f"{args.base}_qq"

    data = load_data()
    S = data["splits"]
    res = {}
    # valid: memory = train only (valid items never appear there → null distribution)
    for split, memory in (("valid", S["train"]), ("test", S["full"])):
        rows = S[split]
        nb, sc = neighbours(args.method, memory, rows, args)
        gold_of_mem = np.array([r["gold"] for r in memory])
        res[split] = (rows, gold_of_mem[nb], strength(sc))
        save_cands(f"qq_{args.method}", split, [r["qid"] for r in rows], gold_of_mem[nb], sc)

    z_null = res["valid"][2][:, 0]
    z_test = res["test"][2][:, 0]
    print(f"\nbest-match strength  valid(null) median {np.median(z_null):.2f}  "
          f"test median {np.median(z_test):.2f}")
    print(f"{'quantile':>8} {'tau':>6} {'test above':>10} {'null above':>10}  → est. extra test hits")
    for q in (0.9, 0.95, 0.99, 0.995, 0.999):
        tau = np.quantile(z_null, q)
        fa = (z_test > tau).mean()
        print(f"{q:>8} {tau:>6.2f} {fa:>10.1%} {1 - q:>10.1%}  ≈ {fa - (1 - q):.1%} of test queries")

    tau = np.quantile(z_null, args.quantile)
    gmap = {r["qid"]: r["gold"] for r in S["valid"]}
    for split in ("valid", "test"):
        rows, items, z = res[split]
        qids, base_idx, base_sc = load_cands(args.base, split)
        assert qids == [r["qid"] for r in rows], "qid order mismatch"
        new_idx, n_ins = insert(base_idx, items, z, tau, args.max_insert)
        save_cands(name, split, qids, new_idx, base_sc)
        msg = f"[{name}/{split}] inserted into {np.mean(n_ins > 0):.1%} of queries"
        if split == "valid":
            g = [gmap[q] for q in qids]
            before = recall_at(base_idx, g, ks=(10,))[10]
            after = recall_at(new_idx, g, ks=(10,))[10]
            msg += f"  R@10 {before:.4f} → {after:.4f} (cost of false insertions)"
        print(msg)


if __name__ == "__main__":
    main()
