"""How clearly does a test query match one labeled item's reviews (BM25 memory)?

Strength = z-score of the best memory match against the memory scores ranked 6..50.
  null   : valid queries vs train-only memory (their gold is never in memory)
  sim    : valid queries whose own reviews were split into memory/query (optimistic)
  test   : test queries vs all labeled memory (a mix of both kinds)
If test shows a clear high-strength bump that the null lacks, repeated-item queries can be
told apart, and the memory weight can be set per query.

    python -m src.analysis.mem_confidence
"""
import random

import numpy as np

from src.retrieval.bm25 import Tokenizer
from src.retrieval.memfuse import memory_scores
from src.utils.cands import CAND_DIR, load_data

TAIL = 5


def strength(sc):
    tail = sc[:, TAIL:]
    return (sc[:, 0] - tail.mean(1)) / (tail.std(1) + 1e-6)


def hist(name, x, edges):
    h, _ = np.histogram(np.clip(x, edges[0], edges[-1] - 1e-6), edges)
    h = h / len(x)
    print(f"{name:<6}" + "".join(f"{v * 100:6.1f}" for v in h))


def main():
    data = load_data()
    S = data["splits"]
    tok = Tokenizer(True)
    join = lambda revs: " ".join(r for r in revs if r)
    rng = random.Random(42)

    # null: valid vs train memory
    docs = {r["gold"]: join(r["reviews"]) for r in S["train"]}
    _, s_null = memory_scores(tok, docs, S["valid"], 50)
    z_null = strength(s_null)

    # sim: every valid gold gets 2 of its own reviews as memory, query keeps 3
    docs_sim, rows_sim = dict(docs), []
    for r in S["valid"]:
        revs = [x for x in r["reviews"] if x]
        rng.shuffle(revs)
        docs_sim[r["gold"]] = join(revs[:2])
        rows_sim.append({**r, "reviews": revs[2:]})
    it_sim, s_sim = memory_scores(tok, docs_sim, rows_sim, 50)
    z_sim = strength(s_sim)
    top1_ok = np.array([it_sim[i, 0] == r["gold"] for i, r in enumerate(S["valid"])])

    # test: all labeled memory
    docs = {r["gold"]: join(r["reviews"]) for r in S["full"]}
    it_test, s_test = memory_scores(tok, docs, S["test"], 50)
    z_test = strength(s_test)
    np.save(CAND_DIR / "mem_conf_test.npy", z_test)
    np.save(CAND_DIR / "mem_top_test.npy", it_test[:, 0])

    edges = np.array([0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30])
    print("share of queries (%) by best-match strength")
    print(f"{'bin':<6}" + "".join(f"{f'{a}-{b}':>6}" for a, b in zip(edges[:-1], edges[1:])))
    hist("null", z_null, edges)
    hist("sim", z_sim, edges)
    hist("test", z_test, edges)
    print(f"\nmedian strength  null {np.median(z_null):.2f}  sim {np.median(z_sim):.2f}  "
          f"test {np.median(z_test):.2f}")
    print(f"sim: best match is the gold for {top1_ok.mean():.1%} of queries")
    print("\nthreshold  null-above  test-above  excess (= detectable repeated-item share)")
    for q in (0.9, 0.95, 0.99, 0.999):
        t = np.quantile(z_null, q)
        fa = (z_test > t).mean()
        print(f"q{q:<7} t={t:5.2f}  {1 - q:9.1%}  {fa:10.1%}  {fa - (1 - q):8.1%}")


if __name__ == "__main__":
    main()
