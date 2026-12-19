"""Stage 3 with a learned ranker: LambdaRank over model scores and test-time signals.

The hand-set fusion z(model) + beta*z(memory) + gamma*z(time) uses one weight for every
query, so a strong but wrong memory match can push out the right unlabeled item. Here a
LightGBM LambdaRank model learns how to combine the signals per candidate.

Validation answers never have labeled reviews, so the training data is a simulation: for
about half of the validation queries, two of their own reviews become the memory document
of their gold item and the query keeps the rest. At test time the memory holds all
labeled reviews of the 20,000 training items and the query keeps all five reviews.

Two variants are combined in the final submission (src/retrieval/blend.py):
  plain    simulation as above, 18 features, one model (seed 42).
  symmeta  symmetric simulation: every labeled item's memory is also cut to two random
           reviews, so the gold item cannot be recognised by having a smaller memory; four
           extra features compare rating, helpful votes, verified share and review length of
           query and memory; ten models on ten simulated splits (seeds 42-51) are averaged.

Candidates: top-50 of the DeBERTa run (rerank12_50x) plus up to 10 items found only by the memory.
Features per candidate: z-score and log-rank in five earlier runs, memory BM25 z-score and
log-rank, labeled-item flag, review-year gap and its z-score, the query's best memory z-score
and top-1/top-2 memory gap, a memory-only flag (+ the four metadata gaps for symmeta).

    python -m src.retrieval.ltr --variant plain --name ltr
    python -m src.retrieval.ltr --variant symmeta --name ltr_sym
    python -m src.retrieval.ltr --variant symmeta --objective binary --name ltr_clf
    python -m src.retrieval.ltr --variant pseudo --teacher final --agree 4 --name ltr_pl

pseudo: the simulation still differs from the test set (memories of two reviews against
five). Test queries on which the blended teacher and at least --agree of the five Stage 3
views share the top-1 item get that item as a pseudo-label; LambdaRank is trained on the
symmetric simulation (seeds 42-46) plus these test queries with their real features.
Cross-fitting over five folds of test queries keeps a query's own label out of its model.
"""
import argparse
import random

import lightgbm as lgb
import numpy as np

from src.retrieval.bm25 import Tokenizer
from src.retrieval.memfuse import memory_scores
from src.utils.cands import load_cands, load_data, save_cands

VIEWS = ["final_sym", "final_clf", "final_plain", "final_hand", "final_hand50"]
from src.utils.data import load_test, load_train
from src.utils.seed import set_seed

RUNS = ["rerank12_50x", "rerank12", "rerank8", "rerank5_30", "bm25"]
WIN = {"rerank12_50x": 50, "bm25": 50}  # reranked window of each run (others: 30)
K0, KM, MEM_K = 50, 10, 50
PARAMS = dict(objective="lambdarank", n_estimators=400, learning_rate=0.03, num_leaves=15,
              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=42, verbose=-1)


def year(v):
    return float(v["timestamp"]) / 1000 / 86400 / 365.25 + 1970


def meta_stats(revs):
    """Mean rating, log helpful votes, verified share and log length of a set of reviews."""
    if not revs:
        return np.full(4, np.nan)
    return np.array([np.mean([float(v.get("rating") or 0) for v in revs]),
                     np.mean([np.log1p(float(v.get("helpful_vote") or 0)) for v in revs]),
                     np.mean([float(bool(v.get("verified_purchase"))) for v in revs]),
                     np.mean([np.log1p(len((v.get("text") or "").split())) for v in revs])])


def median_year(revs):
    ts = [year(v) for v in revs if v.get("timestamp")]
    return float(np.median(ts)) if ts else np.nan


def build(split, data, seed=42, sym=False, meta=False):
    """Candidates C (N, K) and features X (N, K, F) for one split."""
    S = data["splits"]
    tok = Tokenizer(True)
    raw_tr = {r["query_id"]: r for r in load_train()}
    raw = raw_tr if split == "valid" else {r["query_id"]: r for r in load_test()}
    join = lambda revs: " ".join(x for x in revs if x)
    mem_src = S["train"] if split == "valid" else S["full"]
    if sym:
        rng0 = random.Random(seed + 1000)
        docs, t_item, m_item = {}, {}, {}
        for r in mem_src:
            meta_r = raw_tr[r["qid"]]["reviews"]
            texts = r["reviews"]
            keep = [i for i, x in enumerate(texts) if x]
            if split == "valid" and len(keep) > 2:  # every labeled memory keeps two reviews
                rng0.shuffle(keep)
                keep = keep[:2]
            docs[r["gold"]] = join([texts[i] for i in keep])
            t_item[r["gold"]] = median_year([meta_r[i] for i in keep if i < len(meta_r)])
            m_item[r["gold"]] = meta_stats([meta_r[i] for i in keep if i < len(meta_r)])
    else:
        docs = {r["gold"]: join(r["reviews"]) for r in mem_src}
        t_item = {r["gold"]: median_year(raw_tr[r["qid"]]["reviews"]) for r in mem_src}
        m_item = {}

    rng = random.Random(seed)
    rows, t_q, m_q = [], [], []
    for r in S[split]:
        meta, texts = raw[r["qid"]]["reviews"], r["reviews"]
        keep = [i for i, x in enumerate(texts) if x]
        if split == "valid" and rng.random() < 0.5 and len(keep) > 2:  # simulated memory
            rng.shuffle(keep)
            mem, keep = keep[:2], keep[2:]
            docs[r["gold"]] = join([texts[i] for i in mem])
            t_item[r["gold"]] = median_year([meta[i] for i in mem if i < len(meta)])
            if sym:
                m_item[r["gold"]] = meta_stats([meta[i] for i in mem if i < len(meta)])
        rows.append({**r, "reviews": [texts[i] for i in keep]})
        t_q.append(median_year([meta[i] for i in keep if i < len(meta)]))
        m_q.append(meta_stats([meta[i] for i in keep if i < len(meta)]))

    mi, ms = memory_scores(tok, docs, rows, MEM_K)
    qids = [r["qid"] for r in S[split]]
    runs = {}
    for name in RUNS:
        q, idx, sc = load_cands(name, split)
        assert q == qids, name
        runs[name] = (idx, sc)

    K, F = K0 + KM, 2 * len(RUNS) + 8 + (4 if meta else 0)
    C = np.zeros((len(rows), K), np.int64)
    X = np.zeros((len(rows), K, F), np.float32)
    for i in range(len(rows)):
        cand = [int(c) for c in runs["rerank12_50x"][0][i, :K0]]
        seen = set(cand)
        for c in mi[i]:
            if len(cand) >= K:
                break
            if int(c) not in seen:
                cand.append(int(c))
                seen.add(int(c))
        while len(cand) < K:
            cand.append(cand[-1])
        C[i] = cand
        for j, name in enumerate(RUNS):
            idx, sc = runs[name]
            w = WIN.get(name, 30)
            s = sc[i, :w]
            zs = (s - s.mean()) / (s.std() + 1e-6)
            pos = {int(c): k for k, c in enumerate(idx[i][:200])}
            for k, c in enumerate(cand):
                p = pos.get(c, 200)
                X[i, k, 2 * j] = zs[p] if p < w else zs.min() - 1
                X[i, k, 2 * j + 1] = np.log1p(p)
        mz = (ms[i] - ms[i].mean()) / (ms[i].std() + 1e-6)
        mpos = {int(c): k for k, c in enumerate(mi[i])}
        gaps = np.array([abs(t_q[i] - t_item[c]) if c in t_item else np.nan for c in cand])
        ok = ~np.isnan(gaps)
        gz = np.zeros(K)
        if ok.sum() > 1:
            g = -gaps[ok]
            gz[ok] = (g - g.mean()) / (g.std() + 1e-6)
        top2 = np.sort(mz)[-2:]
        b = 2 * len(RUNS)
        for k, c in enumerate(cand):
            p = mpos.get(c, MEM_K)
            X[i, k, b] = mz[p] if p < MEM_K else mz.min() - 1
            X[i, k, b + 1] = np.log1p(p)
            X[i, k, b + 2] = float(c in docs)
            X[i, k, b + 3] = gaps[k] if ok[k] else -1
            X[i, k, b + 4] = gz[k]
            X[i, k, b + 5] = top2[-1]
            X[i, k, b + 6] = top2[-1] - top2[-2]
            X[i, k, b + 7] = float(k >= K0)
            if meta:
                X[i, k, b + 8:b + 12] = np.nan_to_num(np.abs(m_q[i] - m_item[c]), nan=-1) if c in m_item else -1
    return qids, C, X


def first_hit(C, gold):
    Y = np.zeros(C.shape, int)
    for i in range(len(C)):
        h = np.where(C[i] == gold[i])[0]
        if len(h):
            Y[i, h[0]] = 1
    return Y


def to_cands(C, S):
    """Order each candidate list by score, dropping duplicate items."""
    idx, sc = np.zeros_like(C), np.zeros(C.shape, np.float32)
    for i in range(len(C)):
        order, seen = [], set()
        for k in np.argsort(-S[i]):
            c = int(C[i, k])
            if c not in seen:
                seen.add(c)
                order.append((c, S[i, k]))
        while len(order) < C.shape[1]:
            order.append((order[-1][0], order[-1][1] - 1))
        idx[i] = [o[0] for o in order]
        sc[i] = [o[1] for o in order]
    return idx, sc


def pseudo_run(args, data):
    """LambdaRank on the symmetric simulation plus cross-fitted test pseudo-labels."""
    qids, Ct, Xt = build("test", data, sym=True, meta=True)
    N, K, F = Xt.shape
    _, teach, _ = load_cands(args.teacher, "test")
    top1 = teach[:, 0]
    tops = np.stack([load_cands(v, "test")[1][:, 0] for v in args.views])
    agree = (tops == top1[None]).sum(0) >= args.agree
    Yt = np.zeros((N, K), int)
    for i in range(N):
        Yt[i, np.where(Ct[i] == top1[i])[0][0]] = 1
    gold = np.array([r["gold"] for r in data["splits"]["valid"]])
    sims = [build("valid", data, seed=s, sym=True, meta=True)[1:] for s in args.sim_seeds]
    Xs = np.concatenate([x for _, x in sims])
    Ys = np.concatenate([first_hit(c, gold) for c, _ in sims])
    fold = np.random.RandomState(42).randint(0, 5, N)
    S = np.zeros((N, K))
    for f in range(5):
        tr, te = agree & (fold != f), fold == f
        X, Y = np.concatenate([Xs, Xt[tr]]), np.concatenate([Ys, Yt[tr]])
        m = lgb.LGBMRanker(**PARAMS).fit(X.reshape(-1, F), Y.ravel(), group=[K] * len(X))
        pred = m.predict(Xt[te].reshape(-1, F)).reshape(-1, K)
        S[te] = (pred - pred.mean(1, keepdims=True)) / (pred.std(1, keepdims=True) + 1e-6)
    idx, sc = to_cands(Ct, S)
    save_cands(args.name, "test", qids, idx, sc)
    print(f"[{args.name}/test] saved (pseudo: {agree.sum():,} test pseudo-labels, teacher {args.teacher})")


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["plain", "symmeta", "pseudo"], default="plain")
    p.add_argument("--teacher", default="final", help="pseudo: blended ranking that gives the labels")
    p.add_argument("--views", nargs="+", default=VIEWS, help="pseudo: views whose top-1 must agree")
    p.add_argument("--agree", type=int, default=4, help="pseudo: minimum number of agreeing views")
    p.add_argument("--sim_seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                   help="pseudo: simulated splits added to the training data")
    p.add_argument("--name", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="simulated splits, one model each (default: 42 for plain, 42-51 for symmeta)")
    p.add_argument("--cv", action="store_true", help="report 5-fold CV on the first simulated split")
    p.add_argument("--objective", choices=["lambdarank", "binary"], default="lambdarank",
                   help="binary: a pointwise classifier on the same features (a second view for the blend)")
    args = p.parse_args()
    if args.variant == "pseudo":
        args.name = args.name or "ltr_pl"
        return pseudo_run(args, load_data())
    sym = meta = args.variant == "symmeta"
    seeds = args.seeds or ([42] if args.variant == "plain" else list(range(42, 52)))
    name = args.name or ("ltr" if args.variant == "plain" else "ltr_sym")
    data = load_data()
    gold = np.array([r["gold"] for r in data["splits"]["valid"]])
    qids, Ct, Xt = build("test", data, sym=sym, meta=meta)
    F = Xt.shape[2]
    if args.objective == "lambdarank":
        fit = lambda X, Y: lgb.LGBMRanker(**PARAMS).fit(X.reshape(-1, F), Y.ravel(), group=[X.shape[1]] * len(X))
        score = lambda m, X: m.predict(X.reshape(-1, F)).reshape(X.shape[:2])
    else:
        clf_params = {k: v for k, v in PARAMS.items() if k != "objective"}
        fit = lambda X, Y: lgb.LGBMClassifier(**clf_params).fit(X.reshape(-1, F), Y.ravel())
        score = lambda m, X: np.log(m.predict_proba(X.reshape(-1, F))[:, 1] + 1e-9).reshape(X.shape[:2])
    total = 0
    for j, s in enumerate(seeds):
        _, Cv, Xv = build("valid", data, seed=s, sym=sym, meta=meta)
        Yv = first_hit(Cv, gold)
        if args.cv and j == 0:
            N, K = Yv.shape
            fold = np.random.RandomState(42).randint(0, 5, N)
            S = np.zeros((N, K))
            for f in range(5):
                tr, te = fold != f, fold == f
                S[te] = score(fit(Xv[tr], Yv[tr]), Xv[te])
            top = np.argsort(-S, 1)[:, :10]
            print(f"[{args.variant}] simulation CV R@10 {np.mean([Yv[i, top[i]].any() for i in range(N)]):.4f} "
                  f"(DeBERTa order {Yv[:, :10].any(1).mean():.4f})")
        pred = score(fit(Xv, Yv), Xt)
        if len(seeds) > 1:  # bagging: average per-query z-scores
            pred = (pred - pred.mean(1, keepdims=True)) / (pred.std(1, keepdims=True) + 1e-6)
        total = total + pred
    idx, sc = to_cands(Ct, total / len(seeds) if len(seeds) > 1 else total)
    save_cands(name, "test", qids, idx, sc)
    print(f"[{name}/test] saved ({args.variant}, {args.objective}, {len(seeds)} model(s))")


if __name__ == "__main__":
    main()
