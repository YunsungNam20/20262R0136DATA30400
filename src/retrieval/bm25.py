"""BM25 retrieval with configurable query-side weighting and review combination.

Query options
  --qtf      raw | binary | log | sat | revfreq   (weight of a term inside the query)
  --prune N  keep only the N query terms with the highest idf * weight
  --mode     concat (one query from all reviews) | per_review (search each review, then combine)
  --combine  zmean | zmax | rrf                  (per_review only)
"""
import argparse
import math
import re
from collections import Counter

import numpy as np
from scipy import sparse

from src.utils.cands import load_data, report, save_cands
from src.utils.data import all_item_texts
from src.utils.seed import set_seed

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def get_stopwords():
    try:
        from bm25s.stopwords import STOPWORDS_EN
        return set(STOPWORDS_EN)
    except ImportError:
        return set()


class Tokenizer:
    def __init__(self, stem=True):
        self.stop = get_stopwords()
        self.stemmer = None
        if stem:
            try:
                import Stemmer
                self.stemmer = Stemmer.Stemmer("english")
            except ImportError:
                print("PyStemmer not found, running without stemming")
        self.cache = {}

    def __call__(self, text):
        words = [w for w in TOKEN_RE.findall(text.lower()) if w not in self.stop]
        if self.stemmer is None:
            return words
        out = []
        for w in words:
            s = self.cache.get(w)
            if s is None:
                s = self.cache[w] = self.stemmer.stemWord(w)
            out.append(s)
        return out


class BM25Index:
    """Precomputes BM25 term-document scores as a sparse (vocab x docs) matrix."""

    def __init__(self, doc_tokens, k1=1.2, b=0.75):
        self.vocab = {}
        rows, cols, tfs = [], [], []
        dl = np.zeros(len(doc_tokens), dtype=np.float32)
        for d, toks in enumerate(doc_tokens):
            dl[d] = len(toks)
            for t, c in Counter(toks).items():
                rows.append(self.vocab.setdefault(t, len(self.vocab)))
                cols.append(d)
                tfs.append(c)
        rows, cols = np.array(rows), np.array(cols)
        tfs = np.array(tfs, dtype=np.float32)
        n_docs, n_terms = len(doc_tokens), len(self.vocab)

        df = np.bincount(rows, minlength=n_terms).astype(np.float32)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * dl[cols] / max(dl.mean(), 1e-9))
        vals = self.idf[rows] * tfs * (k1 + 1) / (tfs + norm)
        self.M = sparse.csr_matrix((vals, (rows, cols)), shape=(n_terms, n_docs))
        self.n_docs = n_docs

    def query_vector(self, counts, review_freq, qtf, k3, prune):
        """counts / review_freq: {term: value}. Returns (term ids, weights)."""
        ids, ws = [], []
        for t, c in counts.items():
            j = self.vocab.get(t)
            if j is None:
                continue
            if qtf == "raw":
                w = c
            elif qtf == "binary":
                w = 1.0
            elif qtf == "log":
                w = 1.0 + math.log(c)
            elif qtf == "sat":
                w = c * (k3 + 1) / (c + k3)
            elif qtf == "revfreq":
                w = review_freq[t]
            else:
                raise ValueError(qtf)
            ids.append(j)
            ws.append(w)
        ids, ws = np.array(ids, dtype=np.int64), np.array(ws, dtype=np.float32)
        if prune and len(ids) > prune:
            keep = np.argsort(-(self.idf[ids] * ws))[:prune]
            ids, ws = ids[keep], ws[keep]
        return ids, ws

    def score(self, qvecs):
        """qvecs: list of (ids, weights) → dense (n_queries, n_docs) scores."""
        indptr = np.cumsum([0] + [len(i) for i, _ in qvecs])
        ids = np.concatenate([i for i, _ in qvecs]) if qvecs else np.array([], dtype=np.int64)
        ws = np.concatenate([w for _, w in qvecs]) if qvecs else np.array([], dtype=np.float32)
        Q = sparse.csr_matrix((ws, ids, indptr), shape=(len(qvecs), self.M.shape[0]))
        return (Q @ self.M).toarray()


def topk(scores, k):
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1)
    idx = np.take_along_axis(part, order, 1)
    return idx, np.take_along_axis(scores, idx, 1)


def zscore(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def retrieve(index, tok, rows, cfg, k=200, chunk=None):
    """rows: list of {"reviews": [...]} → (idx, scores) of shape (n, k)."""
    chunk = chunk or (256 if cfg["mode"] == "concat" else 64)
    all_idx, all_sc = [], []
    for s in range(0, len(rows), chunk):
        batch = rows[s:s + chunk]
        if cfg["mode"] == "concat":
            qvecs = []
            for r in batch:
                per = [tok(t) for t in r["reviews"] if t]
                counts = Counter(t for toks in per for t in toks)
                rfreq = Counter(t for toks in per for t in set(toks))
                qvecs.append(index.query_vector(counts, rfreq, cfg["qtf"], cfg["k3"], cfg["prune"]))
            idx, sc = topk(index.score(qvecs), k)
        else:
            qvecs, owner = [], []
            for qi, r in enumerate(batch):
                for t in r["reviews"]:
                    toks = tok(t) if t else []
                    if not toks:
                        continue
                    c = Counter(toks)
                    qvecs.append(index.query_vector(c, {w: 1 for w in c}, cfg["qtf"],
                                                    cfg["k3"], cfg["prune"]))
                    owner.append(qi)
            sc_all = index.score(qvecs)
            owner = np.array(owner)
            combined = np.zeros((len(batch), index.n_docs), dtype=np.float32)
            for qi in range(len(batch)):
                part = sc_all[owner == qi]
                if len(part) == 0:
                    continue
                if cfg["combine"] == "zmean":
                    combined[qi] = zscore(part).mean(0)
                elif cfg["combine"] == "zmax":
                    combined[qi] = zscore(part).max(0)
                elif cfg["combine"] == "rrf":
                    ridx, _ = topk(part, 1000)
                    for row in ridx:
                        combined[qi, row] += 1.0 / (60 + np.arange(1, len(row) + 1))
                else:
                    raise ValueError(cfg["combine"])
            idx, sc = topk(combined, k)
        all_idx.append(idx)
        all_sc.append(sc)
    return np.concatenate(all_idx), np.concatenate(all_sc)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--k1", type=float, default=3.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--stem", action="store_true", default=True)
    p.add_argument("--no_stem", dest="stem", action="store_false")
    p.add_argument("--qtf", default="revfreq", choices=["raw", "binary", "log", "sat", "revfreq"])
    p.add_argument("--k3", type=float, default=1.5, help="query tf saturation (qtf=sat)")
    p.add_argument("--prune", type=int, default=70, help="keep top-N query terms (0 = all)")
    p.add_argument("--mode", default="concat", choices=["concat", "per_review"])
    p.add_argument("--combine", default="zmean", choices=["zmean", "zmax", "rrf"])
    p.add_argument("--expand", action="store_true", help="append LLM-generated item expansions")
    p.add_argument("--train_reviews", action="store_true",
                   help="append the reviews of labeled queries to their gold items "
                        "(valid uses train-split reviews only, test uses all labeled reviews)")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or ("bm25_exp" if args.expand else "bm25") + ("_rev" if args.train_reviews else "")
    cfg = {k: getattr(args, k) for k in ("qtf", "k3", "prune", "mode", "combine")}

    data = load_data()
    tok = Tokenizer(args.stem)
    base = all_item_texts(data, args.expand, max_desc_words=0)
    indexes = {}

    def get_index(split):
        mem = None
        if args.train_reviews:
            assert split != "train", "train queries would see their own reviews"
            mem = "train" if split == "valid" else "full"
        if mem not in indexes:
            texts = list(base)
            if mem:
                for r in data["splits"][mem]:
                    texts[r["gold"]] += " | " + " ".join(x for x in r["reviews"] if x)
            indexes[mem] = BM25Index([tok(t) for t in texts], k1=args.k1, b=args.b)
        return indexes[mem]

    for split in args.splits:
        rows = data["splits"][split]
        idx, sc = retrieve(get_index(split), tok, rows, cfg, k=args.k)
        save_cands(name, split, [r["qid"] for r in rows], idx, sc)
        report(name, split, data)


if __name__ == "__main__":
    main()
