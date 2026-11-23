"""BM25 retrieval (top-200 candidates)."""
import argparse

import bm25s
import numpy as np

from src.utils.cands import load_data, report, save_cands
from src.utils.data import all_item_texts, query_text
from src.utils.seed import set_seed


def build_tokenizer(use_stem):
    stemmer = None
    if use_stem:
        try:
            import Stemmer
            stemmer = Stemmer.Stemmer("english")
        except ImportError:
            print("PyStemmer not found, running without stemming")
    return lambda texts: bm25s.tokenize(texts, stopwords="en", stemmer=stemmer,
                                        show_progress=False)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--k1", type=float, default=1.2)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--stem", action="store_true", default=True)
    p.add_argument("--no_stem", dest="stem", action="store_false")
    p.add_argument("--expand", action="store_true", help="append LLM-generated item expansions")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or ("bm25_exp" if args.expand else "bm25")

    data = load_data()
    tok = build_tokenizer(args.stem)
    retriever = bm25s.BM25(k1=args.k1, b=args.b)
    retriever.index(tok(all_item_texts(data, args.expand, max_desc_words=0)),
                    show_progress=False)

    for split in args.splits:
        rows = data["splits"][split]
        qids = [r["qid"] for r in rows]
        q_tok = tok([query_text(r["reviews"]) for r in rows])
        idx, sc = retriever.retrieve(q_tok, k=args.k, show_progress=False, n_threads=-1)
        save_cands(name, split, qids, np.asarray(idx), np.asarray(sc))
        report(name, split, data)


if __name__ == "__main__":
    main()
