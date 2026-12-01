"""Review memory: labeled reviews attached to their gold items as extra item text.

About half of the test gold items are also gold items of labeled queries, so their labeled
reviews describe the same product in customers' words. A cross-encoder that reads
"item text + memory reviews" can compare reviews with reviews.

Training never shows a query its own reviews: for a labeled query, part of its reviews
become the memory of its gold item and the rest form the query (self-split).
"""
import random

from src.utils.data import _clip, item_text, load_expansions


def build_memory(rows):
    return {r["gold"]: [x for x in r["reviews"] if x] for r in rows}


class MemoryText:
    def __init__(self, data, expand, n_mem=2, wpr=40):
        self.items = data["items"]
        self.exp = load_expansions(expand)
        self.n_mem, self.wpr = n_mem, wpr

    def __call__(self, i, mem=None):
        e = self.exp.get(i, "")
        if mem:
            m = "customer reviews: " + " / ".join(_clip(r, self.wpr) for r in mem[:self.n_mem])
            e = f"{e} | {m}" if e else m
        return item_text(self.items[i], e)

    def sample(self, revs, rng=random):
        return rng.sample(revs, min(self.n_mem, len(revs)))
