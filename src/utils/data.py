"""Data loading and text construction for items and queries."""
import json
from pathlib import Path

DATA_DIR = Path("data")
CACHE = Path("cache")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_catalog():
    return load_json(DATA_DIR / "catalog.json")


def load_train():
    return load_json(DATA_DIR / "train_gold.json")


def load_test():
    return load_json(DATA_DIR / "test_queries.json")


def load_taxonomy():
    with open(DATA_DIR / "category_taxonomy.txt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _clip(text: str, max_words: int) -> str:
    if not max_words:
        return text
    w = text.split()
    return " ".join(w[:max_words])


def item_text(item: dict, expansion: str = "", max_desc_words: int = 120,
              fields=("title", "store", "features", "description")) -> str:
    parts, head = [], 0
    for k in fields:
        v = item.get(k) or ""
        if not v:
            continue
        if k == "description":
            v = _clip(v, max_desc_words)  # title first, long descriptions clipped
        parts.append(v)
        if k in ("title", "store"):
            head = len(parts)
    if expansion:
        # right after title/store so encoders with a short max length still see it
        parts.insert(head, expansion)
    return " | ".join(parts)


EXPANSION_PATH = Path("llm_outputs") / "expansions.json"


def load_expansions(use: bool):
    if not use:
        return {}
    if not EXPANSION_PATH.exists():
        raise FileNotFoundError(f"{EXPANSION_PATH} not found; run src.llm.augment first")
    return {int(k): v for k, v in load_json(EXPANSION_PATH).items()}


def all_item_texts(data, use_expansion=False, **kw):
    exp = load_expansions(use_expansion)
    orig = data.get("item_orig")  # QUICK mode: original catalog index of each kept item
    return [item_text(it, exp.get(orig[i] if orig else i, ""), **kw)
            for i, it in enumerate(data["items"])]


def query_text(reviews, max_words_per_review: int = 0, sep: str = " | ") -> str:
    # clip each review so all five fit in the encoder; 0 = no clipping (BM25)
    return sep.join(_clip(r, max_words_per_review) for r in reviews if r)
