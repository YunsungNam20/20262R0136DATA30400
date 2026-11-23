"""Load raw JSON, build train/valid/full/test splits and cache them to cache/data.pkl."""
import pickle
import random

from src.utils.data import CACHE, load_catalog, load_taxonomy, load_test, load_train
from src.utils.seed import set_seed

VALID_RATIO = 0.1


def main():
    set_seed(42)
    CACHE.mkdir(exist_ok=True)

    catalog = load_catalog()
    item_ids = [it["item_id"] for it in catalog]
    id2idx = {iid: i for i, iid in enumerate(item_ids)}
    items = [{k: it.get(k, "") or "" for k in ("title", "store", "features", "description")}
             for it in catalog]

    def conv(rows, labeled):
        out = []
        for r in rows:
            out.append({
                "qid": r["query_id"],
                "reviews": [(rv.get("text") or "") for rv in r["reviews"]],
                "gold": id2idx[r["item_id"]] if labeled else -1,
                "cat": r.get("category_path", "") if labeled else "",
            })
        return out

    full = conv(load_train(), True)
    test = conv(load_test(), False)

    shuffled = full[:]
    random.Random(42).shuffle(shuffled)
    n_valid = int(len(shuffled) * VALID_RATIO)
    valid, train = shuffled[:n_valid], shuffled[n_valid:]

    data = {
        "item_ids": item_ids,
        "items": items,
        "splits": {"train": train, "valid": valid, "full": full, "test": test},
        "categories": load_taxonomy(),
    }
    with open(CACHE / "data.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"catalog={len(item_ids)} train={len(train)} valid={len(valid)} "
          f"full={len(full)} test={len(test)}")


if __name__ == "__main__":
    main()
