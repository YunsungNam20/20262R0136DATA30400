"""QUICK mode: shrink cache/data.pkl so run.sh finishes in minutes.

Keeps a few dozen queries per split and about 3,000 items (every gold item of the kept
queries plus random others), and remaps item indices. Run right after
`python -m src.preprocess`. Only for checking that run.sh runs end to end.
"""
import pickle
import random
from pathlib import Path

SIZES = {"train": 96, "valid": 64, "test": 64}
N_ITEMS = 3000
PATH = Path("cache/data.pkl")


def main():
    data = pickle.loads(PATH.read_bytes())
    splits = data["splits"]
    for name, n in SIZES.items():
        splits[name] = splits[name][:n]
    keep_q = {r["qid"] for name in SIZES for r in splits[name]}
    for name in splits:
        if name not in SIZES:  # e.g. "full" = train + valid
            splits[name] = [r for r in splits[name] if r["qid"] in keep_q]

    golds = {r["gold"] for rows in splits.values() for r in rows if r["gold"] >= 0}
    rest = [i for i in range(len(data["items"])) if i not in golds]
    random.Random(42).shuffle(rest)
    kept = sorted(golds | set(rest[:max(N_ITEMS - len(golds), 0)]))
    new_idx = {old: new for new, old in enumerate(kept)}

    data["items"] = [data["items"][i] for i in kept]
    data["item_ids"] = [data["item_ids"][i] for i in kept]
    data["item_orig"] = kept
    done = set()  # "full" shares row objects with train/valid: remap each row once
    for rows in splits.values():
        for r in rows:
            if id(r) not in done and r["gold"] >= 0:
                r["gold"] = new_idx[r["gold"]]
            done.add(id(r))
    PATH.write_bytes(pickle.dumps(data))
    print("QUICK subset:", {k: len(v) for k, v in splits.items()}, "items:", len(kept))


if __name__ == "__main__":
    main()
