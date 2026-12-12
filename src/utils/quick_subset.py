"""QUICK mode: shrink cache/data.pkl to a few hundred queries per split (items stay complete).

Run right after `python -m src.preprocess`; every later step then works on the subset.
Only for checking that run.sh runs end to end, never for real results.
"""
import pickle
from pathlib import Path

SIZES = {"train": 400, "valid": 200, "test": 300}
PATH = Path("cache/data.pkl")


def main():
    data = pickle.loads(PATH.read_bytes())
    splits = data["splits"]
    kept = {}
    for name, rows in splits.items():
        if name in SIZES:
            splits[name] = rows[:SIZES[name]]
            kept[name] = {r["qid"] for r in splits[name]}
    # splits built from others (e.g. "full" = train + valid) keep only the subset's rows
    keep_any = set().union(*kept.values())
    for name, rows in splits.items():
        if name not in SIZES:
            splits[name] = [r for r in rows if r["qid"] in keep_any]
    PATH.write_bytes(pickle.dumps(data))
    print("QUICK subset:", {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
