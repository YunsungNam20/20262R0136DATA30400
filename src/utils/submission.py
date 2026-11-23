"""Save predictions in the Kaggle submission format."""
import csv
from pathlib import Path

from .metrics import check_submission

TOP_K = 10


def save_submission(preds: dict, path, query_order=None):
    check_submission(preds, TOP_K)
    order = query_order if query_order is not None else list(preds)
    assert set(order) == set(preds), "query_id mismatch"

    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for qid in order:
            w.writerow([qid] + list(preds[qid][:TOP_K]))
    print(f"Saved {len(order):,} rows → {path}")
