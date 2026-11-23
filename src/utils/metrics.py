"""Recall@k and submission sanity checks."""
def recall_at_k(preds: dict, gold: dict, k: int = 10) -> float:
    hit = sum(1 for qid, y in gold.items() if y in preds.get(qid, [])[:k])
    return hit / len(gold)


def check_submission(preds: dict, k: int = 10) -> None:
    for qid, items in preds.items():
        assert len(items) == k, f"{qid}: {len(items)} items"
        assert len(set(items)) == k, f"{qid}: duplicate items"
