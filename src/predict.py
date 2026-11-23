"""Write the Kaggle submission CSV from a candidate run."""
import argparse

from src.utils.cands import load_cands, load_data
from src.utils.seed import set_seed
from src.utils.submission import save_submission


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--student_id", required=True)
    p.add_argument("--source", default="bm25")
    p.add_argument("--exclude_train_items", action="store_true")
    args = p.parse_args()

    data = load_data()
    qids, idx, _ = load_cands(args.source, "test")
    banned = set(r["gold"] for r in data["splits"]["full"]) if args.exclude_train_items else set()
    item_ids = data["item_ids"]
    preds = {}
    for q, row in zip(qids, idx.tolist()):
        picked = [c for c in row if c not in banned][:10]
        assert len(picked) == 10, f"{q}: not enough candidates"
        preds[q] = [item_ids[c] for c in picked]

    query_order = [r["qid"] for r in data["splits"]["test"]]
    save_submission(preds, f"outputs/{args.student_id}_final.csv", query_order)


if __name__ == "__main__":
    main()
