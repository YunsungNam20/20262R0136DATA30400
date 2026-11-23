"""Dense retrieval with a (pretrained or fine-tuned) bi-encoder."""
import argparse
from pathlib import Path

import numpy as np

from src.models.encoder import BiEncoder, encode_texts, get_device
from src.utils.cands import load_data, report, save_cands, topk_chunked
from src.utils.data import all_item_texts, query_text
from src.utils.seed import set_seed

EMB_DIR = Path("cache/emb")


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--name", default="dense_zs")
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--q_max_len", type=int, default=256)
    p.add_argument("--i_max_len", type=int, default=192)
    p.add_argument("--words_per_review", type=int, default=50)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--reuse_items", action="store_true", help="reuse cached item embeddings")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    model = BiEncoder(args.model)

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    item_path = EMB_DIR / f"{args.name}_items.npy"
    if item_path.exists() and args.reuse_items:
        item_emb = np.load(item_path)
    else:
        texts = all_item_texts(data, args.expand)
        item_emb = encode_texts(model, texts, args.i_max_len, args.batch_size, device, "items")
        np.save(item_path, item_emb)

    for split in args.splits:
        rows = data["splits"][split]
        q_texts = [query_text(r["reviews"], args.words_per_review) for r in rows]
        q_emb = encode_texts(model, q_texts, args.q_max_len, args.batch_size, device, split)
        np.save(EMB_DIR / f"{args.name}_{split}_queries.npy", q_emb)
        idx, sc = topk_chunked(q_emb, item_emb, args.k, device=device)
        save_cands(args.name, split, [r["qid"] for r in rows], idx, sc)
        report(args.name, split, data)


if __name__ == "__main__":
    main()
