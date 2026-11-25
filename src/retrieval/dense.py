"""Dense retrieval with a (pretrained or fine-tuned) bi-encoder.

Query modes (--q_mode)
  concat      clip each review and concatenate into one query (training format)
  mean        encode each review separately, average the embeddings
  per_review  score each review separately, combine per-review scores (--combine zmean | zmax)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.models.encoder import BiEncoder, encode_texts, get_device
from src.utils.cands import load_data, report, save_cands, topk_chunked
from src.utils.data import all_item_texts, query_text
from src.utils.seed import set_seed

EMB_DIR = Path("cache/emb")


def encode_reviews(model, rows, words, max_len, bs, device, desc):
    flat, owner = [], []
    for qi, r in enumerate(rows):
        for t in r["reviews"]:
            if t:
                flat.append(" ".join(t.split()[:words]))
                owner.append(qi)
    emb = encode_texts(model, flat, max_len, bs, device, desc)
    return emb, np.array(owner)


def mean_pool_queries(emb, owner, n):
    q = np.zeros((n, emb.shape[1]), dtype=np.float32)
    np.add.at(q, owner, emb)
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)


@torch.no_grad()
def per_review_topk(emb, owner, n, item_emb, k, combine, device, chunk=256):
    items = torch.as_tensor(item_emb, device=device)
    owner_t = torch.as_tensor(owner, device=device)
    emb_t = torch.as_tensor(emb, device=device)
    all_idx, all_sc = [], []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sel = (owner_t >= s) & (owner_t < e)
        sc = emb_t[sel] @ items.T
        sc = (sc - sc.mean(1, keepdim=True)) / (sc.std(1, keepdim=True) + 1e-6)
        own = owner_t[sel] - s
        if combine == "zmean":
            out = torch.zeros((e - s, items.shape[0]), device=device)
            out.index_add_(0, own, sc)
            out /= torch.bincount(own, minlength=e - s).clamp(min=1)[:, None]
        else:
            out = torch.full((e - s, items.shape[0]), -1e9, device=device)
            for q in range(e - s):
                m = own == q
                if m.any():
                    out[q] = sc[m].max(0).values
        v, ix = out.topk(min(k, out.shape[1]), dim=1)
        all_idx.append(ix.cpu().numpy())
        all_sc.append(v.float().cpu().numpy())
    return np.concatenate(all_idx), np.concatenate(all_sc)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--name", default="dense_zs")
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--q_mode", default="concat", choices=["concat", "mean", "per_review"])
    p.add_argument("--combine", default="zmean", choices=["zmean", "zmax"])
    p.add_argument("--q_max_len", type=int, default=256)
    p.add_argument("--i_max_len", type=int, default=192)
    p.add_argument("--words_per_review", type=int, default=50, help="concat mode")
    p.add_argument("--review_words", type=int, default=120, help="mean / per_review modes")
    p.add_argument("--review_max_len", type=int, default=160, help="mean / per_review modes")
    p.add_argument("--expand", action="store_true")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--reuse_items", action="store_true", help="reuse cached item embeddings")
    p.add_argument("--items_from", default=None, help="reuse item embeddings of another run name")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    model = BiEncoder(args.model)

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    item_path = EMB_DIR / f"{args.name}_items.npy"
    if args.items_from:
        item_emb = np.load(EMB_DIR / f"{args.items_from}_items.npy")
    elif item_path.exists() and args.reuse_items:
        item_emb = np.load(item_path)
    else:
        texts = all_item_texts(data, args.expand)
        item_emb = encode_texts(model, texts, args.i_max_len, args.batch_size, device, "items")
        np.save(item_path, item_emb)

    for split in args.splits:
        rows = data["splits"][split]
        if args.q_mode == "concat":
            q_texts = [query_text(r["reviews"], args.words_per_review) for r in rows]
            q_emb = encode_texts(model, q_texts, args.q_max_len, args.batch_size, device, split)
            np.save(EMB_DIR / f"{args.name}_{split}_queries.npy", q_emb)
            idx, sc = topk_chunked(q_emb, item_emb, args.k, device=device)
        else:
            emb, owner = encode_reviews(model, rows, args.review_words, args.review_max_len,
                                        args.batch_size, device, split)
            if args.q_mode == "mean":
                q_emb = mean_pool_queries(emb, owner, len(rows))
                np.save(EMB_DIR / f"{args.name}_{split}_queries.npy", q_emb)
                idx, sc = topk_chunked(q_emb, item_emb, args.k, device=device)
            else:
                idx, sc = per_review_topk(emb, owner, len(rows), item_emb, args.k,
                                          args.combine, device)
        save_cands(args.name, split, [r["qid"] for r in rows], idx, sc)
        report(args.name, split, data)


if __name__ == "__main__":
    main()
