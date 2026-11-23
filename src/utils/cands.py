"""Shared candidate format (cache/cands/{name}_{split}.npz) and evaluation helpers."""
import pickle
from pathlib import Path

import numpy as np

CAND_DIR = Path("cache/cands")


def load_data():
    with open("cache/data.pkl", "rb") as f:
        return pickle.load(f)


def save_cands(name, split, qids, idx, scores):
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CAND_DIR / f"{name}_{split}.npz", qids=np.array(qids, dtype=object),
             idx=np.asarray(idx, dtype=np.int32), scores=np.asarray(scores, dtype=np.float32))


def load_cands(name, split):
    z = np.load(CAND_DIR / f"{name}_{split}.npz", allow_pickle=True)
    return list(z["qids"]), z["idx"], z["scores"]


def recall_at(idx, gold, ks=(10, 50, 100, 200)):
    gold = np.asarray(gold)[:, None]
    hit_rank = np.where(idx == gold, np.arange(idx.shape[1])[None, :], 10**9).min(1)
    return {k: float((hit_rank < k).mean()) for k in ks if k <= idx.shape[1]}


def report(name, split, data=None):
    if split == "test":
        return None
    data = data or load_data()
    qids, idx, _ = load_cands(name, split)
    gold_map = {q["qid"]: q["gold"] for q in data["splits"][split]}
    r = recall_at(idx, [gold_map[q] for q in qids])
    print(f"[{name}/{split}] " + "  ".join(f"R@{k}={v:.4f}" for k, v in r.items()))
    return r


def topk_chunked(q_emb, i_emb, k, chunk=1024, device="cpu"):
    import torch
    # chunked to avoid building the full query x item score matrix
    i_t = torch.as_tensor(i_emb, device=device)
    all_idx, all_sc = [], []
    for s in range(0, len(q_emb), chunk):
        q = torch.as_tensor(q_emb[s:s + chunk], device=device)
        sc = q @ i_t.T
        v, ix = sc.topk(min(k, sc.shape[1]), dim=1)
        all_idx.append(ix.cpu().numpy())
        all_sc.append(v.float().cpu().numpy())
    return np.concatenate(all_idx), np.concatenate(all_sc)
