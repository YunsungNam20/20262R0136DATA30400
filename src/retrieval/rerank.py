"""Cross-encoder reranking of the top-K first-stage candidates."""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.encoder import get_device, load_tokenizer
from src.utils.cands import CAND_DIR, load_cands, load_data, recall_at, report, save_cands
from src.utils.data import all_item_texts, query_text
from src.utils.seed import set_seed


@torch.no_grad()
def cross_scores(model, tok, rows, idx, item_texts, K, wpr, max_len, bs, device,
                 amp_dtype=torch.float16):
    model.eval().to(device)
    use_amp = device == "cuda"
    out = np.zeros((len(rows), K), dtype=np.float32)
    pairs = [(qi, j) for qi in range(len(rows)) for j in range(K)]
    q_texts = [query_text(r["reviews"], wpr) for r in rows]
    for s in tqdm(range(0, len(pairs), bs), desc="cross", leave=False):
        chunk = pairs[s:s + bs]
        enc = tok([q_texts[qi] for qi, _ in chunk],
                  [item_texts[idx[qi, j]] for qi, j in chunk],
                  padding=True, truncation="longest_first", max_length=max_len,
                  return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            lg = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        for (qi, j), v in zip(chunk, lg):
            out[qi, j] = v
    return out


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def combine(cross, first, w):
    # final score = z(cross) + w * z(first stage)
    return z(cross) + w * z(first)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/cross")
    p.add_argument("--cands", default="fused")
    p.add_argument("--name", default="rerank")
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--wpr", type=int, default=40)
    p.add_argument("--max_len", type=int, default=320)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--mix_from", default=None, help="load mixing weight saved by a previous run")
    p.add_argument("--bf16", action="store_true", help="bf16 autocast (needed for DeBERTa-v3)")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    item_texts = all_item_texts(data, args.expand)
    tok = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    K = args.topk
    w_path = CAND_DIR / f"{args.name}_mix.json"
    w = json.loads(open(args.mix_from).read())["w"] if args.mix_from else None

    for split in args.splits:
        qids, idx, sc = load_cands(args.cands, split)
        rows_map = {r["qid"]: r for r in data["splits"][split]}
        rows = [rows_map[q] for q in qids]
        cs = cross_scores(model, tok, rows, idx, item_texts, K, args.wpr, args.max_len,
                          args.bs, device, torch.bfloat16 if args.bf16 else torch.float16)
        if w is None:
            if split != "valid":
                raise ValueError("process valid first or pass --mix_from")
            gold = [r["gold"] for r in rows]
            best = None
            # large w ~= keep the first-stage order, so reranking never hurts valid
            for cand_w in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1000.0]:
                f = combine(cs, sc[:, :K], cand_w)
                order = np.argsort(-f, 1)
                r10 = recall_at(np.take_along_axis(idx[:, :K], order, 1), gold, ks=(10,))[10]
                if best is None or r10 > best[0]:
                    best = (r10, cand_w)
            w = best[1]
            print(f"mix w={w}  valid R@10={best[0]:.4f}")
            w_path.write_text(json.dumps({"w": w}))
        f = combine(cs, sc[:, :K], w)
        order = np.argsort(-f, 1)
        top_idx = np.take_along_axis(idx[:, :K], order, 1)
        top_sc = np.take_along_axis(f, order, 1)
        # candidates beyond K keep their original order below the reranked ones
        rest_sc = top_sc.min(1, keepdims=True) - 1 - np.arange(idx.shape[1] - K)[None, :]
        new_idx = np.concatenate([top_idx, idx[:, K:]], 1)
        new_sc = np.concatenate([top_sc, rest_sc], 1)
        save_cands(args.name, split, qids, new_idx, new_sc)
        report(args.name, split, data)


if __name__ == "__main__":
    main()
