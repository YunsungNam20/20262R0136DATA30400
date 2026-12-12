"""Widen a finished cross-encoder rerank from top-30 to top-K without re-scoring the top-30.

Equivalent to `rerank --cands BASE --topk K` with the same model, but only positions
[lo, K) are scored. The previous run (`--prev`, top-30 of BASE) stored
z30(cross) + w_prev * z30(BASE); subtracting the BASE part recovers z30(cross), which is
an affine map of the raw scores. The overlap [lo, 30) is scored again to fit that map, so
all K raw scores end up on one scale before the usual z(cross) + w * z(BASE) mix.

    python -m src.retrieval.rerank_extend --model checkpoints/cross_deb --expand --bf16 \
        --base rerank8 --prev rerank12 --name rerank12_50 --topk 50 --lo 27 \
        --mix_from cache/cands/rerank12_50_mix.json --split test
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from src.models.encoder import get_device, load_tokenizer
from src.retrieval.rerank import cross_scores, z
from src.utils.cands import CAND_DIR, load_cands, load_data, report, save_cands
from src.utils.data import all_item_texts
from src.utils.seed import set_seed


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base", default="rerank8")
    p.add_argument("--prev", default="rerank12", help="finished top-PREV_K rerank of --base")
    p.add_argument("--prev_k", type=int, default=30)
    p.add_argument("--name", required=True)
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--lo", type=int, default=27, help="first position scored again (overlap)")
    p.add_argument("--mix_from", required=True, help="mixing weight tuned on valid at --topk")
    p.add_argument("--split", default="test")
    p.add_argument("--wpr", type=int, default=60)
    p.add_argument("--max_len", type=int, default=384)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    P, K, lo = args.prev_k, args.topk, args.lo
    assert 0 < lo <= P - 2 < K, "need at least two overlap positions"

    device = get_device()
    data = load_data()
    item_texts = all_item_texts(data, args.expand)
    tok = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    w = json.loads(open(args.mix_from).read())["w"]
    w_prev = json.loads((CAND_DIR / f"{args.prev}_mix.json").read_text())["w"]

    qids, idx, sc = load_cands(args.base, args.split)
    qp, ip, sp = load_cands(args.prev, args.split)
    assert list(qp) == list(qids), "base and prev must list queries in the same order"

    # z30(cross) at base positions, recovered from the previous mixed scores
    zb = z(sc[:, :P])
    zc = np.zeros((len(qids), P), dtype=np.float64)
    for r in range(len(qids)):
        pos = {int(it): j for j, it in enumerate(idx[r, :P])}
        for j in range(P):
            k = pos[int(ip[r, j])]
            zc[r, k] = sp[r, j] - w_prev * zb[r, k]

    rows_map = {r["qid"]: r for r in data["splits"][args.split]}
    rows = [rows_map[q] for q in qids]
    raw = cross_scores(model, tok, rows, idx[:, lo:K], item_texts, K - lo, args.wpr,
                       args.max_len, args.bs, device,
                       torch.bfloat16 if args.bf16 else torch.float16).astype(np.float64)

    # per query: raw = a * z30 + b, fitted on the overlap
    ov = P - lo
    cs = np.zeros((len(qids), K), dtype=np.float64)
    errs = []
    for r in range(len(qids)):
        x, y = zc[r, lo:P], raw[r, :ov]
        a, b = np.polyfit(x, y, 1)
        errs.append(np.abs(y - (a * x + b)).max() / (abs(a) + 1e-6))
        cs[r, :P] = a * zc[r] + b
        cs[r, P:K] = raw[r, ov:]
    errs = np.array(errs)
    print(f"overlap fit error in z units: median {np.median(errs):.4f}, "
          f"95% {np.quantile(errs, 0.95):.4f}, max {errs.max():.4f}")
    if np.median(errs) > 0.05:
        raise SystemExit("overlap scores do not match the previous run; not saving")

    f = z(cs) + w * z(sc[:, :K])
    order = np.argsort(-f, 1)
    top_idx = np.take_along_axis(idx[:, :K], order, 1)
    top_sc = np.take_along_axis(f, order, 1)
    rest_sc = top_sc.min(1, keepdims=True) - 1 - np.arange(idx.shape[1] - K)[None, :]
    save_cands(args.name, args.split, qids, np.concatenate([top_idx, idx[:, K:]], 1),
               np.concatenate([top_sc, rest_sc], 1))
    report(args.name, args.split, data)


if __name__ == "__main__":
    main()
