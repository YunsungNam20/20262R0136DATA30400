"""Bi-encoder fine-tuning with a listwise (InfoNCE) loss over in-batch and hard negatives."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.models.encoder import BiEncoder, encode_texts, get_device
from src.utils.cands import load_cands, load_data, recall_at, topk_chunked
from src.utils.data import all_item_texts, load_json, query_text
from src.utils.seed import set_seed


class PairDataset(Dataset):
    def __init__(self, examples, n_hard, wpr, drop_prob):
        self.ex, self.n_hard, self.wpr, self.drop_prob = examples, n_hard, wpr, drop_prob

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        reviews, pos, neg_pool, cat = self.ex[i]
        # augmentation: shuffle review order and sometimes drop one review
        reviews = [r for r in reviews if r]
        random.shuffle(reviews)
        if len(reviews) > 2 and random.random() < self.drop_prob:
            reviews = reviews[:-1]
        negs = random.sample(neg_pool, min(self.n_hard, len(neg_pool))) if neg_pool else []
        return query_text(reviews, self.wpr), pos, negs, cat


def collate(batch):
    q, pos, negs, cat = zip(*batch)
    return list(q), list(pos), list(negs), list(cat)


def build_examples(data, split, neg_cands, neg_lo, neg_hi, cat2idx):
    rows = data["splits"][split]
    qids, idx, _ = load_cands(neg_cands, split)
    pos_of = {q: i for i, q in enumerate(qids)}
    ex = []
    for r in rows:
        cand = idx[pos_of[r["qid"]]][neg_lo:neg_hi].tolist()
        pool = [c for c in cand if c != r["gold"]]
        ex.append((r["reviews"], r["gold"], pool, cat2idx.get(r["cat"], -100)))
    return ex


def evaluate(model, data, split, item_texts, args, device):
    rows = data["splits"][split]
    item_emb = encode_texts(model, item_texts, args.i_max_len, args.eval_bs, device, "items")
    q_emb = encode_texts(model, [query_text(r["reviews"], args.wpr) for r in rows],
                         args.q_max_len, args.eval_bs, device, split)
    idx, _ = topk_chunked(q_emb, item_emb, 100, device=device)
    return recall_at(idx, [r["gold"] for r in rows], ks=(10, 100))


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="bert-base-uncased")
    p.add_argument("--train_split", default="train", choices=["train", "full"])
    p.add_argument("--eval_split", default="valid")
    p.add_argument("--out", default="checkpoints/bi")
    p.add_argument("--neg_cands", default="bm25", help="candidate run used for hard negatives")
    p.add_argument("--neg_lo", type=int, default=0)
    p.add_argument("--neg_hi", type=int, default=50)
    p.add_argument("--hard_negs", type=int, default=3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--temp", type=float, default=0.05)
    p.add_argument("--q_max_len", type=int, default=256)
    p.add_argument("--i_max_len", type=int, default=192)
    p.add_argument("--wpr", type=int, default=50, help="max words per review")
    p.add_argument("--drop_review", type=float, default=0.3)
    p.add_argument("--mtl", type=float, default=0.0, help="weight of the category loss (0 = off)")
    p.add_argument("--pseudo", default=None)
    p.add_argument("--synthetic", default=None)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing to save memory")
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--no_eval", action="store_true")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    cats = data["categories"]
    cat2idx = {c: i for i, c in enumerate(cats)}
    item_texts = all_item_texts(data, args.expand)

    ex = build_examples(data, args.train_split, args.neg_cands, args.neg_lo, args.neg_hi, cat2idx)
    if args.pseudo:
        n0 = len(ex)
        pl = load_json(args.pseudo)
        by_split = {}
        for e in pl:
            by_split.setdefault(e["split"], []).append(e)
        for split, lst in by_split.items():
            rows = {r["qid"]: r for r in data["splits"][split]}
            qids, idx, _ = load_cands(args.neg_cands, split)
            pos_of = {q: i for i, q in enumerate(qids)}
            for e in lst:
                cand = idx[pos_of[e["qid"]]][args.neg_lo:args.neg_hi].tolist()
                ex.append((rows[e["qid"]]["reviews"], e["item"],
                           [c for c in cand if c != e["item"]], -100))
        print(f"pseudo-label pairs +{len(ex) - n0}")
    if args.synthetic:
        n0 = len(ex)
        n_items = len(data["items"])
        for k, revs in load_json(args.synthetic).items():
            if revs:
                ex.append((revs, int(k), random.sample(range(n_items), 20), -100))
        print(f"synthetic pairs +{len(ex) - n0}")
    print(f"training examples: {len(ex):,}")

    ds = PairDataset(ex, args.hard_negs, args.wpr, args.drop_review)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=collate, drop_last=True,
                    generator=torch.Generator().manual_seed(42))

    model = BiEncoder(args.base, n_categories=len(cats) if args.mtl > 0 else 0).to(device)
    if args.grad_ckpt:
        model.bert.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = None
    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{args.epochs}")
        for q_txt, pos, negs, cat in pbar:
            # items = B positives followed by the hard negatives of every query
            item_ids = list(pos) + [n for ns in negs for n in ns]
            qb = {k: v.to(device) for k, v in model.tokenize(q_txt, args.q_max_len).items()}
            ib = {k: v.to(device) for k, v in
                  model.tokenize([item_texts[i] for i in item_ids], args.i_max_len).items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                q_emb, q_raw = model(qb, return_raw=True)
                i_emb, i_raw = model(ib, return_raw=True)
                logits = (q_emb @ i_emb.T).float() / args.temp
                B = len(pos)
                item_t = torch.tensor(item_ids, device=device)
                pos_t = torch.tensor(pos, device=device)
                same = item_t[None, :] == pos_t[:, None]
                label_mask = torch.zeros_like(same)
                label_mask[torch.arange(B), torch.arange(B)] = True
                # mask copies of a query's own positive (false negatives)
                logits = logits.masked_fill(same & ~label_mask, -1e4)
                loss = F.cross_entropy(logits, torch.arange(B, device=device))
                # optional multi-task loss: predict the leaf category from query and item embeddings
                if args.mtl > 0:
                    cat_t = torch.tensor(cat, device=device)
                    if (cat_t >= 0).any():
                        lq = F.cross_entropy(model.cls_head(q_raw).float(), cat_t, ignore_index=-100)
                        li = F.cross_entropy(model.cls_head(i_raw[:B]).float(), cat_t,
                                             ignore_index=-100)
                        loss = loss + args.mtl * (lq + li) / 2
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        if not args.no_eval and args.train_split != "full":
            r = evaluate(model, data, args.eval_split, item_texts, args, device)
            print(f"[epoch {ep + 1}] {args.eval_split} R@10={r[10]:.4f} R@100={r[100]:.4f}",
                  flush=True)
            # keep the epoch with the best recall@100 (what the reranker sees)
            key = (r[100], r[10])
            if best is None or key > best:
                best = key
                save(model, args.out, args, ep + 1)
        else:
            save(model, args.out, args, ep + 1)
    if best is not None:
        print(f"best {args.eval_split} R@100={best[0]:.4f} R@10={best[1]:.4f}")


def save(model, out, args, epoch):
    Path(out).mkdir(parents=True, exist_ok=True)
    model.save(out)
    (Path(out) / "train_args.json").write_text(json.dumps({**vars(args), "epoch": epoch}, indent=2))
    print(f"saved epoch {epoch} → {out}", flush=True)


if __name__ == "__main__":
    main()
