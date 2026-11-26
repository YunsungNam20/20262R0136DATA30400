"""Cross-encoder training with a listwise loss over (gold + hard negatives) groups."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.models.encoder import get_device
from src.utils.cands import load_cands, load_data
from src.utils.data import all_item_texts, query_text
from src.utils.seed import set_seed


def save(model, tok, out, args):
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"saved → {out}", flush=True)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="bert-base-uncased")
    p.add_argument("--cands", default="fused")
    p.add_argument("--train_split", default="train", choices=["train", "full"])
    p.add_argument("--out", default="checkpoints/cross")
    p.add_argument("--n_neg", type=int, default=7)
    p.add_argument("--neg_hi", type=int, default=30, help="sample negatives from top-N candidates")
    p.add_argument("--q_per_batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_len", type=int, default=320)
    p.add_argument("--wpr", type=int, default=40)
    p.add_argument("--expand", action="store_true")
    args = p.parse_args()

    device = get_device()
    data = load_data()
    item_texts = all_item_texts(data, args.expand)
    rows = data["splits"][args.train_split]
    qids, idx, _ = load_cands(args.cands, args.train_split)
    pos_of = {q: i for i, q in enumerate(qids)}
    groups = []
    for r in rows:
        pool = [c for c in idx[pos_of[r["qid"]]][:args.neg_hi].tolist() if c != r["gold"]]
        groups.append((r["reviews"], r["gold"], pool))

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1).to(device)

    dl =DataLoader(groups, batch_size=args.q_per_batch, shuffle=True, collate_fn=lambda b: b,
                    generator=torch.Generator().manual_seed(42))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    G = args.n_neg + 1

    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(dl, desc=f"cross epoch {ep + 1}/{args.epochs}")
        for batch in pbar:
            q_list, i_list = [], []
            for reviews, gold, pool in batch:
                revs = [r for r in reviews if r]
                random.shuffle(revs)
                q = query_text(revs, args.wpr)
                negs = random.sample(pool, min(args.n_neg, len(pool)))
                while len(negs) < args.n_neg:
                    negs.append(random.randrange(len(item_texts)))
                for it in [gold] + negs:
                    q_list.append(q)
                    i_list.append(item_texts[it])
            enc = tok(q_list, i_list, padding=True, truncation="longest_first",
                      max_length=args.max_len, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits.view(-1, G).float()
                loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long,
                                                           device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        # save every epoch so a crash does not lose finished epochs
        save(model, tok, Path(args.out) / f"epoch{ep + 1}", args)

    save(model, tok, Path(args.out), args)


if __name__ == "__main__":
    main()
