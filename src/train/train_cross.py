"""Cross-encoder training with a listwise loss over (gold + hard negatives) groups."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.models.encoder import get_device, load_tokenizer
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
    p.add_argument("--pseudo", default=None, help="pseudo-label json from src.train.pseudo_label")
    p.add_argument("--memory", action="store_true", help="append labeled reviews to items")
    p.add_argument("--mem_n", type=int, default=2, help="memory reviews per item")
    p.add_argument("--mem_p", type=float, default=0.5,
                   help="share of labeled queries whose gold gets a self-split memory")
    p.add_argument("--mem_wpr", type=int, default=40)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--bf16", action="store_true", help="bf16 autocast (needed for DeBERTa-v3)")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing to save memory")
    p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after N batches")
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
        groups.append((r["reviews"], r["gold"], pool, "lab"))
    if args.pseudo:
        # confident test predictions as extra training queries (self-training)
        n0 = len(groups)
        by_split = {}
        for e in json.loads(Path(args.pseudo).read_text()):
            by_split.setdefault(e["split"], []).append(e)
        for split, lst in by_split.items():
            rmap = {r["qid"]: r for r in data["splits"][split]}
            q2, i2, _ = load_cands(args.cands, split)
            p2 = {q: i for i, q in enumerate(q2)}
            for e in lst:
                pool = [c for c in i2[p2[e["qid"]]][:args.neg_hi].tolist() if c != e["item"]]
                groups.append((rmap[e["qid"]]["reviews"], e["item"], pool, "pseudo"))
        print(f"pseudo-label queries +{len(groups) - n0}", flush=True)

    if args.memory:
        from src.utils.memory import MemoryText, build_memory
        mem = build_memory(rows)  # labeled train reviews only; valid stays unseen
        mtext = MemoryText(data, args.expand, args.mem_n, args.mem_wpr)

    tok = load_tokenizer(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1).float().to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    dl = DataLoader(groups, batch_size=args.q_per_batch, shuffle=True, collate_fn=lambda b: b,
                    generator=torch.Generator().manual_seed(42))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(dl) * args.epochs // args.accum
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    # bf16 has fp32 range, so no loss scaling is needed
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not args.bf16)
    G = args.n_neg + 1
    t0 = time.time()

    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(dl, desc=f"cross epoch {ep + 1}/{args.epochs}")
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar):
            q_list, i_list = [], []
            for reviews, gold, pool, kind in batch:
                revs = [r for r in reviews if r]
                random.shuffle(revs)
                gold_mem = None
                if args.memory:
                    if kind == "lab":
                        # self-split: some of the query's reviews describe its gold item
                        if random.random() < args.mem_p and len(revs) > args.mem_n:
                            gold_mem, revs = revs[:args.mem_n], revs[args.mem_n:]
                    elif gold in mem:
                        gold_mem = mtext.sample(mem[gold])
                q = query_text(revs, args.wpr)
                negs = random.sample(pool, min(args.n_neg, len(pool)))
                while len(negs) < args.n_neg:
                    negs.append(random.randrange(len(item_texts)))
                for j, it in enumerate([gold] + negs):
                    q_list.append(q)
                    if not args.memory:
                        i_list.append(item_texts[it])
                    elif j == 0:
                        i_list.append(mtext(it, gold_mem))
                    else:
                        i_list.append(mtext(it, mtext.sample(mem[it]) if it in mem else None))
            enc = tok(q_list, i_list, padding=True, truncation="longest_first",
                      max_length=args.max_len, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(**enc).logits.view(-1, G).float()
                loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long,
                                                           device=device))
            scaler.scale(loss / args.accum).backward()
            if (step + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            pbar.set_postfix(loss=f"{loss.item():.3f}")

            if args.max_steps and step + 1 >= args.max_steps:
                sec = (time.time() - t0) / (step + 1)
                mem = torch.cuda.max_memory_allocated() / 2**30 if use_amp else 0
                print(f"\nsmoke test: {sec:.2f} s/batch, peak GPU memory {mem:.1f} GiB, "
                      f"estimated epoch {sec * len(dl) / 3600:.1f} h ({len(dl)} batches)")
                return

        # save every epoch so a crash does not lose finished epochs
        save(model, tok, Path(args.out) / f"epoch{ep + 1}", args)

    save(model, tok, Path(args.out), args)


if __name__ == "__main__":
    main()
