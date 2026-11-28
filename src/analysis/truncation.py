"""How much review text the cross-encoder actually sees, and whether losing it hurts.

CPU only. Uses the reranked valid run to split queries into hits (gold in top-10) and
misses (gold in top-100 but not top-10), then compares how much of the reviews survived
clipping and whether the gold title's words appear only in the clipped-away part.

    python -m src.analysis.truncation --cands rerank3 --wpr 60 --max_len 384
"""
import argparse
import re

import numpy as np
from transformers import AutoTokenizer

from src.retrieval.bm25 import get_stopwords
from src.utils.cands import load_cands, load_data
from src.utils.data import all_item_texts, query_text

WORD = re.compile(r"[a-z0-9]{3,}")


def kept_query_tokens(lq, li, max_len):
    # mimics truncation="longest_first": the longer side is cut until both fit
    budget = max_len - 3
    if lq + li <= budget:
        return lq
    if min(lq, li) <= budget // 2:
        return lq if lq <= li else budget - li
    return budget // 2


def pct(x):
    return f"{100 * np.mean(x):.1f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cands", default="rerank3")
    p.add_argument("--tokenizer", default="bert-base-uncased")
    p.add_argument("--wpr", type=int, default=60)
    p.add_argument("--max_len", type=int, default=384)
    args = p.parse_args()

    data = load_data()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = get_stopwords()
    item_texts = all_item_texts(data)
    rows = {r["qid"]: r for r in data["splits"]["valid"]}
    qids, idx, _ = load_cands(args.cands, "valid")

    rev_words, kept_word_frac, tok_kept_frac, item_tok = [], [], [], []
    status, ev_kept, ev_dropped_only = [], [], []
    for q, cand in zip(qids, idx):
        r = rows[q]
        revs = [x for x in r["reviews"] if x]
        words = [x.split() for x in revs]
        n_words = sum(len(w) for w in words)
        rev_words.extend(len(w) for w in words)

        clipped = query_text(revs, args.wpr)
        lq = len(tok(clipped, add_special_tokens=False)["input_ids"])
        li = len(tok(item_texts[r["gold"]], add_special_tokens=False)["input_ids"])
        item_tok.append(li)
        kq = kept_query_tokens(lq, li, args.max_len)
        frac_tok = kq / max(lq, 1)
        kept_n = sum(min(len(w), args.wpr) for w in words) * frac_tok
        kept_word_frac.append(kept_n / max(n_words, 1))
        tok_kept_frac.append(frac_tok)

        # approximate the text the model sees: clipped reviews cut at the kept token share
        cw = clipped.split()
        seen = " ".join(cw[:int(len(cw) * frac_tok)]).lower()
        full = " ".join(revs).lower()
        title = data["items"][r["gold"]].get("title") or ""
        tw = {w for w in WORD.findall(title.lower()) if w not in stop}
        in_seen = {w for w in tw if w in WORD.findall(seen)}
        in_full = {w for w in tw if w in WORD.findall(full)}
        ev_kept.append(len(in_seen) > 0)
        ev_dropped_only.append(len(in_full - in_seen) > 0)

        pos = np.where(cand[:100] == r["gold"])[0]
        status.append("hit" if len(pos) and pos[0] < 10 else "miss" if len(pos) else "out")

    rev_words = np.array(rev_words)
    status = np.array(status)
    kept_word_frac, ev_kept, ev_dropped_only = map(np.array, (kept_word_frac, ev_kept,
                                                              ev_dropped_only))
    print(f"review length (words): mean {rev_words.mean():.0f}  median {np.median(rev_words):.0f}  "
          f"p90 {np.percentile(rev_words, 90):.0f}  max {rev_words.max()}")
    print(f"reviews longer than wpr={args.wpr}: {pct(rev_words > args.wpr)}")
    print(f"gold item text tokens: median {np.median(item_tok):.0f}  p90 {np.percentile(item_tok, 90):.0f}")
    print(f"share of review words the model sees: mean {pct(kept_word_frac)}  "
          f"(queries seeing <50%: {pct(kept_word_frac < 0.5)})")

    print(f"\n{'group':<6} {'n':>5} {'words seen':>10} {'title words seen':>17} "
          f"{'title words only in dropped text':>33}")
    for g in ("hit", "miss", "out"):
        m = status == g
        if m.any():
            print(f"{g:<6} {m.sum():>5} {pct(kept_word_frac[m]):>10} {pct(ev_kept[m]):>17} "
                  f"{pct(ev_dropped_only[m]):>33}")

    # hit rate by how much text was seen (gold reachable in top-100 only)
    m = status != "out"
    bins = np.unique(np.quantile(kept_word_frac[m], [0, 0.25, 0.5, 0.75, 1.0]))
    print("\nhit rate (gold in top-100) by share of review words seen:")
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = m & (kept_word_frac >= lo) & (kept_word_frac <= hi)
        print(f"  {lo:.2f}-{hi:.2f}: n={b.sum():>4}  R@10 within top-100 = {pct(status[b] == 'hit')}")


if __name__ == "__main__":
    main()
