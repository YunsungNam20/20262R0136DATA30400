"""Wall-clock cost vs. valid R@10 for each pipeline stage.

Each stage is re-run on the valid split under a t_* name so existing caches are untouched.
Dense stages are run twice: once with item encoding (index cost) and once reusing
the item embeddings (query cost only). Run on an idle GPU.

    python -m src.analysis.timing
    python -m src.analysis.timing --plot_only
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from src.utils.cands import CAND_DIR, load_cands, load_data, recall_at

OUT_CSV = Path("report/results/timing.csv")
OUT_FIG = Path("report/figures/time_vs_recall.png")


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", *cmd], check=True)
    return time.perf_counter() - t0


def r10(name, gold_of):
    qids, idx, _ = load_cands(name, "valid")
    return recall_at(idx, [gold_of[q] for q in qids], ks=(10,))[10]


def measure(args):
    data = load_data()
    gold_of = {q["qid"]: q["gold"] for q in data["splits"]["valid"]}
    n = len(gold_of)
    sec = {}

    sec["bm25"] = run(["src.retrieval.bm25", "--splits", "valid", "--name", "t_bm25"])
    for tag, model in [("zs", "bert-base-uncased"), ("bi", args.bi)]:
        sec[f"{tag}_index+query"] = run(["src.retrieval.dense", "--model", model,
                                         "--name", f"t_{tag}_full", "--splits", "valid"])
        sec[f"{tag}_query"] = run(["src.retrieval.dense", "--model", model, "--name", f"t_{tag}",
                                   "--splits", "valid", "--items_from", f"t_{tag}_full"])
    w = json.loads((CAND_DIR / "fused_weights.json").read_text())
    sec["fuse"] = run(["src.retrieval.fuse", "--inputs", "t_bi", "t_bm25", "--name", "t_fused",
                       "--splits", "valid", "--weights", str(w["bi"]), str(w["bm25"])])
    for k in (50, 100):
        sec[f"rerank{k}"] = run(["src.retrieval.rerank", "--model", args.cross,
                                 "--cands", "t_fused", "--name", f"t_rr{k}", "--topk", str(k),
                                 "--wpr", "60", "--max_len", "384", "--splits", "valid",
                                 "--mix_from", str(CAND_DIR / f"rerank2_{k}_mix.json")])

    # online cost per query: retrieval with a prebuilt item index
    first = sec["bm25"] + sec["bi_query"] + sec["fuse"]
    rows = [
        ("BM25", sec["bm25"], r10("t_bm25", gold_of)),
        ("Dense (zero-shot)", sec["zs_query"], r10("t_zs", gold_of)),
        ("Bi-encoder", sec["bi_query"], r10("t_bi", gold_of)),
        ("BM25 + Bi fusion", first, r10("t_fused", gold_of)),
        ("+ Cross rerank top-50", first + sec["rerank50"], r10("t_rr50", gold_of)),
        ("+ Cross rerank top-100", first + sec["rerank100"], r10("t_rr100", gold_of)),
    ]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "seconds", "ms_per_query", "valid_r10"])
        for m, s, r in rows:
            wr.writerow([m, f"{s:.1f}", f"{1000 * s / n:.2f}", f"{r:.4f}"])
    (OUT_CSV.with_suffix(".raw.json")).write_text(json.dumps(sec, indent=2))
    print(OUT_CSV.read_text())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    rows = list(csv.DictReader(OUT_CSV.open()))
    x = [float(r["ms_per_query"]) for r in rows]
    y = [float(r["valid_r10"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    ax.plot(x, y, "o", color="#2a6fdb", markersize=7, zorder=3)
    # label offsets (points) chosen to avoid collisions between neighbouring methods
    place = {"Bi-encoder": (8, 6, "left", "bottom"),
             "Dense (zero-shot)": (8, 6, "left", "bottom"), "BM25": (8, -4, "left", "top"),
             "+ Cross rerank top-50": (-8, -4, "right", "top"),
             "+ Cross rerank top-100": (-8, 8, "right", "bottom")}
    for r, xi, yi in zip(rows, x, y):
        dx, dy, ha, va = place.get(r["method"], (8, -4, "left", "top"))
        ax.annotate(f"{r['method']} ({yi:.3f})", (xi, yi), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8, color="#333333", ha=ha, va=va)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(min(x) / 2, max(x) * 2)
    ax.set_xlabel("Inference time per query (ms, log scale, NVIDIA L4)")
    ax.set_ylabel("Valid Recall@10")
    ax.set_ylim(0, max(y) * 1.12)
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    print(f"saved → {OUT_FIG}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bi", default="checkpoints/bi")
    p.add_argument("--cross", default="checkpoints/cross2")
    p.add_argument("--plot_only", action="store_true")
    args = p.parse_args()
    if not args.plot_only:
        measure(args)
    plot()


if __name__ == "__main__":
    main()
