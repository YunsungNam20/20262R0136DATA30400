#!/usr/bin/env bash
# Reproduces the final Kaggle submission (public Recall@10 0.81649).
#
#   STUDENT_ID=<id> bash run.sh                 full run: train everything (~50 GPU hours)
#   STUDENT_ID=<id> SKIP_TRAIN=1 bash run.sh    download trained checkpoints, inference only (~12 GPU hours)
#   STUDENT_ID=<id> QUICK=1 bash run.sh         smoke test on a small subset (<1 GPU hour)
#
# Options (env vars)
#   PYTHON=python                    python executable
#   CKPT_REPO=skays12/data304-ckpt   Hugging Face repo with the trained checkpoints (SKIP_TRAIN=1)
#   BASELINES=1                      also build the zero-shot dense baseline (report table)
set -euo pipefail

STUDENT_ID="${STUDENT_ID:?set STUDENT_ID}"
PY="${PYTHON:-python}"
QUICK="${QUICK:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
BASELINES="${BASELINES:-0}"
CKPT_REPO="${CKPT_REPO:-skays12/data304-ckpt}"

# QUICK: one epoch everywhere and no confidence threshold, so every step runs on the subset
if [ "$QUICK" = "1" ]; then
  EP_BI=1; EP_CROSS=1; EP_LARGE=1; PREC=0.0; MIN_PROB=0.0
else
  EP_BI=3; EP_CROSS=2; EP_LARGE=2; PREC=0.9; MIN_PROB=0.9
fi
train() { [ "$SKIP_TRAIN" = "1" ] && return 0; "$@"; }
step() { echo; echo "== $*"; }

LARGE="--bs 64 --wpr 60 --max_len 384 --bf16"          # large cross-encoders at inference
LARGE_TRAIN="--n_neg 15 --neg_hi 50 --q_per_batch 2 --accum 2 --lr 1e-5 --wpr 60 --max_len 384 --bf16 --grad_ckpt"

step "0. Preprocess"
$PY -m src.preprocess
if [ "$QUICK" = "1" ]; then $PY -m src.utils.quick_subset; fi

if [ "$SKIP_TRAIN" = "1" ]; then
  step "0b. Download trained checkpoints from $CKPT_REPO"
  $PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$CKPT_REPO", local_dir=".", allow_patterns=["checkpoints/*"],
                  ignore_patterns=["*/epoch*/*"])
EOF
fi

# ---------------------------------------------------------------- Stage 1: candidates
step "1. BM25 (plain and with LLM expansion)"
$PY -m src.retrieval.bm25 --splits train valid test --name bm25
$PY -m src.retrieval.bm25 --splits train valid test --expand --name bm25_exp

if [ "$BASELINES" = "1" ]; then
  step "1b. Baseline: dense retrieval with BERT, no fine-tuning"
  $PY -m src.retrieval.dense --model bert-base-uncased --name dense_zs --splits valid test
fi

step "2. Bi-encoder bi (BM25 negatives) + fusion with BM25"
train $PY -m src.train.train_bi --base bert-base-uncased --bs 32 --epochs $EP_BI --out checkpoints/bi
$PY -m src.retrieval.dense --model checkpoints/bi --name bi --splits train valid test
$PY -m src.retrieval.fuse --inputs bi bm25 --name fused --splits valid train test

step "3. Bi-encoder bi2 (hybrid negatives) + three-way fusion"
train $PY -m src.train.train_bi --base bert-base-uncased --neg_cands fused --neg_hi 100 --hard_negs 7 \
    --epochs $EP_BI --grad_ckpt --out checkpoints/bi2
$PY -m src.retrieval.dense --model checkpoints/bi2 --name bi2 --splits train valid test
$PY -m src.retrieval.fuse --inputs bi2 bi bm25 --name fused3 --splits valid train test

# ---------------------------------------------------------------- Stage 2 part 1: first rerankers
if [ "$SKIP_TRAIN" != "1" ]; then
  step "4. BERT cross-encoder cross2 -> rerank3 (top-100 of fused3)"
  $PY -m src.train.train_cross --base bert-base-uncased --cands fused3 --out checkpoints/cross2 \
      --epochs $EP_CROSS --n_neg 15 --neg_hi 100 --wpr 60 --max_len 384
  $PY -m src.retrieval.rerank --model checkpoints/cross2 --cands fused3 --name rerank3 \
      --topk 100 --wpr 60 --max_len 384 --splits valid test

  step "5. ELECTRA-large cross_large -> rerank5_30 (top-30 of rerank3)"
  $PY -m src.train.train_cross --base google/electra-large-discriminator --cands fused3 \
      --out checkpoints/cross_large --epochs $EP_LARGE $LARGE_TRAIN
  $PY -m src.retrieval.rerank --model checkpoints/cross_large --cands rerank3 --name rerank5_30 \
      --topk 30 $LARGE --splits valid test

  step "6. Pseudo-labels round 1 (90% valid precision)"
  $PY -m src.train.pseudo_label --cands rerank5_30 --target_precision $PREC --out cache/pseudo/pseudo.json
fi

step "7. fused4 -> bi3 (expansion + pseudo-labels) -> fused5"
$PY -m src.retrieval.fuse --inputs bi2 bi bm25_exp --name fused4 --splits valid train test
train $PY -m src.train.train_bi --base bert-base-uncased --neg_cands fused4 --neg_hi 100 --hard_negs 7 \
    --epochs $EP_BI --grad_ckpt --expand --pseudo cache/pseudo/pseudo.json --out checkpoints/bi3
$PY -m src.retrieval.dense --model checkpoints/bi3 --name bi3 --splits train valid test --expand
$PY -m src.retrieval.fuse --inputs bi3 bi2 bm25_exp --name fused5 --splits valid train test

# ---------------------------------------------------------------- Stage 2 part 2: cascade on fused5
step "8. cross_exp (BERT, expansion + pseudo-labels) -> rerank6 (top-100 of fused5)"
train $PY -m src.train.train_cross --base bert-base-uncased --cands fused5 --out checkpoints/cross_exp \
    --epochs $EP_CROSS --n_neg 15 --neg_hi 100 --wpr 60 --max_len 384 --expand --pseudo cache/pseudo/pseudo.json
$PY -m src.retrieval.rerank --model checkpoints/cross_exp --cands fused5 --name rerank6 \
    --topk 100 --wpr 60 --max_len 384 --expand --splits valid test

step "9. rerank7: ELECTRA-large on top-30 of rerank6"
$PY -m src.retrieval.rerank --model checkpoints/cross_large --cands rerank6 --name rerank7 \
    --topk 30 $LARGE --splits valid test

step "10. cross_large_exp (ELECTRA continued, expansion + pseudo-labels) -> rerank8"
train $PY -m src.train.train_cross --base checkpoints/cross_large --cands fused5 --out checkpoints/cross_large_exp \
    --epochs 1 $LARGE_TRAIN --expand --pseudo cache/pseudo/pseudo.json
$PY -m src.retrieval.rerank --model checkpoints/cross_large_exp --cands rerank7 --name rerank8 \
    --topk 30 $LARGE --expand --splits valid test

if [ "$SKIP_TRAIN" != "1" ]; then
  step "11. Pseudo-labels round 3: teacher = rerank8 + memory + time + assignment"
  $PY -m src.train.pseudo_label --cands rerank8 --target_precision $PREC --out cache/pseudo/pseudo2.json
  $PY -m src.retrieval.memfuse --base rerank8 --base_k 30 --beta 1.0 --gamma 1.5 --name r8_m10_t15
  $PY -m src.retrieval.assign --base r8_m10_t15 --temp 0.5 --k 30 --iters 50 --valid_base rerank8 \
      --name r8_m10_t15_asg
  $PY -m src.train.pseudo_merge --final r8_m10_t15_asg --prev cache/pseudo/pseudo2.json \
      --min_prob $MIN_PROB --out cache/pseudo/pseudo3.json
fi

step "12. DeBERTa-v3-large -> rerank12 (ensemble with rerank8 on its top-30)"
train $PY -m src.train.train_cross --base microsoft/deberta-v3-large --cands fused5 --out checkpoints/cross_deb \
    --epochs $EP_LARGE $LARGE_TRAIN --expand --pseudo cache/pseudo/pseudo3.json
$PY -m src.retrieval.rerank --model checkpoints/cross_deb --cands rerank8 --name rerank12 \
    --topk 30 $LARGE --expand --splits valid test

# ---------------------------------------------------------------- Stage 3: test-time signals
step "13. Review memory (beta 0.75) + review time (gamma 1.5) + one-to-one assignment (T 0.5)"
$PY -m src.retrieval.memfuse --base rerank12 --base_k 30 --beta 0.75 --gamma 1.5 --name final_mem
$PY -m src.retrieval.assign --base final_mem --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final

step "14. Submission"
$PY -m src.predict --student_id "$STUDENT_ID" --source final
echo "Done: outputs/${STUDENT_ID}_final.csv"
