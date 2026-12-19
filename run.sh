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
step "13a. DeBERTa ensemble on the top 50 (input of the learned ranker)"
if [ "$QUICK" != "1" ] && [ -f precomputed/rerank12_50x_test.npz ] && [ "${RECOMPUTE_TOP50:-0}" != "1" ]; then
  # exact score files of the submitted run (7.4 GPU hours to recompute; RECOMPUTE_TOP50=1 does it)
  cp precomputed/rerank12_50x_valid.npz precomputed/rerank12_50x_test.npz cache/cands/
else
  $PY -m src.retrieval.rerank --model checkpoints/cross_deb --cands rerank8 --name rerank12_50x \
      --topk 50 $LARGE --expand --splits valid test
fi

step "13b. Hand-set Stage 3 on the top 30 (review memory + time + memory-only items, assignment)"
$PY -m src.retrieval.memfuse --base rerank12 --base_k 30 --beta 0.75 --gamma 1.5 --mem_only_gap 3 --name hand_mem
$PY -m src.retrieval.assign --base hand_mem --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final_hand

step "13c. Hand-set Stage 3 on the top 50"
$PY -m src.retrieval.memfuse --base rerank12_50x --base_k 50 --beta 0.75 --gamma 1.5 --name hand50_mem
$PY -m src.retrieval.assign --base hand50_mem --temp 0.5 --k 30 --iters 50 --valid_base rerank12_50x --name final_hand50

step "13d. Learned Stage 3, plain simulation (LambdaRank, 18 features, one model)"
$PY -m src.retrieval.ltr --variant plain --name ltr_plain --cv
$PY -m src.retrieval.assign --base ltr_plain --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final_plain

step "13e. Learned Stage 3, symmetric simulation + metadata gaps (10 bagged models)"
$PY -m src.retrieval.ltr --variant symmeta --name ltr_sym --cv
$PY -m src.retrieval.assign --base ltr_sym --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final_sym

step "13f. Learned Stage 3, symmetric simulation, pointwise classifier (10 bagged models)"
$PY -m src.retrieval.ltr --variant symmeta --objective binary --name ltr_clf
$PY -m src.retrieval.assign --base ltr_clf --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final_clf

step "13g. Reciprocal-rank blend of the five Stage 3 views (teacher for 13h)"
$PY -m src.retrieval.blend --name final_blend --runs final_sym:1 final_clf:0.5 final_plain:0.25 final_hand:0.25 final_hand50:0.125

step "13h. LambdaRank on the simulation + cross-fitted test pseudo-labels (>=4 of 5 views agree with the blend)"
$PY -m src.retrieval.ltr --variant pseudo --teacher final_blend --agree 4 --name ltr_pl
$PY -m src.retrieval.assign --base ltr_pl --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final

step "14. Submission"
$PY -m src.predict --student_id "$STUDENT_ID" --source final
echo "Done: outputs/${STUDENT_ID}_final.csv"
