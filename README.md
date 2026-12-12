# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of one product, return 10 candidate product IDs from a 50,000-item catalog (metric: Recall@10).
**Final public leaderboard Recall@10: 0.81649.**

## Pipeline

```
5 reviews ─┬─ BM25 (own implementation, LLM-expanded item text) ─┐
           └─ 3 fine-tuned BERT bi-encoders (listwise InfoNCE) ──┴─ z-score fusion → top-200   (Stage 1)
                                                                        │
     BERT cross-encoder (top-100) → ELECTRA-large (top-30) → ELECTRA-large + pseudo-labels (top-30)
                                → DeBERTa-v3-large, ensembled with the cascade (top-30)       (Stage 2)
                                                                        │
     z(model) + 0.75·z(review memory) + 1.5·z(review time) → one-to-one assignment (T 0.5)   (Stage 3)
                                                                        ▼
                                                   top-10 → outputs/<studentID>_final.csv
```

The report explains every component and the experiments behind it.

## 1. Environment

```bash
git clone https://github.com/YunsungNam20/20262R0136DATA30400.git
cd 20262R0136DATA30400
python -m venv .venv && source .venv/bin/activate      # or use an existing conda env
pip install -r requirements.txt
```

- A CUDA GPU with at least 16 GB is needed for the large cross-encoders (tested on one NVIDIA L4, 24 GB).
- Stage 3 and BM25 also run on a CPU.
- All seeds are fixed to 42 for `random`, NumPy and PyTorch (`src/utils/seed.py`).

## 2. Data

Put the four provided files in `data/` (not committed):

```
data/catalog.json  data/train_gold.json  data/test_queries.json  data/category_taxonomy.txt
```

## 3. Reproduce the final submission

Three ways to run, all from the repository root:

| Command | What it does | Time (one L4) |
| --- | --- | --- |
| `STUDENT_ID=<id> SKIP_TRAIN=1 bash run.sh` | **Recommended.** Downloads the trained checkpoints, then runs retrieval, reranking and Stage 3 | ~12 h |
| `STUDENT_ID=<id> bash run.sh` | Trains every model from scratch, then predicts | ~50 h |
| `STUDENT_ID=<id> QUICK=1 bash run.sh` | Smoke test: every step on 400/200/300 train/valid/test queries, 1 epoch | <1 h |

The output is `outputs/<id>_final.csv` (19,858 rows, 10 item IDs each).

### Trained checkpoints

`SKIP_TRAIN=1` downloads the eight trained models (bi, bi2, bi3, cross2, cross_exp, cross_large, cross_large_exp, cross_deb; about 10 GB) from the Hugging Face repository
**https://huggingface.co/skays12/data304-ckpt** into `checkpoints/`. To use a copy elsewhere, set `CKPT_REPO=<user>/<repo>`.
To download them by hand:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('skays12/data304-ckpt', local_dir='.', allow_patterns=['checkpoints/*'], ignore_patterns=['*/epoch*/*'])"
```

### Notes for a full run

- The run is long. Start it with `nohup bash run.sh > logs/run.log 2>&1 &`, so that a closed browser or a restarted notebook kernel does not stop it.
- The LLM expansions are committed (`llm_outputs/expansions.json`), so no OpenAI key is needed. `src/llm/augment.py` regenerated them (869 GPT-4o mini calls, product metadata only). Every prompt and output is in `llm_logs/`.
- Pseudo-labels are regenerated inside the run (`cache/pseudo/pseudo.json`, `pseudo2.json`, `pseudo3.json`).
- Each reranking step tunes its mixing weight on the validation split and saves it as `cache/cands/<name>_mix.json`.

## 4. What each step produces

| Step in `run.sh` | Output (`cache/cands/<name>_{valid,test}.npz`) | Valid R@10 | Public R@10 |
| --- | --- | --- | --- |
| 1 BM25 | `bm25`, `bm25_exp` | | 0.48131 (`bm25`) |
| 2-3 bi-encoders + fusion | `bi`, `bi2`, `fused`, `fused3` | 0.5970 (`fused`) | 0.62171 (`fused`) |
| 4 BERT cross-encoder | `rerank3` | 0.6820 | 0.70782 |
| 5 ELECTRA-large | `rerank5_30` | 0.7035 | 0.72847 |
| 7 bi3 + fusion | `bi3`, `fused4`, `fused5` | | |
| 8-10 cascade | `rerank6`, `rerank7`, `rerank8` | 0.7040 (`rerank8`) | 0.73934 (`rerank7`) |
| 12 DeBERTa ensemble | `rerank12` | 0.7395 | |
| 13 Stage 3 | `final_mem`, `final` | | **0.81649** |

To submit an intermediate run, for example the baselines in the report table:

```bash
BASELINES=1 ...                                   # builds dense_zs in step 1b
python -m src.predict --student_id <id> --source dense_zs   # or bm25, bi, fused, rerank8, ...
```

## 5. Code layout

| Path | Role |
| --- | --- |
| `run.sh` | the whole pipeline |
| `src/preprocess.py` | JSON → `cache/data.pkl` (train/valid 90/10 split with seed 42, test) |
| `src/retrieval/bm25.py` | BM25 (k1 3, b 1, review-frequency query weights, top-70 query terms) |
| `src/retrieval/dense.py` | bi-encoder retrieval (zero-shot or fine-tuned) |
| `src/retrieval/fuse.py` | z-score fusion, weights tuned on valid |
| `src/retrieval/rerank.py` | cross-encoder reranking of the top-K, mixed with the previous stage |
| `src/retrieval/memfuse.py` | Stage 3: review memory and review time fused into the scores |
| `src/retrieval/assign.py` | Stage 3: one-to-one assignment over test queries (Sinkhorn) |
| `src/retrieval/rerank_extend.py` | widens a finished top-30 rerank to top-K by scoring only the extra ranks (used for the top-50 variant) |
| `src/retrieval/ensemble.py` | score-level ensemble of two runs (an ablation) |
| `src/train/train_bi.py` | bi-encoder training (listwise InfoNCE, hard negatives, pseudo-labels, expansion) |
| `src/train/train_cross.py` | cross-encoder training (listwise over gold + 15 negatives; bf16, gradient checkpointing) |
| `src/train/pseudo_label.py` | pseudo-labels at 90% validation precision |
| `src/train/pseudo_merge.py` | round-3 pseudo-labels from the full pipeline |
| `src/llm/augment.py` | GPT-4o mini metadata expansion (≤1,000 calls, logged) |
| `src/utils/quick_subset.py` | subset for `QUICK=1` |
| `src/analysis/` | diagnostics used in the report (timing, truncation, memory confidence, overlap) |
| `llm_outputs/`, `llm_logs/` | LLM outputs and every prompt/response |

## 6. Rules followed

- Only the provided data is used.
- Review text is never sent to an external LLM: only metadata goes to GPT-4o mini, in 869 of the allowed 1,000 calls.
- Pretrained checkpoints (`bert-base-uncased`, `google/electra-large-discriminator`, `microsoft/deberta-v3-large`) are general-purpose and not fine-tuned on Amazon product data.
- The TA confirmed that using `train_gold.json` reviews to represent items, pseudo-labelling test queries and adjusting rankings jointly across test queries are allowed.
