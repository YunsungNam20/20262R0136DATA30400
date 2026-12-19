# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of one product, return 10 candidate product IDs from a 50,000-item catalog (metric: Recall@10).
**Final public leaderboard Recall@10: 0.85517.**

## Pipeline

```
5 reviews ─┬─ BM25 (own implementation, LLM-expanded item text) ─┐
           └─ 3 fine-tuned BERT bi-encoders (listwise InfoNCE) ──┴─ z-score fusion → top-200   (Stage 1)
                                                                        │
     BERT cross-encoder (top-100) → ELECTRA-large (top-30) → ELECTRA-large + pseudo-labels (top-30)
                                → DeBERTa-v3-large, ensembled with the cascade (top-30)       (Stage 2)
                                                                        │
     DeBERTa top-50 + memory-only items → LambdaRank over model scores, review memory, review
     time and review metadata (trained on a simulated test setting; 10 bagged models)
     + hand-set fusion z(model)+0.75·z(memory)+1.5·z(time) → one-to-one assignment (T 0.5) each
     → reciprocal-rank blend of five views (two rankers, one classifier, two hand-set)
     → LambdaRank again, with test pseudo-labels from the blend (cross-fitted)              (Stage 3)
                                                                        ▼
                                                   top-10 → outputs/<studentID>_final.csv
```

The report explains every component and the experiments behind it; every step of the project, with its validation and leaderboard score, is listed in [`docs/development_log.md`](docs/development_log.md).

## 1. Environment

```bash
git clone https://github.com/YunsungNam20/20262R0136DATA30400.git
cd 20262R0136DATA30400
python -m venv .venv && source .venv/bin/activate      # or use an existing conda env
pip install -r requirements.txt
```

- A CUDA GPU with at least 16 GB is needed for the large cross-encoders (tested on one NVIDIA L4, 24 GB; DeBERTa training peaks at about 10 GB).
- Python 3.10 or later. `protobuf>=7.36.1` and `sentencepiece` are required by the DeBERTa-v3 tokenizer. On SageMaker, pip may warn that `sagemaker` or `databricks-sdk` want protobuf<7; the pipeline does not use those packages, so the warning is harmless.
- Stage 3 and BM25 also run on a CPU.
- All seeds are fixed to 42 for `random`, NumPy and PyTorch (`src/utils/seed.py`).

## 2. Data

The provided data folder is committed as `data/` (every file is under GitHub's 100 MB limit), so a fresh clone runs as is. The pipeline reads these four files:

```
data/catalog.json  data/train_gold.json  data/test_queries.json  data/category_taxonomy.txt
```

## 3. Reproduce the final submission

Three ways to run, all from the repository root:

| Command | What it does | Time (one L4) |
| --- | --- | --- |
| `STUDENT_ID=<id> SKIP_TRAIN=1 bash run.sh` | **Recommended.** Downloads the trained checkpoints, then runs retrieval, reranking and Stage 3 | ~12 h |
| `STUDENT_ID=<id> bash run.sh` | Trains every model from scratch, then predicts | ~50 h |
| `STUDENT_ID=<id> QUICK=1 bash run.sh` | Smoke test: every step, 1 epoch, on 96/64/64 train/valid/test queries and 3,000 items. Checks that the pipeline runs; its scores mean nothing | ~20 min |

The output is `outputs/<id>_final.csv` (19,858 rows, 10 item IDs each). Set `PYTHON=/path/to/python` if `python` is not the environment you installed into.

The quick mode was run end to end from a fresh clone on 12 December 2026 (about 18 minutes). Run it in a separate clone: it writes the same `cache/` and `checkpoints/` paths as a real run.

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
| 13a DeBERTa top-50 | `rerank12_50x` (copied from `precomputed/`) | 0.7470 | |
| 13b hand-set Stage 3, top 30 | `hand_mem`, `final_hand` | | 0.81720 |
| 13c hand-set Stage 3, top 50 | `hand50_mem`, `final_hand50` | | 0.81629 |
| 13d learned Stage 3, plain simulation | `ltr_plain`, `final_plain` | 0.8020 (simulation CV) | 0.82566 |
| 13e learned Stage 3, symmetric simulation + metadata, 10 models | `ltr_sym`, `final_sym` | 0.8155 (simulation CV) | 0.84933 |
| 13f learned Stage 3, symmetric simulation, binary classifier, 10 models | `ltr_clf`, `final_clf` | | |
| 13g blend of 13b-13f | `final_blend` | | 0.85225 |
| 13h LambdaRank + test pseudo-labels from 13g | `ltr_pl`, `final` | | **0.85517** |

Steps 13b-14 run on a CPU in about 8 minutes.

To submit an intermediate run, for example the baselines in the report table (public 0.03071 for `dense_zs`, 0.49783 for `bi`):

```bash
STUDENT_ID=<id> BASELINES=1 bash run.sh                     # step 1b also builds dense_zs
python -m src.predict --student_id <id> --source dense_zs   # or bm25, bi, fused, rerank8, ...
```

### Kaggle submissions

`run.sh` produces the first selected submission (public 0.85517) as `outputs/<id>_final.csv`. The second (public 0.85406) uses pseudo-labels on which at least 3 instead of 4 views agree:

```bash
python -m src.retrieval.ltr --variant pseudo --teacher final_blend --agree 3 --name ltr_pl3
python -m src.retrieval.assign --base ltr_pl3 --temp 0.5 --k 30 --iters 50 --valid_base rerank12 --name final_pl3
python -m src.predict --student_id <id> --source final_pl3
```

Both files are reproduced byte for byte from the committed code and score files (verified on 19 December 2026).

**Learned Stage 3 (`src/retrieval/ltr.py`).** The hand-set fusion `z(model) + 0.75·z(memory) + 1.5·z(time)` gives one weight to every query, so a strong but wrong memory match can push out the right unlabeled item. A LightGBM LambdaRank model instead learns the combination per candidate from z-scores and ranks of five earlier runs, the memory BM25 score and rank, a labeled-item flag, the review-year gap, the query's memory confidence and a memory-only flag. Validation answers never have labeled reviews, so the training data is a simulation: for about half of the validation queries, two of their own reviews become the memory document of their gold item and the query keeps the rest. At test time the memory holds all labeled reviews and the query keeps all five.

- `--variant plain`: the simulation above, one model (public 0.82566 after assignment).
- `--variant symmeta`: in the plain simulation only the gold item has a two-review memory while every other labeled item keeps five, so the ranker can recognise the gold item by its smaller memory, which never happens at test time. The symmetric simulation cuts every labeled memory to two random reviews; with this fix, gaps in mean rating, helpful votes, verified share and review length become useful features. Ten models on ten simulated splits (seeds 42-51) are averaged (public 0.84933).
- `--objective binary`: the symmetric setting with a pointwise LightGBM classifier instead of LambdaRank; on its own it ranks much like the LambdaRank models, but it errs on different queries, so it adds to the blend (0.85104 → 0.85225).
- `src/retrieval/blend.py` combines the five assigned rankings by weighted reciprocal rank (`final_sym` 1, `final_clf` 0.5, `final_plain` 0.25, `final_hand` 0.25, `final_hand50` 0.125).
- `--variant pseudo`: the simulation still differs from the test set (two-review memories against five). Test queries on which the blend and at least 4 of the 5 views share the top-1 item (11,582 queries) get it as a pseudo-label, and LambdaRank is trained on the symmetric simulation (seeds 42-46) plus these test queries with their real features. Cross-fitting over five folds of test queries keeps each query's own label out of the model that ranks it (0.85225 → 0.85517).

The scripts are deterministic; two runs give identical scores.

**Top-50 scores.** The learned rankers and the top-50 hand-set run read the DeBERTa ensemble on the top 50 (`rerank12_50x`). The exact score files of the submitted run are committed in `precomputed/` (34 MB) and copied by step 13a; set `RECOMPUTE_TOP50=1` to recompute them (7.4 GPU hours; the recomputed top-50 order matches on 99% of queries).

`--mem_only_gap` of `memfuse` (default 10) is the base-score penalty given to items that only the review memory retrieved; 10 effectively excludes them, 3 lets a strong memory match enter the top 10 (used by the 0.81720 submission). Without it the hand-set pipeline scores 0.81649.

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
| `src/retrieval/ltr.py` | Stage 3: LambdaRank over model scores and test-time signals, trained on simulated memory (plain / symmetric) |
| `src/retrieval/blend.py` | Stage 3: reciprocal-rank blend of the assigned rankings |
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
| `docs/development_log.md` | all 50 recorded steps with validation and leaderboard scores |
| `precomputed/` | exact DeBERTa top-50 score files of the submitted run |
| `llm_outputs/`, `llm_logs/` | LLM outputs and every prompt/response |

## 6. LLM usage (GPT-4o mini)

As the course policy requires, every prompt and output of every external LLM call is submitted as separate files:

| File | Contents |
| --- | --- |
| `llm_logs/calls.jsonl.gz` | all **869** calls to `gpt-4o-mini` (limit 1,000), covering all 50,000 items: call number, time, model, full input messages, full output, token usage |
| `llm_outputs/raw.jsonl` | raw model outputs per batch of items |
| `llm_outputs/expansions.json` | parsed item expansions used by the pipeline (keyed by catalog index) |
| `llm_outputs/synthetic.json` | short synthetic reviews also generated from metadata (explored, not used in the final pipeline) |

- Inputs were **product metadata only** (title, store, features, description). No review text, summary or rewrite of a review was ever sent.
- The calls were made by `src/llm/augment.py`. To count them: `python -c "import gzip; print(sum(1 for _ in gzip.open('llm_logs/calls.jsonl.gz')))"`.
- The pipeline reads the committed `llm_outputs/expansions.json`, so reproducing the results makes no API calls and needs no API key.

## 7. Rules followed

- Only the provided data is used.
- Review text is never sent to an external LLM: only metadata goes to GPT-4o mini, in 869 of the allowed 1,000 calls.
- Pretrained checkpoints (`bert-base-uncased`, `google/electra-large-discriminator`, `microsoft/deberta-v3-large`) are general-purpose and not fine-tuned on Amazon product data.
- The TA confirmed that using `train_gold.json` reviews to represent items, pseudo-labelling test queries and adjusting rankings jointly across test queries are allowed.
