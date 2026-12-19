# Development log

Every recorded step of the project in order. Valid = Recall@10 on our 2,000-query validation split; Public = Recall@10 on the Kaggle public leaderboard. Blank = not measured or not submitted. "Kept" marks steps that are part of the final pipeline.

| # | Phase | Change | Valid R@10 | Public R@10 | Kept |
| --- | --- | --- | --- | --- | --- |
| 1 | Baselines | BM25, first runs with default settings (two submissions; 0.35542 is the stemmed run in commit 432d671) | 0.3340 | 0.35542 / 0.36267 | no |
| 2 | Baselines | Own BM25: k1 3, b 1, review-frequency query weights, top-70 query terms, stemming | 0.4530 | 0.48131 | yes |
| 3 | Baselines | Dense retrieval with BERT, no fine-tuning (`dense_zs`) | 0.0215 | 0.03071 | no |
| 4 | Baselines | Bi-encoder `bi`: listwise InfoNCE, in-batch + 3 BM25 negatives | 0.4685 | 0.49783 | yes |
| 5 | Baselines | z-score fusion of bi and BM25 | 0.5970 | 0.62171 | yes |
| 6 | Reranking | BERT cross-encoder, 7 negatives, top-50 | 0.6520 | 0.67549 | no |
| 7 | Reranking | Same cross-encoder on top-100 | 0.6595 | | no |
| 8 | Reranking | `cross2`: 2 epochs, 15 negatives from top-100, 60 words per review, 384 tokens | 0.6780 | 0.70158 | yes |
| 9 | Reranking | `bi2` (7 negatives from fused top-100, R@100 0.8960) and three-way fusion `fused3` | | | yes |
| 10 | Reranking | rerank3: cross2 on fused3 | 0.6820 | 0.70782 | yes |
| 11 | Diagnosis | Remove labeled items from test candidates | | 0.37455 | no |
| 12 | Diagnosis | Match test queries to similar labeled queries | weak | | no |
| 13 | Diagnosis | Time-versus-recall measurement of every stage | | | report |
| 14 | Large models | DeBERTa-v3-large blocked by a tokenizer error; ELECTRA-large trained instead | | | |
| 15 | Large models | rerank5_30: ELECTRA-large on top-30 of rerank3 (beat top-50 on validation) | 0.7035 | 0.72847 | yes |
| 16 | Large models | Truncation analysis: expansion must sit near the start of item text | | | yes |
| 17 | Unlabeled data | GPT-4o mini metadata expansion, 869 calls; `bm25_exp` index | | | yes |
| 18 | Unlabeled data | Pseudo-labels round 1 from rerank5_30: 2,744 queries | | | yes |
| 19 | Unlabeled data | `fused4`, `bi3` (R@100 0.9040), `fused5` | | | yes |
| 20 | Unlabeled data | rerank6: `cross_exp` (expansion + pseudo-labels) on fused5 top-100 | | 0.72283 | yes |
| 21 | Unlabeled data | rerank7: ELECTRA-large on top-30 of rerank6 | | 0.73934 | yes |
| 22 | Test-time signals | BM25 index with labeled reviews appended to their items | | 0.63228 (BM25 alone) | idea kept as memory |
| 23 | Test-time signals | Review memory on rerank5_30, β 0.3 / 0.5 / 1.0 | | 0.74750 / 0.74791 / 0.74267 | yes |
| 24 | Test-time signals | Fix: normalise memory fusion over the reranked window only | | | yes |
| 25 | Test-time signals | rerank7 + memory | | 0.76160 | |
| 26 | Test-time signals | rerank8: ELECTRA-large continued with expansion + pseudo-labels; + memory | 0.7040 | 0.76472 | yes |
| 27 | Test-time signals | One-to-one assignment, T 1 / T 0.5; then memory β 1.0 | | 0.77107 / 0.77570 / 0.77872 | yes |
| 28 | Test-time signals | Memory-aware cross-encoder rerank10 (pseudo-labels round 2: 2,988) | | 0.70893 alone, 0.77359 with Stage 3 | no |
| 29 | Test-time signals | Flat bonus for labeled items | | 0.75485 | no |
| 30 | Test-time signals | Review time, γ 0.5 / 1.0 | | 0.79172 / 0.79645 | yes |
| 31 | Test-time signals | Store review period as time for unlabeled items | | 0.79423 | no |
| 32 | Test-time signals | MS MARCO cross-encoder fine-tuned, rerank9 | | 0.79615 | no |
| 33 | Test-time signals | Ensemble rerank8 + rerank5_30; rating closeness ρ 0.5; time as t-statistic | weight 0 | — / 0.79393 / 0.79645 | no |
| 34 | Test-time signals | Review time γ 1.5 / 2.0 | | 0.79685 / 0.79403 | yes (1.5) |
| 35 | Final models | Pseudo-labels round 3 from the full pipeline (3,816); rerank11 = ELECTRA continued again | 0.7075 | 0.79454 | no |
| 36 | Final models | DeBERTa-v3-large: protobuf and float32 fixes; 1 epoch / 2 epochs, ensembled with rerank8 (rerank12) | 0.7285 / 0.7395 | — / 0.81418 | yes |
| 37 | Final models | Retune on rerank12: β 0.75; β 0.5; γ 1.0; T 0.3; T 0.7 | | 0.81649 / 0.81559 / 0.81136 / 0.81196 / 0.81337 | yes (β 0.75) |
| 38 | Final models | Ensemble of DeBERTa epoch 1 and epoch 2 | weight 0 | | no |
| 39 | Final models | DeBERTa on top-50 of rerank8 | 0.7470 | 0.81629 | not selected |
| 40 | Final models | Memory-only candidates: items found only by the review memory may enter (mem_only_gap 3; 732 test queries change) | n/a (valid items not in memory) | 0.81720 | 2nd submission |
| 41 | Final models | Text-model scores only, combined by LambdaRank (5-fold CV on validation) | 0.7505 vs 0.7470 (noise) | | no |
| 42 | Final models | **Learned Stage 3:** LambdaRank on 18 features (model scores, review memory, review time) trained on simulated memory (two reviews of half the validation queries moved into memory); then assignment | 0.8020 simulation CV | 0.82566 | yes (blend) |
| 43 | Final models | Learned Stage 3 + rating / helpful-vote / verified / length gaps; or a full top-50 rerank as input | 0.8305 simulation CV | below 0.82566 | no |
| 44 | Final models | Blend of plain LTR and hand-set Stage 3 (reciprocal rank, weight 0.5 / 0.75 / 1.0); bagging the plain LTR; blending before assignment | | 0.83674 / 0.83674 / 0.83412; 0.83643; 0.83392 | yes (blend) |
| 45 | Final models | Diagnosis: in the simulation only the gold item has a two-review memory. **Symmetric simulation** (every labeled memory cut to two reviews) + metadata gaps; single model, then 10 bagged models; test memory also cut to two reviews | 0.8155 simulation CV | 0.84046; **0.84933**; 0.83512 | yes (10 models, full test memory) |
| 46 | Final models | More features (signed year gap, query year, in-list memory and time ranks); larger trees | 0.8223 vs 0.8227 (3-split CV) | | no |
| 47 | Final models | **Final blend:** symmetric LTR 1 + plain LTR 0.25 + hand-set top-30 0.25 + hand-set top-50 0.125 (with weights 0.5/0.5/0.25: 0.85053; 20 bagged models: 0.85023) | | 0.85104 | yes (base of the final blend) |
| 48 | Final models | Tried for the LTR: TF-IDF memory similarity, memory top-200, 20 memory-only items, larger trees; assignment T 0.3 / 0.7 on the LTR; adding the plain meta LTR to the blend | 0.8227-0.8232 (3-split CV, no change) | 0.84832 / 0.84781; 0.85063 | no |
| 49 | Final models | **Final blend:** add a pointwise classifier on the symmetric features (10 models), weight 0.5 / 0.75 / 1.0 | | 0.85225 / 0.85215 / 0.85174 | yes (teacher of step 50) |

| 50 | Final models | **Test pseudo-labels for the LTR:** queries where the blend and >=k of 5 views agree; LambdaRank on simulation + pseudo-labels, cross-fitted (k = 5 / **4** / 3; 10 simulated splits; second round; three fold splits averaged) | | 0.85275 / **0.85517** / 0.85406; 0.85144; 0.85356; 0.85459 | **final (1st: k=4; 2nd: k=3)** |
