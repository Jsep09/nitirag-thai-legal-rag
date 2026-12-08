# Retrieval experiments

How retrieval was improved without tuning on the benchmark used for reporting.

## Protocol

1. **Tune on a dev set, never on the test set.** Dev = 1,000 questions sampled (seed 13) from the **train** split of [WangchanX-Legal-ThaiCCL-RAG](https://huggingface.co/datasets/airesearch/WangchanX-Legal-ThaiCCL-RAG). Its test split is never loaded, because it likely overlaps NitiBench-CCL.
2. **Remove leakage.** Dev questions that duplicate a NitiBench-CCL question (normalised exact match, or character 3-gram Jaccard ≥ 0.8) are dropped: 2 exact + 2 near duplicates were removed. 12 questions whose gold section is not in the corpus were dropped; 99.5% of gold sections matched the corpus.
3. **Log every configuration**, including the ones that got worse, with the commit that produced it.
4. **Pre-register the choice.** The configuration is chosen from dev results and committed in this file *before* it is run on NitiBench. NitiBench is run once for that configuration; no further tuning happens after seeing it.
5. Metric definitions and the NitiBench question set (all 3,729) do not change.

## Dev results (2026-12-08, commit `30eaccc`, n = 1,000)

Each stage built on the best configuration so far. Ranked by Recall@5, then MRR. Dev questions can have several gold sections, so Hit@k and Recall@k differ here.

| # | Configuration | Recall@5 | MRR | Hit@1 | Hit@5 | nDCG@10 | p50 latency | LLM cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | + LLM listwise rerank (gpt-4o-mini, top 20) | **0.788** | **0.775** | **0.713** | **0.862** | **0.754** | 1,254 ms | $0.56 / 1k q |
| 2 | Hybrid 0.5/0.5, k=20, cleaned BM25 tokenizer | 0.684 | 0.630 | 0.524 | 0.769 | 0.636 | 549 ms | – |
| 3 | Hybrid 0.5/0.5, k=20 (production baseline) | 0.683 | 0.630 | 0.525 | 0.767 | 0.636 | 498 ms | – |
| 4 | + multi-query expansion (3 paraphrases) | 0.683 | 0.625 | 0.520 | 0.767 | 0.630 | 3,629 ms | $0.09 / 1k q |
| 5 | Hybrid 0.5/0.5, k=40 | 0.682 | 0.632 | 0.527 | 0.764 | 0.641 | 510 ms | – |
| 6 | Hybrid 0.4/0.6, k=40 | 0.681 | 0.632 | 0.538 | 0.762 | 0.635 | 506 ms | – |
| 7 | Hybrid 0.3/0.7, k=40 | 0.680 | 0.634 | 0.541 | 0.759 | 0.637 | 541 ms | – |
| 8 | Hybrid 0.4/0.6, k=20 | 0.667 | 0.624 | 0.534 | 0.745 | 0.625 | 478 ms | – |
| 9 | Hybrid 0.3/0.7, k=20 | 0.661 | 0.626 | 0.539 | 0.738 | 0.626 | 524 ms | – |
| 10 | + HyDE (hypothetical statute passage) | 0.641 | 0.590 | 0.480 | 0.731 | 0.600 | 2,158 ms | $0.07 / 1k q |

Total experiment spend: $0.71 (2,998 gpt-4o-mini calls).

What we learned:
- **Fusion weights and candidate depth barely matter** (all within ±0.02 Recall@5): the baseline 0.5/0.5 was already near-optimal.
- **The cleaned BM25 tokenizer is a wash** (+0.0015 Recall@5).
- **Multi-query expansion adds 3 s of latency for no gain.**
- **HyDE hurts** (−0.043 Recall@5): gpt-4o-mini's invented Thai statute text pulls the dense retriever toward plausible-sounding but wrong sections.
- **LLM reranking is the one big win**: +0.104 Recall@5 and +0.189 Hit@1 for ~0.7 s and ~$0.0006 per question. It can only reorder the top 20 fused candidates, so Hit@10 moves less (0.845 → 0.876).

## Pre-registered choice (committed before any NitiBench run)

```json
{"hybrid_weights": [0.5, 0.5], "candidate_k": 20, "bm25_tokenizer": "newmm_clean", "reranker": "llm"}
```

`answer_top_k` stays at 5 (not tuned on dev, so it is not changed). This configuration will be evaluated once on all 3,729 NitiBench-CCL questions plus the same seeded 100-question end-to-end sample as the baseline, and reported next to the baseline whether it is better or worse.

## Test result (single run, commit `4649834`)

NitiBench-CCL, all 3,729 questions, pre-registered configuration above:

| | Hybrid (before) | Hybrid + LLM rerank |
| --- | --- | --- |
| Hit@1 | 0.567 | 0.729 |
| Hit@5 | 0.802 | 0.887 |
| Hit@10 | 0.869 | 0.900 |
| MRR | 0.667 | 0.797 |
| nDCG@10 | 0.716 | 0.823 |
| Retrieval p50 / p95 | 488 / 998 ms | 1,262 / 1,833 ms |
| End-to-end citation F1 (same 100-question sample) | 0.658 | 0.697 |
| Answerable rate | 89% | 89% |
| Cost per question | $0.0003 | $0.0008 |

This configuration is now the production default on Railway (`RERANKER=llm`, `BM25_TOKENIZER=newmm_clean`). No further tuning was done after this run.
