| Mode | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.466 | 0.707 | 0.707 | 0.786 | 0.568 | 0.621 | 268 | 365 |
| BM25 (PyThaiNLP) | 0.555 | 0.752 | 0.752 | 0.807 | 0.640 | 0.681 | 388 | 978 |
| Hybrid (RRF) | 0.567 | 0.802 | 0.802 | 0.869 | 0.667 | 0.716 | 488 | 998 |
| Hybrid + LLM rerank | 0.729 | 0.887 | 0.887 | 0.900 | 0.797 | 0.823 | 1262 | 1833 |

| End-to-end (n=100, same sample) | Citation P | Citation R | Citation F1 | Answerable | Dropped citations | p50 s | p95 s | Cost / query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid (RRF) + gpt-4o-mini | 0.653 | 0.670 | 0.658 | 89% | 3% | 2.9 | 5.4 | $0.0003 |
| Hybrid + LLM rerank + gpt-4o-mini | 0.688 | 0.720 | 0.697 | 89% | 2% | 3.1 | 5.2 | $0.0008 |
