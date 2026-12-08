# NitiRAG — Thai Legal RAG, evaluated on NitiBench

Question answering over Thai corporate & commercial law that **cites the exact statute section** for every claim, and is **measured against a published, expert-annotated benchmark** instead of hand-picked demo questions.

- Benchmark: [NitiBench](https://arxiv.org/abs/2502.10868) (VISTEC / VISAI, EMNLP 2025) — CCL split, 35 Thai legislations, 5,127 sections
- Retrieval: section-based chunking → dense (pgvector) + BM25 with Thai word segmentation (PyThaiNLP) → Reciprocal Rank Fusion → gpt-4o-mini listwise rerank of the top 20
- Generation: multi-turn chat (follow-ups are condensed into standalone questions), JSON-structured answers with section citations, a citation guard that drops sections that were never retrieved, and token streaming to the UI
- Evaluation: Hit@k, Recall@k, MRR, nDCG, citation P/R/F1, latency and cost on the full benchmark — **Hit@1 0.73, Hit@5 0.89, citation F1 0.70** ([results](#evaluation)), tuned on a separate dev set with a pre-registered test run

> Demo only, not legal advice.

## Architecture

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| W[apps/web<br/>React + Vite + MUI<br/>Vercel]
  W -->|SSE /api/chat/stream| G[apps/gateway<br/>Express + TS<br/>Railway]
  G -->|private network| R[services/rag-core<br/>FastAPI + LangChain<br/>Railway]
  R --> P[(Postgres + pgvector<br/>Railway)]
  R --> O[OpenAI API]
  R -.traces.-> L[Langfuse]
  E[eval/ + GitHub Actions] -.NitiBench.-> R
```

| Service | Role | Why separate |
| --- | --- | --- |
| `apps/web` | Chat UI with streaming answer and expandable citations | Static hosting on Vercel |
| `apps/gateway` | Public API: validation, CORS, rate limiting, SSE proxy, request IDs | Keeps the ML service private; Node is where the product/API work lives |
| `services/rag-core` | Retrieval, reranking, generation, citation guard, evaluation | Thai NLP, embeddings and eval tooling are Python-only |

The API contract between services lives in [`docs/api-contract.md`](docs/api-contract.md).

## Evaluation

Measured on the deployed system against **all 3,729 questions of NitiBench-CCL** (`text-embedding-3-large`, `gpt-4o-mini`). Raw numbers: [`docs/eval/suite.json`](docs/eval/suite.json). The live site explains the same results in plain Thai under **ความแม่นยำของระบบ**.

**Headline (production config):** hybrid retrieval + LLM listwise rerank puts the gold section **first for 72.9%** of questions and **in the top 5 for 88.7%**, up from 56.7% / 80.2% without reranking. Answers cite the right sections with **F1 0.70** at about **3.1 s** and **$0.0008** per question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval/retrieval-quality-dark.svg">
  <img alt="Retrieval quality by mode: Hit@5, Recall@5, MRR and nDCG@10" src="docs/eval/retrieval-quality-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval/recall-at-k-dark.svg">
  <img alt="Recall@k for k = 1, 3, 5, 10 by retrieval mode" src="docs/eval/recall-at-k-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval/latency-dark.svg">
  <img alt="Retrieval latency p50 and p95 by mode" src="docs/eval/latency-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval/e2e-citations-dark.svg">
  <img alt="End-to-end citation precision, recall and F1 before and after reranking" src="docs/eval/e2e-citations-light.svg">
</picture>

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

### How the improvement was found (without tuning on the test set)

Ten retrieval configurations were compared on a **dev set from WangchanX-Legal-ThaiCCL-RAG's train split**, with NitiBench-duplicate questions removed. The winner was **committed before NitiBench was run** ([`3be3473`](https://github.com/Jsep09/nitirag-thai-legal-rag/commit/3be3473)) and then evaluated on NitiBench exactly once. All ten configurations, including the ones that made things worse, are in [`docs/eval/EXPERIMENTS.md`](docs/eval/EXPERIMENTS.md).

| Change | Dev Recall@5 | Verdict |
| --- | --- | --- |
| Re-weighting dense/BM25, deeper candidate pool | ±0.02 | No effect |
| Cleaned BM25 tokenizer | +0.002 | No effect (kept) |
| Multi-query expansion | 0.000, +3.1 s | Rejected |
| HyDE | −0.043 | Rejected: invented statute text misleads dense search |
| **LLM listwise rerank** | **+0.104** | **Adopted** |

The gain carried over to the test set (+8.5 Hit@5 on NitiBench vs +10.4 Recall@5 on dev), which is what you expect when the choice wasn't fitted to the test questions.

What the numbers say:
- **Thai lexical search beats embeddings here.** BM25 over PyThaiNLP tokens outscores `text-embedding-3-large` on every metric. Legal questions reuse statutory wording.
- **Reranking fixes ordering, not coverage.** It lifts Hit@1 by 16 points, but it can only reorder the top 20 fused candidates, so Hit@10 moves just 0.869 → 0.900.
- **The bottleneck is now generation.** Retrieval improved far more than end-to-end citation F1 (+0.04), and the answerable rate stayed at 89%: the model still declines or under-cites some questions whose gold section it was given.

Methodology notes:
- Every NitiBench-CCL question has exactly one gold section, so Hit@k equals Recall@k there.
- The end-to-end rows use the same seeded random sample of 100 questions; citation sets are compared exactly against gold, no LLM judge.
- Latency is measured on Railway with 8 concurrent queries; cost uses gpt-4o-mini list prices.

Next experiments: generation-side fixes (prompting the model to answer when a retrieved section clearly applies), a cross-encoder reranker, embedding fine-tuning on WangchanX train, and comparison with the published NitiBench baselines.

## Quickstart (local)

```bash
# 1. Backend stack
cp services/rag-core/.env.example services/rag-core/.env   # add OPENAI_API_KEY here only
echo "INTERNAL_API_TOKEN=$(python -c 'import secrets;print(secrets.token_urlsafe(48))')" > .env
docker compose up -d db
cd services/rag-core && uv sync && uv run python -m rag_core.ingest.run && cd ../..
docker compose up --build rag-core gateway

# 2. Frontend
cd apps/web && cp .env.example .env && npm install && npm run dev
```

## Deployment

- **Vercel**: import `apps/web` as the project root; set `VITE_API_BASE_URL` to the gateway's public URL.
- **Railway**: one project with three services — Postgres (pgvector image), `services/rag-core` (Dockerfile, private only), `apps/gateway` (Dockerfile, public domain). Set `RAG_CORE_URL` on the gateway to rag-core's private address (`http://<service>.railway.internal:<port>`).

## Security

The OpenAI key is set in exactly one place, rag-core's environment on Railway; the private `eval-runner` job only references it (`${{rag-core.OPENAI_API_KEY}}`) and has no public domain. The gateway refuses to start if it sees any `OPENAI_*` variable, the web build fails if a key-like string reaches the bundle, rag-core is private and requires an internal token, and gitleaks blocks secrets in CI and pre-commit. Abuse is capped per IP and globally per day. Full threat model and owner checklist: [`SECURITY.md`](SECURITY.md).

## Data and credits

- NitiBench — Akarajaradwong et al., *NitiBench: Benchmarking LLM Frameworks on Thai Legal Question Answering Capabilities*, EMNLP 2025. Dataset: [`VISAI-AI/nitibench`](https://huggingface.co/datasets/VISAI-AI/nitibench), corpus: [`VISAI-AI/nitibench-statute`](https://huggingface.co/datasets/VISAI-AI/nitibench-statute) (MIT).
- [WangchanX-Legal-ThaiCCL-RAG](https://huggingface.co/datasets/airesearch/WangchanX-Legal-ThaiCCL-RAG) (MIT) — training data for embedding fine-tuning.

## License

MIT
