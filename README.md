# NitiRAG — Thai Legal RAG, evaluated on NitiBench

Question answering over Thai corporate & commercial law that **cites the exact statute section** for every claim, and is **measured against a published, expert-annotated benchmark** instead of hand-picked demo questions.

- Benchmark: [NitiBench](https://arxiv.org/abs/2502.10868) (VISTEC / VISAI, EMNLP 2025) — CCL split, 35 Thai legislations, 5,127 sections
- Retrieval: section-based chunking → dense (pgvector) + BM25 with Thai word segmentation (PyThaiNLP) → Reciprocal Rank Fusion (pluggable cross-encoder reranker, off by default)
- Generation: multi-turn chat (follow-ups are condensed into standalone questions), JSON-structured answers with section citations, a citation guard that drops sections that were never retrieved, and token streaming to the UI
- Evaluation: Hit@k, Recall@k, MRR, nDCG, citation P/R/F1, latency and cost on the full benchmark — **Hit@5 0.80, citation F1 0.66** ([results](#evaluation))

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

Measured on the deployed system against **all 3,729 questions of NitiBench-CCL** (2026-12-08, `text-embedding-3-large`, `gpt-4o-mini`). Reproduce with `python -m eval.run_suite`; raw numbers in [`docs/eval/suite.json`](docs/eval/suite.json). The live site has the same results explained in plain Thai under **ความแม่นยำของระบบ**.

**Headline:** hybrid retrieval finds the gold section in the top 5 for **80.2%** of questions (top 10: 86.9%), and generated answers cite the right sections with **F1 0.66** at about **3 s** and **$0.0003** per question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/eval/retrieval-quality-dark.svg">
  <img alt="Retrieval quality by mode: Hit@5, Recall@5, MRR and nDCG@10 for dense, BM25 and hybrid" src="docs/eval/retrieval-quality-light.svg">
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
  <img alt="End-to-end citation precision, recall and F1" src="docs/eval/e2e-citations-light.svg">
</picture>

| Mode | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.466 | 0.707 | 0.707 | 0.786 | 0.568 | 0.621 | 268 | 365 |
| BM25 (PyThaiNLP) | 0.555 | 0.752 | 0.752 | 0.807 | 0.640 | 0.681 | 388 | 978 |
| Hybrid (RRF) | 0.567 | 0.802 | 0.802 | 0.869 | 0.667 | 0.716 | 488 | 998 |

| End-to-end (n=100) | Citation P | Citation R | Citation F1 | Answerable | Dropped citations | p50 s | p95 s | Cost / query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid (RRF) + gpt-4o-mini | 0.653 | 0.670 | 0.658 | 89% | 3% | 2.9 | 5.4 | $0.0003 |

What the numbers say:
- **Thai lexical search beats embeddings here.** BM25 over PyThaiNLP tokens outscores `text-embedding-3-large` on every metric (Hit@1 0.555 vs 0.466). Legal questions reuse statutory wording, which exact-term matching rewards.
- **Hybrid wins overall.** Reciprocal Rank Fusion of both adds +5.0 points Hit@5 over BM25 and +9.5 over dense, at a cost of +100 ms median latency vs BM25 (+220 ms vs dense).
- **Answers are grounded but not yet complete.** Citation F1 0.66 is bounded by retrieval: when the gold section isn't retrieved (~20% at k=5), the model correctly says it can't answer (11% unanswerable) instead of inventing a section. Only 3% of answers needed the citation guard to drop a section that wasn't retrieved.

Methodology notes:
- Every NitiBench-CCL question here has exactly one gold section, so Hit@k equals Recall@k.
- Retrieval metrics cover the full split; the end-to-end row is a seeded random sample of 100 questions (citation sets compared exactly against gold, no LLM judge).
- Latency is measured on Railway with 8 concurrent queries; cost uses gpt-4o-mini list prices.
- `eval-gate.yml` can re-run a retrieval eval on PRs and fail below `eval/thresholds.json`.

Next experiments (not run yet): cross-encoder reranking, embedding fine-tuning on WangchanX-Legal-ThaiCCL-RAG, an LLM-judge faithfulness score validated against human ratings, and comparison with the published NitiBench baselines.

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
