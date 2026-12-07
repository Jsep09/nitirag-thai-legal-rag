# NitiRAG — Thai Legal RAG, evaluated on NitiBench

Question answering over Thai corporate & commercial law that **cites the exact statute section** for every claim, and is **measured against a published, expert-annotated benchmark** instead of hand-picked demo questions.

- Benchmark: [NitiBench](https://arxiv.org/abs/2502.10868) (VISTEC / VISAI, EMNLP 2025) — CCL split, 35 Thai legislations, 5,127 sections
- Retrieval: section-based chunking → dense (pgvector) + BM25 with Thai word segmentation (PyThaiNLP) → Reciprocal Rank Fusion → cross-encoder rerank
- Generation: JSON-structured answers with section citations, a citation guard that drops sections that were never retrieved, and token streaming to the UI
- Evaluation: Hit@k, Recall@k (multi-label), MRR, nDCG, Citation F1, faithfulness, latency and cost — gated in CI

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

All numbers are produced by `services/rag-core/eval` on the NitiBench-CCL test split. **No results yet** — the table is filled in as each ablation runs.

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@10 | Citation F1 | Faithfulness | p95 latency | Cost / query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive line chunking, dense | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Section chunking, dense | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Section chunking, BM25 (PyThaiNLP) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid + rerank | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid + rerank, fine-tuned BGE-M3 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Published baselines from the NitiBench paper will be listed alongside for comparison.

Methodology notes:
- Retrieval metrics use the benchmark's multi-label gold sections.
- LLM-as-judge scores (faithfulness) will be spot-checked against human ratings on a 50-item sample and the agreement reported.
- `eval-gate.yml` re-runs a retrieval eval on PRs touching `services/rag-core` and fails if metrics drop below `eval/thresholds.json`.

## Quickstart (local)

```bash
# 1. Backend stack
cp services/rag-core/.env.example services/rag-core/.env   # add OPENAI_API_KEY here only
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

- `OPENAI_API_KEY` lives only in rag-core's environment. `VITE_*` variables are bundled into public JavaScript, so the web app never holds secrets.
- The gateway rate-limits per IP; also set a monthly usage limit in the OpenAI dashboard for the public demo.
- rag-core is not exposed to the internet.

## Data and credits

- NitiBench — Akarajaradwong et al., *NitiBench: Benchmarking LLM Frameworks on Thai Legal Question Answering Capabilities*, EMNLP 2025. Dataset: [`VISAI-AI/nitibench`](https://huggingface.co/datasets/VISAI-AI/nitibench), corpus: [`VISAI-AI/nitibench-statute`](https://huggingface.co/datasets/VISAI-AI/nitibench-statute) (MIT).
- [WangchanX-Legal-ThaiCCL-RAG](https://huggingface.co/datasets/airesearch/WangchanX-Legal-ThaiCCL-RAG) (MIT) — training data for embedding fine-tuning.

## License

MIT
