export type Mode = 'dense' | 'bm25' | 'hybrid' | 'hybrid_rerank';
export interface RetrievalRow {
  mode: Mode;
  n: number;
  metrics: Record<string, number>;
  latency_ms: { p50: number; p95: number };
}
export interface Suite {
  dataset: string;
  timestamp: string;
  embedding_model: string;
  retrieval: RetrievalRow[];
  e2e?: {
    mode: string;
    n: number;
    metrics: Record<string, number>;
    latency_ms: { p50: number; p95: number };
    cost_usd_per_query?: number;
    model?: string;
  };
}
