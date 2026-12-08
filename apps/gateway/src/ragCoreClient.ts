import { z } from "zod";

export const answerSchema = z.object({
  answer: z.string(),
  is_answerable: z.boolean(),
  citations: z.array(z.object({ law: z.string(), section: z.string(), text: z.string() })),
  dropped_citations: z.array(z.string()),
  latency_ms: z.number(),
  model: z.string(),
  standalone_question: z.string().optional(),
  language: z.enum(["th", "en"]).optional(),
});
export type AnswerResponse = z.infer<typeof answerSchema>;

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export class UpstreamError extends Error {
  readonly status = 502;
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "UpstreamError";
  }
}

export interface RagCoreClient {
  health(signal?: AbortSignal): Promise<boolean>;
  answer(question: string, history: HistoryTurn[], signal?: AbortSignal): Promise<AnswerResponse>;
  /** Opens rag-core POST /answer/stream and returns the raw SSE byte stream. Rejects with UpstreamError if it cannot start. */
  answerStream(question: string, history: HistoryTurn[], signal?: AbortSignal): Promise<ReadableStream<Uint8Array>>;
}

export interface RagCoreClientOptions {
  baseUrl: string;
  /** Sent as X-Internal-Token on answer/stream calls. */
  internalToken: string;
  timeoutMs: number;
  healthTimeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export function createRagCoreClient(opts: RagCoreClientOptions): RagCoreClient {
  const doFetch = opts.fetchImpl ?? fetch;
  const healthTimeout = opts.healthTimeoutMs ?? 2000;

  const withTimeout = (ms: number, outer?: AbortSignal) => {
    const signals = [AbortSignal.timeout(ms)];
    if (outer) signals.push(outer);
    return AbortSignal.any(signals);
  };

  return {
    async health(signal) {
      try {
        const res = await doFetch(`${opts.baseUrl}/health`, { signal: withTimeout(healthTimeout, signal) });
        return res.ok;
      } catch {
        return false;
      }
    },

    async answer(question, history, signal) {
      let res: Response;
      try {
        res = await doFetch(`${opts.baseUrl}/answer`, {
          method: "POST",
          headers: { "content-type": "application/json", "x-internal-token": opts.internalToken },
          body: JSON.stringify({ question, history }),
          signal: withTimeout(opts.timeoutMs, signal),
        });
      } catch (err) {
        if (signal?.aborted) throw err; // client went away; caller handles
        throw new UpstreamError("rag-core request failed or timed out", { cause: err });
      }
      if (!res.ok) throw new UpstreamError(`rag-core responded with status ${res.status}`);
      let json: unknown;
      try {
        json = await res.json();
      } catch (err) {
        throw new UpstreamError("rag-core returned invalid JSON", { cause: err });
      }
      const parsed = answerSchema.safeParse(json);
      if (!parsed.success) throw new UpstreamError("rag-core returned an unexpected response shape");
      return parsed.data;
    },

    async answerStream(question, history, signal) {
      let res: Response;
      try {
        res = await doFetch(`${opts.baseUrl}/answer/stream`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            accept: "text/event-stream",
            "x-internal-token": opts.internalToken,
          },
          body: JSON.stringify({ question, history }),
          signal: withTimeout(opts.timeoutMs, signal),
        });
      } catch (err) {
        if (signal?.aborted) throw err;
        throw new UpstreamError("rag-core stream request failed or timed out", { cause: err });
      }
      if (!res.ok || !res.body) {
        void res.body?.cancel().catch(() => undefined);
        throw new UpstreamError(`rag-core stream responded with status ${res.status}`);
      }
      return res.body;
    },
  };
}
