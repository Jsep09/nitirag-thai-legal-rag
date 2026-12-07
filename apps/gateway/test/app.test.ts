import { pino } from "pino";
import request from "supertest";
import { describe, expect, it, vi } from "vitest";
import { createApp } from "../src/app.js";
import type { Config } from "../src/config.js";
import { UpstreamError, type AnswerResponse, type RagCoreClient } from "../src/ragCoreClient.js";

const sample: AnswerResponse = {
  answer: "test answer",
  is_answerable: true,
  citations: [{ law: "ประมวลกฎหมายแพ่งและพาณิชย์", section: "1077", text: "..." }],
  dropped_citations: [],
  latency_ms: 12,
  model: "fake",
};

const defaultEvents = [
  'event: status\ndata: {"stage":"retrieving"}\n\n',
  'event: status\ndata: {"stage":"generating"}\n\n',
  'event: token\ndata: {"delta":"A"}\n\n',
  'event: token\ndata: {"delta":"B"}\n\n',
  'event: token\ndata: {"delta":"C"}\n\n',
  `event: result\ndata: ${JSON.stringify(sample)}\n\n`,
];

function sseStream(chunks: string[], onCancel?: () => void): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  let i = 0;
  return new ReadableStream({
    pull(c) {
      if (i < chunks.length) c.enqueue(enc.encode(chunks[i++]));
      else c.close();
    },
    cancel() {
      onCancel?.();
    },
  });
}

const baseConfig: Config = {
  port: 0,
  ragCoreUrl: "http://fake",
  corsOrigins: ["http://localhost:5173"],
  rateLimitPerMin: 100,
  requestTimeoutMs: 1000,
  logLevel: "silent",
};

function build(overrides: Partial<RagCoreClient> = {}, config: Partial<Config> = {}) {
  const ragCore: RagCoreClient = {
    health: vi.fn(async () => true),
    answer: vi.fn(async () => sample),
    answerStream: vi.fn(async () => sseStream(defaultEvents)),
    ...overrides,
  };
  const app = createApp({ config: { ...baseConfig, ...config }, ragCore, logger: pino({ level: "silent" }) });
  return { app, ragCore };
}

describe("GET /health", () => {
  it("reports ragCore ok", async () => {
    const { app } = build();
    const res = await request(app).get("/health");
    expect(res.status).toBe(200);
    expect(res.body).toEqual({ status: "ok", ragCore: "ok" });
  });
  it("reports ragCore down with 200", async () => {
    const { app } = build({ health: async () => false });
    const res = await request(app).get("/health");
    expect(res.status).toBe(200);
    expect(res.body).toEqual({ status: "ok", ragCore: "down" });
  });
});

describe("POST /api/chat", () => {
  it.each([{}, { question: "" }, { question: "   " }, { question: "a".repeat(1001) }, { question: 5 }])(
    "400 on invalid body %j",
    async (body) => {
      const { app } = build();
      const res = await request(app).post("/api/chat").send(body);
      expect(res.status).toBe(400);
      expect(res.body.error).toBeTypeOf("string");
      expect(res.body.requestId).toBeTypeOf("string");
    },
  );

  it("200 happy path, trims question, echoes request id", async () => {
    const { app, ragCore } = build();
    const res = await request(app).post("/api/chat").set("x-request-id", "rid-1").send({ question: "  hello  " });
    expect(res.status).toBe(200);
    expect(res.body).toEqual(sample);
    expect(res.headers["x-request-id"]).toBe("rid-1");
    expect(ragCore.answer).toHaveBeenCalledWith("hello", expect.anything());
  });

  it("502 when rag-core fails", async () => {
    const { app } = build({
      answer: async () => {
        throw new UpstreamError("boom");
      },
    });
    const res = await request(app).post("/api/chat").send({ question: "q" });
    expect(res.status).toBe(502);
    expect(res.body).toMatchObject({ error: expect.any(String), requestId: expect.any(String) });
  });

  it("400 on malformed JSON", async () => {
    const { app } = build();
    const res = await request(app).post("/api/chat").set("content-type", "application/json").send("{bad");
    expect(res.status).toBe(400);
    expect(res.body.requestId).toBeTypeOf("string");
  });
});

describe("POST /api/chat/stream", () => {
  it("400 on validation before streaming", async () => {
    const { app } = build();
    const res = await request(app).post("/api/chat/stream").send({ question: "" });
    expect(res.status).toBe(400);
  });

  it("forwards upstream events unchanged and in order", async () => {
    const { app, ragCore } = build();
    const res = await request(app).post("/api/chat/stream").send({ question: " q " });
    expect(res.status).toBe(200);
    expect(res.headers["content-type"]).toContain("text/event-stream");
    expect(res.headers["cache-control"]).toContain("no-cache");
    expect(res.headers["x-accel-buffering"]).toBe("no");
    expect(res.text).toBe(defaultEvents.join(""));
    const tokens = [...res.text.matchAll(/event: token\ndata: (.*)\n/g)].map((m) => JSON.parse(m[1]!).delta);
    expect(tokens).toEqual(["A", "B", "C"]);
    expect(res.text.indexOf("event: result")).toBeGreaterThan(res.text.lastIndexOf("event: token"));
    expect(ragCore.answerStream).toHaveBeenCalledWith("q", expect.anything());
  });

  it("emits a single error event if upstream fails before streaming", async () => {
    const { app } = build({
      answerStream: async () => {
        throw new UpstreamError("boom");
      },
    });
    const res = await request(app).post("/api/chat/stream").send({ question: "q" });
    expect(res.status).toBe(200);
    expect(res.text.match(/event: error/g)).toHaveLength(1);
    expect(res.text).not.toContain("event: result");
  });
});

describe("rate limit", () => {
  it("429 after limit exceeded", async () => {
    const { app } = build({}, { rateLimitPerMin: 2 });
    await request(app).post("/api/chat").send({ question: "q" }).expect(200);
    await request(app).post("/api/chat").send({ question: "q" }).expect(200);
    const res = await request(app).post("/api/chat").send({ question: "q" });
    expect(res.status).toBe(429);
    expect(res.body).toMatchObject({ error: expect.any(String), requestId: expect.any(String) });
    // /health is not rate limited
    await request(app).get("/health").expect(200);
  });
});
