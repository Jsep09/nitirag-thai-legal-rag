import { pino } from "pino";
import request from "supertest";
import { describe, expect, it, vi } from "vitest";
import { createApp } from "../src/app.js";
import type { Config } from "../src/config.js";
import { loadConfig } from "../src/config.js";
import { createRagCoreClient, UpstreamError, type AnswerResponse, type RagCoreClient } from "../src/ragCoreClient.js";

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
  internalApiToken: "t".repeat(32),
  dailyLimitPerIp: 1000,
  globalDailyLimit: 10000,
  maxConcurrentStreamsPerIp: 2,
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
    expect(ragCore.answer).toHaveBeenCalledWith("hello", [], expect.anything());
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
    expect(ragCore.answerStream).toHaveBeenCalledWith("q", [], expect.anything());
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

describe("daily caps", () => {
  it("429 after per-IP daily limit", async () => {
    const { app } = build({}, { dailyLimitPerIp: 2 });
    await request(app).post("/api/chat").send({ question: "q" }).expect(200);
    await request(app).post("/api/chat/stream").send({ question: "q" }).expect(200);
    const res = await request(app).post("/api/chat").send({ question: "q" });
    expect(res.status).toBe(429);
    expect(res.body).toMatchObject({ error: expect.any(String), requestId: expect.any(String) });
  });
  it("429 after global daily limit", async () => {
    const { app } = build({}, { globalDailyLimit: 1 });
    await request(app).post("/api/chat").send({ question: "q" }).expect(200);
    const res = await request(app).post("/api/chat").send({ question: "q" });
    expect(res.status).toBe(429);
    expect(res.body.error).toMatch(/daily limit/);
  });
  it("invalid bodies do not consume the caps", async () => {
    const { app } = build({}, { globalDailyLimit: 1 });
    await request(app).post("/api/chat").send({ question: "" }).expect(400);
    await request(app).post("/api/chat").send({ question: "q" }).expect(200);
  });
});

describe("concurrent stream cap", () => {
  it("429 when an IP exceeds max concurrent streams, and frees slots afterwards", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const hang = async () => {
      const enc = new TextEncoder();
      return new ReadableStream<Uint8Array>({
        async pull(c) {
          await gate;
          c.enqueue(enc.encode("event: status\ndata: {}\n\n"));
          c.close();
        },
      });
    };
    const { app } = build({ answerStream: hang }, { maxConcurrentStreamsPerIp: 2 });
    const server = app.listen(0);
    try {
      const agent = request(server);
      const open = () => agent.post("/api/chat/stream").send({ question: "q" }).then((r) => r);
      const p1 = open();
      const p2 = open();
      await new Promise((r) => setTimeout(r, 150));
      const third = await agent.post("/api/chat/stream").send({ question: "q" });
      expect(third.status).toBe(429);
      release();
      expect((await p1).status).toBe(200);
      expect((await p2).status).toBe(200);
      const fourth = await agent.post("/api/chat/stream").send({ question: "q" });
      expect(fourth.status).toBe(200);
    } finally {
      release();
      server.close();
    }
  });
});

describe("CORS", () => {
  it("allows listed origin", async () => {
    const { app } = build();
    const res = await request(app).get("/health").set("Origin", "http://localhost:5173");
    expect(res.status).toBe(200);
    expect(res.headers["access-control-allow-origin"]).toBe("http://localhost:5173");
  });
  it("rejects unknown origin", async () => {
    const { app } = build();
    const res = await request(app).post("/api/chat").set("Origin", "https://evil.example").send({ question: "q" });
    expect(res.status).toBe(403);
    expect(res.headers["access-control-allow-origin"]).toBeUndefined();
  });
  it("rejects every origin when allowlist is empty (never *)", async () => {
    const { app } = build({}, { corsOrigins: [] });
    const res = await request(app).get("/health").set("Origin", "http://localhost:5173");
    expect(res.status).toBe(403);
  });
});

describe("security headers", () => {
  it("sets helmet headers and hides x-powered-by", async () => {
    const { app } = build();
    const res = await request(app).get("/health");
    expect(res.headers["x-powered-by"]).toBeUndefined();
    expect(res.headers["x-content-type-options"]).toBe("nosniff");
    expect(res.headers["content-security-policy"]).toBeDefined();
  });
});

describe("config", () => {
  const ok = { RAG_CORE_URL: "http://x", INTERNAL_API_TOKEN: "t".repeat(32) };
  it("loads with required vars", () => {
    expect(loadConfig(ok).internalApiToken).toBe("t".repeat(32));
  });
  it("fails without a long enough INTERNAL_API_TOKEN", () => {
    expect(() => loadConfig({ RAG_CORE_URL: "http://x" })).toThrow(/INTERNAL_API_TOKEN/);
    expect(() => loadConfig({ ...ok, INTERNAL_API_TOKEN: "short" })).toThrow(/INTERNAL_API_TOKEN/);
  });
  it("fails on any OPENAI_* env var without echoing its value", () => {
    for (const name of ["OPENAI_API_KEY", "OPENAI_BASE_URL", "openai_key"]) {
      let msg = "";
      try {
        loadConfig({ ...ok, [name]: "sk-supersecretvalue" });
      } catch (e) {
        msg = (e as Error).message;
      }
      expect(msg).toContain(name);
      expect(msg).not.toContain("sk-supersecretvalue");
    }
  });
});

describe("rag-core client", () => {
  const mk = (fetchImpl: typeof fetch) =>
    createRagCoreClient({ baseUrl: "http://core", internalToken: "tok-".repeat(10), timeoutMs: 1000, fetchImpl });

  it("sends X-Internal-Token on answer and stream", async () => {
    const calls: Headers[] = [];
    const fetchImpl = (async (url: string, init: RequestInit) => {
      calls.push(new Headers(init.headers));
      return String(url).endsWith("/stream")
        ? new Response(sseStream(defaultEvents))
        : new Response(JSON.stringify(sample), { headers: { "content-type": "application/json" } });
    }) as unknown as typeof fetch;
    const c = mk(fetchImpl);
    await c.answer("q", []);
    await c.answerStream("q", []);
    expect(calls).toHaveLength(2);
    for (const h of calls) expect(h.get("x-internal-token")).toBe("tok-".repeat(10));
  });

  it("does not leak upstream error bodies to clients", async () => {
    const leak = "sk-LEAKED-upstream-secret invalid_api_key";
    const fetchImpl = (async () => new Response(leak, { status: 500 })) as unknown as typeof fetch;
    const ragCore = mk(fetchImpl);
    const app = createApp({ config: baseConfig, ragCore, logger: pino({ level: "silent" }) });
    const r1 = await request(app).post("/api/chat").send({ question: "q" });
    expect(r1.status).toBe(502);
    expect(r1.text).not.toContain("sk-");
    expect(r1.text).not.toContain("invalid_api_key");
    const r2 = await request(app).post("/api/chat/stream").send({ question: "q" });
    expect(r2.text).not.toContain("sk-");
    expect(r2.text).not.toContain("invalid_api_key");
  });
});

describe("limits UTC-day reset", () => {
  it("resets counters at the UTC day boundary", async () => {
    const { createLimits } = await import("../src/limits.js");
    let t = Date.UTC(2026, 0, 1, 23, 59, 0);
    const l = createLimits({ dailyPerIp: 1, globalDaily: 5, maxStreamsPerIp: 1, now: () => t });
    expect(l.admit("a")).toBeNull();
    expect(l.admit("a")).toBe("ip");
    t = Date.UTC(2026, 0, 2, 0, 0, 1);
    expect(l.admit("a")).toBeNull();
  });
});

describe("conversation history", () => {
  const turn = (role: string, content: string) => ({ role, content });
  const history = [turn("user", "บริษัทจำกัดต้องมีผู้ก่อตั้งกี่คน"), turn("assistant", "อย่างน้อย 3 คน")];

  it("forwards history to rag-core on /api/chat and /api/chat/stream", async () => {
    const { app, ragCore } = build();
    const a = await request(app).post("/api/chat").send({ question: "แล้วห้างหุ้นส่วนล่ะ", history });
    expect(a.status).toBe(200);
    expect(ragCore.answer).toHaveBeenCalledWith("แล้วห้างหุ้นส่วนล่ะ", history, expect.anything());
    const b = await request(app).post("/api/chat/stream").send({ question: "q", history }).buffer(true);
    expect(b.status).toBe(200);
    expect(ragCore.answerStream).toHaveBeenCalledWith("q", history, expect.anything());
  });

  it("accepts a missing history", async () => {
    const { app } = build();
    const res = await request(app).post("/api/chat").send({ question: "q" });
    expect(res.status).toBe(200);
  });

  it.each(["/api/chat", "/api/chat/stream"])("rejects invalid history on %s with 400", async (path) => {
    const { app, ragCore } = build();
    const eleven = Array.from({ length: 11 }, (_, i) => turn(i % 2 ? "assistant" : "user", "x"));
    const big = Array.from({ length: 5 }, (_, i) => turn(i % 2 ? "assistant" : "user", "ก".repeat(1700)));
    for (const h of [eleven, big, [turn("system", "x")], [turn("user", "   ")], [turn("user", "ก".repeat(2001))]]) {
      const res = await request(app).post(path).send({ question: "q", history: h });
      expect(res.status).toBe(400);
      expect(res.body).toEqual({ error: expect.any(String), requestId: expect.any(String) });
    }
    expect(ragCore.answer).not.toHaveBeenCalled();
    expect(ragCore.answerStream).not.toHaveBeenCalled();
  });

  it("accepts a maximal Thai history within the body limit and counts one daily request", async () => {
    const { app } = build({}, { dailyLimitPerIp: 2 });
    const max = Array.from({ length: 4 }, (_, i) => turn(i % 2 ? "assistant" : "user", "ก".repeat(2000)));
    expect((await request(app).post("/api/chat").send({ question: "q", history: max })).status).toBe(200);
    expect((await request(app).post("/api/chat").send({ question: "q", history: max })).status).toBe(200);
    expect((await request(app).post("/api/chat").send({ question: "q", history: max })).status).toBe(429);
  });
});
