import { randomUUID } from "node:crypto";
import cors from "cors";
import express, { type ErrorRequestHandler, type Request, type Response } from "express";
import { rateLimit } from "express-rate-limit";
import helmet from "helmet";
import { pino, type Logger } from "pino";
import { pinoHttp } from "pino-http";
import { z } from "zod";
import type { Config } from "./config.js";
import { createLimits } from "./limits.js";
import { UpstreamError, type RagCoreClient } from "./ragCoreClient.js";

export interface AppDeps {
  config: Config;
  ragCore: RagCoreClient;
  logger?: Logger;
}

const historyTurn = z.object({
  role: z.enum(["user", "assistant"]),
  content: z.string().trim().min(1).max(2000),
});
const chatBody = z.object({
  question: z.string().trim().min(1).max(1000),
  history: z
    .array(historyTurn)
    .max(10)
    .refine((h) => h.reduce((n, t) => n + t.content.length, 0) <= 8000, {
      message: "total history content must be at most 8000 characters",
    })
    .default([]),
});
type ChatInput = z.infer<typeof chatBody>;

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

const reqId = (req: Request): string => String(req.id);

export function createApp({ config, ragCore, logger }: AppDeps) {
  const log = logger ?? pino({ level: config.logLevel });
  const app = express();
  app.disable("x-powered-by");
  app.set("trust proxy", 1); // behind Railway's proxy

  app.use(helmet());
  // Strict CORS allowlist: browser requests from any other Origin are rejected outright.
  // Requests without an Origin header (curl, health checks) are not browser cross-origin calls.
  app.use((req, res, next) => {
    const origin = req.headers.origin;
    if (origin !== undefined && !config.corsOrigins.includes(origin)) {
      res.status(403).json({ error: "Origin not allowed", requestId: reqId(req) });
      return;
    }
    next();
  });
  app.use(cors({ origin: config.corsOrigins }));
  app.use(
    pinoHttp({
      logger: log,
      genReqId: (req, res) => {
        const h = req.headers["x-request-id"];
        const id = (Array.isArray(h) ? h[0] : h) || randomUUID();
        res.setHeader("x-request-id", id);
        return id;
      },
      redact: [
        'req.headers["x-internal-token"]',
        "req.headers.authorization",
        'req.headers["x-api-key"]',
        "req.headers.cookie",
      ],
    }),
  );
  app.use(express.json({ limit: "64kb" }));

  app.get("/health", async (_req, res) => {
    const ok = await ragCore.health();
    res.json({ status: "ok", ragCore: ok ? "ok" : "down" });
  });

  app.use(
    "/api",
    rateLimit({
      windowMs: 60_000,
      limit: config.rateLimitPerMin,
      standardHeaders: "draft-7",
      legacyHeaders: false,
      handler: (req, res) => {
        res.status(429).json({ error: "Too many requests, please try again later.", requestId: reqId(req) });
      },
    }),
  );

  const limits = createLimits({
    dailyPerIp: config.dailyLimitPerIp,
    globalDaily: config.globalDailyLimit,
    maxStreamsPerIp: config.maxConcurrentStreamsPerIp,
  });

  /** Validates the body, then charges the daily caps. Throws HttpError(429) when exceeded. */
  const admit = (req: Request): ChatInput => {
    const input = parseBody(req);
    const denied = limits.admit(req.ip ?? "unknown");
    if (denied) {
      throw new HttpError(
        429,
        denied === "global"
          ? "The public demo has reached its daily limit. Please try again tomorrow."
          : "Daily request limit reached for your address. Please try again tomorrow.",
      );
    }
    return input;
  };

  const parseBody = (req: Request): ChatInput => {
    const r = chatBody.safeParse(req.body);
    if (!r.success) {
      throw new HttpError(400, r.error.issues.map((i) => `${i.path.join(".") || "body"}: ${i.message}`).join("; "));
    }
    return r.data;
  };

  app.post("/api/chat", async (req, res) => {
    const { question, history } = admit(req);
    const ac = new AbortController();
    res.on("close", () => {
      if (!res.writableFinished) ac.abort();
    });
    const result = await ragCore.answer(question, history, ac.signal);
    // TODO(prisma): persist chat history
    res.json(result);
  });

  const sse = (res: Response, event: string, data: unknown) => {
    res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  };

  app.post("/api/chat/stream", async (req, res) => {
    const { question, history } = admit(req);
    const release = limits.openStream(req.ip ?? "unknown");
    if (!release) {
      throw new HttpError(429, "Too many concurrent streams, please wait for one to finish.");
    }
    const ac = new AbortController();
    res.on("close", () => {
      release();
      if (!res.writableFinished) ac.abort();
    });

    let upstream: ReadableStream<Uint8Array>;
    try {
      upstream = await ragCore.answerStream(question, history, ac.signal);
    } catch (err) {
      if (ac.signal.aborted) return;
      req.log.error({ err }, "stream upstream failed to start");
      res.status(200).set({
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache, no-transform",
        "x-accel-buffering": "no",
      });
      sse(res, "error", { message: "Upstream service failed" });
      res.end();
      return;
    }

    res.status(200).set({
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      connection: "keep-alive",
      "x-accel-buffering": "no",
    });
    res.flushHeaders();

    const reader = upstream.getReader();
    try {
      // Pass raw SSE bytes through unchanged, flushing each chunk as it arrives.
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        res.write(value);
      }
      // TODO(prisma): persist chat history (capture the final `result` event)
    } catch (err) {
      if (!ac.signal.aborted) {
        req.log.error({ err }, "stream interrupted");
        sse(res, "error", { message: "Upstream stream interrupted" });
      }
    } finally {
      reader.cancel().catch(() => undefined);
      res.end();
    }
  });

  app.use((req, _res, next) => next(new HttpError(404, `Not found: ${req.method} ${req.path}`)));

  const onError: ErrorRequestHandler = (err: unknown, req, res, next) => {
    if (res.headersSent) return next(err);
    let status = 500;
    let message = "Internal server error";
    if (err instanceof HttpError) {
      status = err.status;
      message = err.message;
    } else if (err instanceof UpstreamError) {
      status = 502;
      message = "Upstream service failed";
    } else if (typeof err === "object" && err !== null && "status" in err && typeof err.status === "number") {
      // body-parser errors (malformed JSON, payload too large)
      const s = err.status;
      if (s >= 400 && s < 500) {
        status = s;
        message = s === 413 ? "Request body too large" : "Invalid request";
      }
    }
    if (status >= 500) req.log.error({ err }, "request failed");
    res.status(status).json({ error: message, requestId: reqId(req) });
  };
  app.use(onError);

  return app;
}
