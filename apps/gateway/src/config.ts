import { z } from "zod";

const schema = z.object({
  PORT: z.coerce.number().int().positive().default(8080),
  RAG_CORE_URL: z.string().url(),
  CORS_ORIGIN: z.string().default(""),
  RATE_LIMIT_PER_MIN: z.coerce.number().int().positive().default(20),
  REQUEST_TIMEOUT_MS: z.coerce.number().int().positive().default(60000),
  LOG_LEVEL: z.string().default("info"),
  // Shared secret sent to rag-core as X-Internal-Token. NOT the OpenAI key.
  INTERNAL_API_TOKEN: z.string().min(32, "must be at least 32 characters"),
  DAILY_LIMIT_PER_IP: z.coerce.number().int().positive().default(50),
  GLOBAL_DAILY_LIMIT: z.coerce.number().int().positive().default(1000),
  MAX_CONCURRENT_STREAMS_PER_IP: z.coerce.number().int().positive().default(2),
});

export type Config = {
  port: number;
  ragCoreUrl: string;
  corsOrigins: string[];
  rateLimitPerMin: number;
  requestTimeoutMs: number;
  logLevel: string;
  internalApiToken: string;
  dailyLimitPerIp: number;
  globalDailyLimit: number;
  maxConcurrentStreamsPerIp: number;
};

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  // The OpenAI key lives ONLY in rag-core. Refuse to run if one was pasted here by mistake.
  // Only variable NAMES are reported, never values.
  const forbidden = Object.keys(env).filter((k) => /^OPENAI_/i.test(k));
  if (forbidden.length) {
    throw new Error(
      `Forbidden environment variable(s) present: ${forbidden.join(", ")}. ` +
        "The gateway must never hold OpenAI credentials; set them only on the rag-core service.",
    );
  }
  const r = schema.safeParse(env);
  if (!r.success) {
    const msg = r.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ");
    throw new Error(`Invalid environment: ${msg}`);
  }
  const e = r.data;
  return {
    port: e.PORT,
    ragCoreUrl: e.RAG_CORE_URL.replace(/\/+$/, ""),
    corsOrigins: e.CORS_ORIGIN.split(",").map((s) => s.trim()).filter(Boolean),
    rateLimitPerMin: e.RATE_LIMIT_PER_MIN,
    requestTimeoutMs: e.REQUEST_TIMEOUT_MS,
    logLevel: e.LOG_LEVEL,
    internalApiToken: e.INTERNAL_API_TOKEN,
    dailyLimitPerIp: e.DAILY_LIMIT_PER_IP,
    globalDailyLimit: e.GLOBAL_DAILY_LIMIT,
    maxConcurrentStreamsPerIp: e.MAX_CONCURRENT_STREAMS_PER_IP,
  };
}
