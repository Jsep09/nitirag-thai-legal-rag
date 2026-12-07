import { z } from "zod";

const schema = z.object({
  PORT: z.coerce.number().int().positive().default(8080),
  RAG_CORE_URL: z.string().url(),
  CORS_ORIGIN: z.string().default(""),
  RATE_LIMIT_PER_MIN: z.coerce.number().int().positive().default(20),
  REQUEST_TIMEOUT_MS: z.coerce.number().int().positive().default(60000),
  LOG_LEVEL: z.string().default("info"),
});

export type Config = {
  port: number;
  ragCoreUrl: string;
  corsOrigins: string[];
  rateLimitPerMin: number;
  requestTimeoutMs: number;
  logLevel: string;
};

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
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
  };
}
