import { pino } from "pino";
import { createApp } from "./app.js";
import { loadConfig, type Config } from "./config.js";
import { createRagCoreClient } from "./ragCoreClient.js";

let config: Config;
try {
  config = loadConfig();
} catch (err) {
  console.error(`FATAL: ${err instanceof Error ? err.message : "invalid configuration"}`);
  process.exit(1);
}
const logger = pino({
  level: config.logLevel,
  redact: ['req.headers["x-internal-token"]', "req.headers.authorization", "req.headers.cookie"],
});
const ragCore = createRagCoreClient({
  baseUrl: config.ragCoreUrl,
  internalToken: config.internalApiToken,
  timeoutMs: config.requestTimeoutMs,
});
const app = createApp({ config, ragCore, logger });

const server = app.listen(config.port, () => logger.info({ port: config.port }, "gateway listening"));

const shutdown = (signal: string) => {
  logger.info({ signal }, "shutting down");
  server.close((err) => process.exit(err ? 1 : 0));
  server.closeIdleConnections();
  setTimeout(() => process.exit(1), 10_000).unref();
};
process.on("SIGTERM", () => shutdown("SIGTERM"));
process.on("SIGINT", () => shutdown("SIGINT"));
