import { pino } from "pino";
import { createApp } from "./app.js";
import { loadConfig } from "./config.js";
import { createRagCoreClient } from "./ragCoreClient.js";

const config = loadConfig();
const logger = pino({ level: config.logLevel, redact: ["req.headers.authorization"] });
const ragCore = createRagCoreClient({ baseUrl: config.ragCoreUrl, timeoutMs: config.requestTimeoutMs });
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
