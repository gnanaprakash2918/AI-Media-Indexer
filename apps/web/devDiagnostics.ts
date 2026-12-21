import { createLogger, type Plugin } from "vite";

const colors = { DEBUG: 36, INFO: 32, WARNING: 33, ERROR: 31, CRITICAL: 35 };
type Level = keyof typeof colors;
const levels = Object.keys(colors);
const threshold = levels.indexOf(
  process.env.INDEXER_LOG_LEVEL?.toUpperCase() ?? "INFO",
);
const mode = process.env.INDEXER_LOG_FORMAT ?? "auto";
const color = process.env.INDEXER_LOG_COLOR ?? "auto";
const tty = process.stdout.isTTY;
const structured =
  mode === "json" || (mode === "auto" && !tty && color !== "always");
const useColor =
  !("NO_COLOR" in process.env) &&
  (color === "always" ||
    (tty && color !== "never" && process.env.TERM !== "dumb"));

function write(
  level: Level,
  event: string,
  fields: Record<string, string | number> = {},
) {
  if (levels.indexOf(level) < threshold) return;
  const time = new Date().toISOString();
  if (structured) {
    console.log(
      JSON.stringify({ time, level, service: "web", event, ...fields }),
    );
    return;
  }
  const badge = useColor
    ? "\x1b[" + colors[level] + "m" + level + "\x1b[0m"
    : level;
  console.log(
    time,
    badge,
    "web",
    event,
    Object.entries(fields)
      .map(([k, v]) => k + "=" + v)
      .join(" "),
  );
}

// Vite normally includes the full request URL, query string and error stack.
export const logger = createLogger();
const report = logger.error.bind(logger);
logger.error = (message, options) => {
  if (message.includes("proxy error:")) {
    write("ERROR", "proxy.unavailable");
    return;
  }
  report(message, options);
};

export const diagnostics: Plugin = {
  name: "indexer-dev-diagnostics",
  apply: "serve",
  configureServer(server) {
    server.httpServer?.once("listening", () => write("INFO", "service.ready"));
    server.middlewares.use((request, response, next) => {
      if (
        request.url?.startsWith("/api/") ||
        request.url?.startsWith("/health/")
      ) {
        const start = performance.now();
        response.once("finish", () => {
          const status = response.statusCode;
          const fields: Record<string, string | number> = {
            status,
            elapsed_ms: Math.round(performance.now() - start),
          };
          const id = response.getHeader("x-request-id");
          if (
            typeof id === "string" &&
            /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id)
          )
            fields.request_id = id;
          write(
            status >= 500 ? "ERROR" : status >= 400 ? "WARNING" : "DEBUG",
            "proxy.complete",
            fields,
          );
        });
      }
      next();
    });
  },
};
