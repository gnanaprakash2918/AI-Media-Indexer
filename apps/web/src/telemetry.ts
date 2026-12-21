// Browser diagnostics are local. Never forward URLs, payloads or Error objects.
const palette = {
  DEBUG: ["debug", "#075985"],
  INFO: ["info", "#066448"],
  WARNING: ["warn", "#92400e"],
  ERROR: ["error", "#b91c1c"],
  CRITICAL: ["error", "#831843"],
} as const;
export type Level = keyof typeof palette;
export const levels = Object.keys(palette) as Level[];
const key = "indexer-log-level";
function initialLevel(): Level {
  let value = import.meta.env.VITE_INDEXER_LOG_LEVEL;
  try {
    value = localStorage.getItem(key) ?? value;
  } catch {
    /* Browser preferences can be disabled. */
  }
  return levels.includes(value) ? value : "INFO";
}
let threshold = initialLevel();
export function getLevel() {
  return threshold;
}
export function setLevel(level: string) {
  if (!levels.includes(level as Level)) return;
  threshold = level as Level;
  try {
    localStorage.setItem(key, level);
  } catch {
    /* Keep the setting for this tab. */
  }
}

const areas = new Set([
  "libraries",
  "session",
  "auth",
  "local",
  "uploads",
  "videos",
  "media",
  "search",
  "jobs",
  "events",
  "tracks",
  "agent",
  "exports",
  "privacy",
  "policy",
  "graph",
  "saved-searches",
  "capabilities",
  "stats",
  "masks",
  "review",
  "import",
  "tracking",
  "settings",
  "player",
  "people",
  "video",
  "dashboard",
]);
const events = [
  "web.ready",
  "web.view",
  "web.error",
  "web.rejection",
  "media.failed",
  "stream.open",
  "stream.interrupted",
  "policy.changed",
  "health.online",
  "health.offline",
  "request.start",
  "request.end",
  "request.failed",
  "request.cancelled",
  "request.invalid",
  "preview.open",
  "preview.close",
  "lookup.open",
] as const;
const uuid = /^[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}$/i;
type Fields = {
  path?: string;
  method?: string;
  status?: number;
  elapsed?: number;
  requestId?: string | null;
};
export function log(
  level: Level,
  event: (typeof events)[number],
  fields: Fields = {},
) {
  if (
    !levels.includes(level) ||
    !events.includes(event) ||
    levels.indexOf(level) < levels.indexOf(threshold)
  )
    return;
  const [method, color] = palette[level];
  const data: Record<string, string | number> = {};
  if (fields.path) {
    const area = fields.path.split(/[/?#]/, 2)[1];
    data.area = areas.has(area) ? area : "other";
  }
  if (
    fields.method &&
    ["GET", "POST", "PATCH", "DELETE", "PUT", "HEAD"].includes(fields.method)
  )
    data.method = fields.method;
  if (
    typeof fields.status === "number" &&
    Number.isInteger(fields.status) &&
    fields.status >= 100 &&
    fields.status < 600
  )
    data.status = fields.status;
  if (
    typeof fields.elapsed === "number" &&
    Number.isFinite(fields.elapsed) &&
    fields.elapsed >= 0
  )
    data.elapsed_ms = Math.round(fields.elapsed);
  if (typeof fields.requestId === "string" && uuid.test(fields.requestId))
    data.request_id = fields.requestId;
  console[method](
    "%c" + level + "%c " + new Date().toISOString() + " web " + event,
    "background:" +
      color +
      ";color:white;padding:2px 5px;border-radius:4px;font-weight:bold",
    "color:inherit",
    data,
  );
}

export function startDiagnostics() {
  log("INFO", "web.ready");
  window.addEventListener("error", () => log("CRITICAL", "web.error"));
  window.addEventListener("unhandledrejection", () =>
    log("ERROR", "web.rejection"),
  );
  document.addEventListener(
    "error",
    (e) => {
      if (e.target instanceof HTMLMediaElement) log("WARNING", "media.failed");
    },
    true,
  );
}
