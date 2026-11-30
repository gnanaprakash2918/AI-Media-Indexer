import type { SpriteCue } from "../types";

/** Format integer milliseconds as HH:MM:SS.mmm (single-clock canonical representation). */
export function formatMsToTimecode(rawMs: number): string {
  const clamped = Math.max(0, Math.round(rawMs));
  const millis = clamped % 1000;
  const totalSec = Math.floor(clamped / 1000);
  const seconds = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const minutes = totalMin % 60;
  const hours = Math.floor(totalMin / 60);
  return (
    `${String(hours).padStart(2, "0")}:` +
    `${String(minutes).padStart(2, "0")}:` +
    `${String(seconds).padStart(2, "0")}.` +
    `${String(millis).padStart(3, "0")}`
  );
}

/**
 * Parse a single timestamp token into milliseconds:
 * - "2000" or "2000ms" -> 2000 ms
 * - "2.5" or "2s" or "2.5s" -> 2500 ms
 * - "00:00:02.500" or "00:02.500" -> 2500 ms
 */
export function parseTimeTokenToMs(raw: string): number | null {
  const token = raw.trim();
  if (!token) return null;

  if (token.includes(":")) {
    const parts = token.split(":");
    if (parts.length < 2 || parts.length > 3) return null;
    const secPart = parts[parts.length - 1];
    const minPart = parts[parts.length - 2];
    const hrPart = parts.length === 3 ? parts[0] : "0";
    const hrs = Number(hrPart);
    const mins = Number(minPart);
    const secs = Number(secPart);
    if (!Number.isFinite(hrs) || !Number.isFinite(mins) || !Number.isFinite(secs)) {
      return null;
    }
    return Math.max(0, Math.round((hrs * 3600 + mins * 60 + secs) * 1000));
  }

  if (token.endsWith("ms")) {
    const val = Number(token.slice(0, -2));
    return Number.isFinite(val) ? Math.max(0, Math.round(val)) : null;
  }

  if (token.endsWith("s")) {
    const val = Number(token.slice(0, -1));
    return Number.isFinite(val) ? Math.max(0, Math.round(val * 1000)) : null;
  }

  const num = Number(token);
  if (!Number.isFinite(num)) return null;
  if (token.includes(".")) {
    return Math.max(0, Math.round(num * 1000));
  }
  return Math.max(0, Math.round(num));
}

export type PageId = "dashboard" | "search" | "ingest" | "faces" | "voices" | "agent" | "settings";

export interface DeepLinkTarget {
  page: PageId | null;
  libraryId: string | null;
  videoId: string | null;
  startMs: number | null;
  endMs: number | null;
  query: string | null;
}

const VALID_PAGES = new Set<PageId>([
  "dashboard",
  "search",
  "ingest",
  "faces",
  "voices",
  "agent",
  "settings",
]);

/** Parse `?page=&lib=<id>&v=<id>&t=<start>-<end>&q=<query>` from a URL search string. */
export function parseDeepLink(search: string): DeepLinkTarget {
  const params = new URLSearchParams(search);
  const rawPage = params.get("page");
  const libraryId = params.get("lib");
  const videoId = params.get("v");
  const query = params.get("q");
  const rawT = params.get("t");

  let startMs: number | null = null;
  let endMs: number | null = null;

  if (rawT) {
    const dashIdx = rawT.indexOf("-");
    if (dashIdx >= 0) {
      startMs = parseTimeTokenToMs(rawT.slice(0, dashIdx));
      endMs = parseTimeTokenToMs(rawT.slice(dashIdx + 1));
    } else {
      startMs = parseTimeTokenToMs(rawT);
      if (startMs !== null) {
        endMs = startMs + 4000;
      }
    }
    if (startMs !== null && endMs !== null && endMs < startMs) {
      endMs = startMs + 1000;
    }
  }

  const page: PageId | null =
    rawPage && VALID_PAGES.has(rawPage as PageId)
      ? (rawPage as PageId)
      : videoId || query
        ? "search"
        : null;

  return { page, libraryId, videoId, startMs, endMs, query };
}

/** Sync deep-link URL query parameters without reloading the page. */
export function buildDeepLinkSearch(target: {
  page?: PageId | null;
  libraryId?: string | null;
  videoId?: string | null;
  startMs?: number | null;
  endMs?: number | null;
  query?: string | null;
}): string {
  const params = new URLSearchParams();
  if (target.page && target.page !== "search") params.set("page", target.page);
  if (target.libraryId) params.set("lib", target.libraryId);
  if (target.videoId) params.set("v", target.videoId);
  if (target.startMs != null && target.endMs != null) {
    params.set("t", `${Math.max(0, Math.round(target.startMs))}-${Math.max(0, Math.round(target.endMs))}`);
  } else if (target.startMs != null) {
    params.set("t", `${Math.max(0, Math.round(target.startMs))}`);
  }
  if (target.query && target.query.trim()) params.set("q", target.query.trim());
  const str = params.toString();
  return str ? `?${str}` : "";
}

/** Parse Stage 0 WebVTT sprite coordinate map into SpriteCue[] entries. */
export function parseSpritesVtt(vttText: string): SpriteCue[] {
  const cues: SpriteCue[] = [];
  const blocks = vttText.replace(/\r\n/g, "\n").split(/\n\n+/);
  for (const block of blocks) {
    const lines = block
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length < 2) continue;
    const timingLine = lines.find((l) => l.includes("-->"));
    const payloadLine = lines.find((l) => l.includes("#xywh="));
    if (!timingLine || !payloadLine) continue;

    const [rawStart, rawEnd] = timingLine.split("-->").map((s) => s.trim());
    const startMs = parseTimeTokenToMs(rawStart);
    const endMs = parseTimeTokenToMs(rawEnd);
    if (startMs === null || endMs === null) continue;

    const [sheet, xywhRaw] = payloadLine.split("#xywh=");
    const coords = (xywhRaw || "").split(",").map((n) => Number(n.trim()));
    if (coords.length !== 4 || coords.some((c) => !Number.isFinite(c))) continue;

    cues.push({
      start_ms: startMs,
      end_ms: endMs,
      sheet: sheet.trim(),
      x: coords[0],
      y: coords[1],
      w: coords[2],
      h: coords[3],
    });
  }
  return cues;
}
