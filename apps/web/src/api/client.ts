import { log } from "../telemetry";
import type { components } from "./generated";
export type Session = components["schemas"]["Session"];
export type Library = components["schemas"]["Library"];
export interface CaptionPreview {
  id: string;
  title: string;
  video_id: string;
  start_ms: number;
  end_ms: number;
  excerpt: string;
}
export interface SearchStep {
  stage: string;
  elapsed_ms: number;
}
type Options<T = unknown> = RequestInit & {
  onCaptions?: (items: CaptionPreview[]) => void;
  onProgress?: (step: SearchStep) => void;
  onRanking?: (response: T) => void;
};
export type Client = <T>(path: string, options?: Options<T>) => Promise<T>;
export class RequestError extends Error {
  constructor(
    public status: number,
    public groupingIssue?: string | null,
    public beforeSearch = false,
  ) {
    super(
      (
        {
          401: "Sign in again",
          404: "This item is unavailable",
          409: "This version changed. Refresh to continue.",
          422: "Check your input",
        } as Record<number, string>
      )[status] ?? "The service could not finish this request",
    );
  }
}
// The search API emits one JSON data line per event. An older server
// can still return a complete JSON document to the same POST.
async function searchEvents<T>(
  response: Response,
  signal: AbortSignal,
  onCaptions: Options["onCaptions"],
  onProgress: Options["onProgress"],
  onRanking: Options<T>["onRanking"],
) {
  if (!response.body) throw new RequestError(502);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let final: unknown;
  try {
    while (true) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      pending += decoder.decode(value, { stream: !done });
      let separator;
      while ((separator = /\r?\n\r?\n/.exec(pending)) !== null) {
        const packet = pending.slice(0, separator.index);
        pending = pending.slice(separator.index + separator[0].length);
        const event = /^event: *(\w+)/m.exec(packet)?.[1];
        const line = /^data: *(.*)$/m.exec(packet)?.[1];
        if (!event || !line) continue;
        const data = JSON.parse(line);
        if (event === "error") throw new RequestError(data.status);
        if (final !== undefined) throw new RequestError(502);
        if (event === "result") final = data;
        if (
          event === "ranking" &&
          Array.isArray(data?.items) &&
          Array.isArray(data?.retrieval?.items)
        )
          onRanking?.(data);
        if (
          event === "progress" &&
          typeof data?.stage === "string" &&
          Number.isSafeInteger(data.elapsed_ms) &&
          data.elapsed_ms >= 0
        )
          onProgress?.({ stage: data.stage, elapsed_ms: data.elapsed_ms });
        if (event === "captions" && Array.isArray(data.items))
          onCaptions?.(data.items.slice(0, 3));
      }
      if (done) {
        if (final === undefined || pending.trim()) throw new RequestError(502);
        return final;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
export function client(
  prefix: string,
  signal: AbortSignal,
  csrf?: string,
): Client {
  return async <T>(
    path: string,
    { onCaptions, onProgress, onRanking, ...options }: Options<T> = {},
  ) => {
    const headers = new Headers(options.headers);
    headers.set("X-Indexer", "1");
    const streaming = onCaptions || onProgress || onRanking;
    if (streaming) headers.set("Accept", "text/event-stream");
    if (csrf) headers.set("X-CSRF", csrf);
    if (typeof options.body === "string")
      headers.set("Content-Type", "application/json");
    const cancellation = options.signal
      ? AbortSignal.any([options.signal, signal])
      : signal;
    const method = options.method ?? "GET";
    const start = performance.now();
    let response: Response | undefined;
    log("DEBUG", "request.start", { path, method });
    try {
      response = await fetch("/api/v1" + prefix + path, {
        ...options,
        headers,
        cache: "no-store",
        signal: cancellation,
      });
      cancellation.throwIfAborted();
      if (!response.ok)
        throw new RequestError(
          response.status,
          response.headers.get("X-Grouping-Issue"),
          path === "/search" && !!streaming,
        );
      const value =
        response.status === 204
          ? undefined
          : streaming &&
              response.headers
                .get("Content-Type")
                ?.startsWith("text/event-stream")
            ? await searchEvents(
                response,
                cancellation,
                onCaptions,
                onProgress,
                onRanking,
              )
            : await response.json();
      cancellation.throwIfAborted();
      log(method === "GET" ? "DEBUG" : "INFO", "request.end", {
        path,
        method,
        status: response.status,
        elapsed: performance.now() - start,
        requestId: response.headers.get("X-Request-ID"),
      });
      return value as T;
    } catch (error) {
      const aborted = cancellation.aborted;
      const status =
        error instanceof RequestError ? error.status : response?.status;
      const signedOut =
        path === "/session" && method === "GET" && response?.status === 401;
      log(
        aborted || signedOut
          ? "DEBUG"
          : status && status >= 400 && status < 500
            ? "WARNING"
            : "ERROR",
        aborted
          ? "request.cancelled"
          : response?.ok && !(error instanceof RequestError)
            ? "request.invalid"
            : "request.failed",
        {
          path,
          method,
          status,
          elapsed: performance.now() - start,
          requestId: response?.headers.get("X-Request-ID"),
        },
      );
      throw error;
    }
  };
}
export function post(value: unknown, key: string = crypto.randomUUID()) {
  return {
    method: "POST",
    headers: { "Idempotency-Key": key },
    body: JSON.stringify(value),
  };
}
