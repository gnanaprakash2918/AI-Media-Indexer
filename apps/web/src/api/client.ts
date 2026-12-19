import type { components } from "./generated";
export type Session = components["schemas"]["Session"];
export type Library = components["schemas"]["Library"];
export type Client = <T>(path: string, options?: RequestInit) => Promise<T>;
export class RequestError extends Error {
  constructor(public status: number) {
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
export function client(
  prefix: string,
  signal: AbortSignal,
  csrf?: string,
): Client {
  return async <T>(path: string, options: RequestInit = {}) => {
    const headers = new Headers(options.headers);
    headers.set("X-Indexer", "1");
    if (csrf) headers.set("X-CSRF", csrf);
    if (typeof options.body === "string")
      headers.set("Content-Type", "application/json");
    const response = await fetch("/api/v1" + prefix + path, {
      ...options,
      headers,
      cache: "no-store",
      signal: options.signal
        ? AbortSignal.any([options.signal, signal])
        : signal,
    });
    signal.throwIfAborted();
    if (!response.ok) throw new RequestError(response.status);
    const value = response.status === 204 ? undefined : await response.json();
    signal.throwIfAborted();
    return value as T;
  };
}
export function post(value: unknown, key = crypto.randomUUID()) {
  return {
    method: "POST",
    headers: { "Idempotency-Key": key },
    body: JSON.stringify(value),
  };
}
