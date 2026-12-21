import { afterEach, expect, test, vi } from "vitest";
import { client, post } from "./api/client";
import { log, setLevel, getLevel } from "./telemetry";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  setLevel("INFO");
});

test("filter by severity and never print arbitrary input", () => {
  const info = vi.spyOn(console, "info").mockImplementation(() => {});
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  setLevel("WARNING");
  setLevel("unknown");
  expect(getLevel()).toBe("WARNING");
  log("INFO", "web.view");
  log("WARNING", "request.failed", {
    requestId: "private",
    method: "private",
    path: "/private/secret?page=private",
    status: 422,
  });
  expect(info).not.toHaveBeenCalled();
  expect(warn).toHaveBeenCalledTimes(1);
  expect(warn.mock.calls[0][0]).toContain("%cWARNING");
  expect(JSON.stringify(warn.mock.calls)).not.toMatch(/private|secret/);
});

test("correlate a server ID without request or response contents", async () => {
  setLevel("DEBUG");
  const info = vi.spyOn(console, "info").mockImplementation(() => {});
  const debug = vi.spyOn(console, "debug").mockImplementation(() => {});
  const id = crypto.randomUUID();
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(
      new Response('{"caption":"private"}', {
        headers: { "X-Request-ID": id },
      }),
    ),
  );
  const api = client(
    "/libraries/private",
    new AbortController().signal,
    "private",
  );
  await api("/search?caption=private", post({ query: "private" }));
  expect(debug).toHaveBeenCalledOnce();
  expect(info.mock.calls[0][3]).toMatchObject({
    method: "POST",
    area: "search",
    request_id: id,
    status: 200,
  });
  expect(JSON.stringify([info.mock.calls, debug.mock.calls])).not.toContain(
    "private",
  );
});

test("failed calls surface safe status codes and rethrow errors to the view", async () => {
  const error = vi.spyOn(console, "error").mockImplementation(() => {});
  const api = client("", new AbortController().signal);
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(new Response("private", { status: 503 }))
      .mockRejectedValueOnce(new Error("private")),
  );
  await expect(api("/videos/private")).rejects.toMatchObject({ status: 503 });
  await expect(api("/videos/private")).rejects.toThrow("private");
  expect(error).toHaveBeenCalledTimes(2);
  expect(error.mock.calls[0][3]).toMatchObject({ area: "videos", status: 503 });
  expect(JSON.stringify(error.mock.calls)).not.toContain("private");
});
