import { afterEach, expect, it, vi } from "vitest";
import { client, post } from "./client";
afterEach(() => vi.unstubAllGlobals());

function mockStream(...packets: string[]) {
  const encoder = new TextEncoder();
  const fetch = vi.fn(
    async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            for (const packet of packets) {
              for (const byte of encoder.encode(packet))
                controller.enqueue(Uint8Array.of(byte));
            }
            controller.close();
          },
        }),
        { headers: { "content-type": "text/event-stream; charset=utf-8" } },
      ),
  );
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
it("streams preview text across UTF-8 boundaries and finishes with one ranked response", async () => {
  const events: string[] = [];
  const fetch = mockStream(
    'event: captions\r\ndata: {"items":[{"excerpt":"தமிழ்"}]}\r\n\r\n',
    'event: result\ndata: {"state":"complete"}\n\n',
  );
  const api = client("", new AbortController().signal);
  const response = await api<{ state: string }>("/search", {
    ...post({}),
    onCaptions: (items) => events.push(items[0].excerpt),
  });
  expect(events).toEqual(["தமிழ்"]);
  expect(response.state).toBe("complete");
  expect(fetch).toHaveBeenCalledTimes(1);
});
it("rejects incomplete streams, cancellations and server errors", async () => {
  const controller = new AbortController();
  const api = client("", controller.signal);
  const run = () =>
    api("/search", { ...post({}), onCaptions: () => controller.abort() });
  mockStream("event: result\ndata: {");
  await expect(run()).rejects.toMatchObject({ status: 502 });
  mockStream('event: error\ndata: {"status":409}\n\n');
  await expect(run()).rejects.toMatchObject({ status: 409 });
  mockStream(
    'event: captions\ndata: {"items":[]}\n\n',
    "event: result\ndata: {}\n\n",
  );
  await expect(run()).rejects.toMatchObject({ name: "AbortError" });
});
it("accepts a normal JSON response when the server has no streaming capability", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json({ state: "complete" })),
  );
  const api = client("", new AbortController().signal);
  const onCaptions = vi.fn();
  expect(await api("/search", { ...post({}), onCaptions })).toEqual({
    state: "complete",
  });
  expect(onCaptions).not.toHaveBeenCalled();
});

it("publishes provisional matches without treating them as a completed ranking", async () => {
  const api = client("", new AbortController().signal);
  const onRanking = vi.fn();
  const early =
    'event: ranking\ndata: {"items":[],"retrieval":{"items":[1,2]}}\n\n';
  mockStream(
    early,
    'event: result\ndata: {"items":[],"retrieval":{"items":[2,1]}}\n\n',
  );
  const result = await api("/search", { ...post({}), onRanking });
  expect(onRanking).toHaveBeenCalledWith({
    items: [],
    retrieval: { items: [1, 2] },
  });
  expect(result).toEqual({ items: [], retrieval: { items: [2, 1] } });
  mockStream(early, 'event: error\ndata: {"status":409}\n\n');
  await expect(
    api("/search", { ...post({}), onRanking }),
  ).rejects.toMatchObject({ status: 409 });
});

it("delivers validated search progress in order before the result", async () => {
  mockStream(
    'event: progress\ndata: {"stage":"subtitles","elapsed_ms":2,"raw":"ignored"}\n\n',
    'event: progress\ndata: {"stage":"invalid","elapsed_ms":-1}\n\n',
    'event: progress\ndata: {"stage":"fusion","elapsed_ms":150}\n\n',
    'event: result\ndata: {"items":[]}\n\n',
  );
  const api = client("", new AbortController().signal);
  const onProgress = vi.fn();
  expect(await api("/search", { ...post({}), onProgress })).toEqual({
    items: [],
  });
  expect(onProgress.mock.calls).toEqual([
    [{ stage: "subtitles", elapsed_ms: 2 }],
    [{ stage: "fusion", elapsed_ms: 150 }],
  ]);
});
