import { expect, type Response } from "@playwright/test";

// Check the same response observed by the browser, including provisional
// events. Do not run the query a second time to get JSON.
export async function searchResponse(response: Response) {
  expect(response.status()).toBe(200);
  await response.finished();
  const content = response.headers()["content-type"] ?? "";
  if (content.includes("application/json")) return response.json();
  expect(content).toContain("text/event-stream");
  const results = (await response.text())
    .split(/\r?\n\r?\n/)
    .filter((packet) => packet.startsWith("event: result"));
  expect(results).toHaveLength(1);
  return JSON.parse(results[0].split("\ndata: ")[1]);
}
