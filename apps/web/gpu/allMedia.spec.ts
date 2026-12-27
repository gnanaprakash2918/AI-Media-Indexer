import { test, expect } from "@playwright/test";
import path from "node:path";
import { enter } from "../e2e/studio";

test("All media completes cold and warm searches on a stable generated catalog", async ({
  page,
}) => {
  test.skip(process.env.INDEXER_ISOLATED_MODEL_TEST !== "1", "Needs an empty fixture database");
  test.setTimeout(720000);
  await enter(page);
  const library = await page.getByLabel("Library", { exact: true }).inputValue();
  const catalog = async () => {
    const res = await page.request.get("/api/v1/libraries/" + library + "/videos");
    expect(res.ok()).toBeTruthy();
    return res.json();
  };
  expect((await catalog()).items).toHaveLength(0);
  const fixture = path.resolve("../../.local/fixtures");
  for (let i = 0; i < 2; i++) {
    await page.goto("/ingest");
    await page.getByLabel("Media file").setInputFiles(path.join(fixture, "lantern.mp4"));
    await page.getByLabel("Subtitle file").setInputFiles(path.join(fixture, "lantern.srt"));
    await page.getByRole("button", { name: "Start upload" }).click();
    await page.getByRole("button", { name: "Approve and index" }).click();
    await expect.poll(async () => (await catalog()).items.length, {
      timeout: 200000,
      intervals: [500, 1000, 2000],
    }).toBe(i + 1);
  }
  const frozen = await catalog();
  expect(frozen.items.every((item: {frame_count: number}) => item.frame_count > 0)).toBe(true);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const query = "private-probe-term-774";
  await page.getByRole("textbox", { name: /Search subtitles/ }).fill(query);
  for (const run of ["cold", "warm"]) {
    const start = Date.now();
    const received = page.waitForResponse(
      (r) => r.url().endsWith("/search") && r.request().method() === "POST",
      { timeout: 145000 },
    );
    await page.getByRole("button", {name: "Find moments"}).click();
    const response = await received;
    expect(response.request().postDataJSON().filters).toMatchObject({video_ids: [], channels: []});
    expect(response.headers()["content-type"]).toContain("text/event-stream");
    const events = await response.text();
    expect(events).not.toContain("event: error");
    const finals = events.split("\n\n").filter((s) => s.startsWith("event: result\n"));
    expect(finals).toHaveLength(1);
    const result = JSON.parse(finals[0].split("data: ")[1]);
    expect(result.snapshot).toBe(frozen.snapshot);
    expect(result.retrieval.items.length).toBeGreaterThan(0);
    expect(result.retrieval.comparison).toBe("qwen");
    await expect(page.locator(".activity-complete")).toBeVisible();
    expect((await catalog()).snapshot).toBe(frozen.snapshot);
    console.log(run, result.retrieval.items.length, "results in", Date.now() - start, "ms");
  }
});
