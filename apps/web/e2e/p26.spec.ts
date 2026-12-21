import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Build a multilingual search composer", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const field = page.getByRole("searchbox", { name: "Search subtitles" });
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  await field.fill("மீரா العربية");
  await field.press("Shift+Enter");
  await expect(field).toHaveValue(/\n/);
  await field.fill('"Blue Lantern"');
  await expect(page.getByText("Exact phrase", { exact: true })).toBeVisible();
  await field.press("Enter");
  await expect(page.getByRole("article").first()).toBeVisible();
});

test("Search and Ask AI accept track IDs without broadening a missing reference", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
  const id = crypto.randomUUID();
  for (const name of ["Face ID 1", "Voice ID 1"]) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(box).toHaveValue(name);
  }
  await box.fill("Voice ID incomplete");
  await box.press("Enter");
  await expect(page.getByRole("alert")).toContainText("complete ID");
  await box.fill("Face ID " + id);
  await box.press("Enter");
  await expect(page.getByText(/No matching indexed clips/)).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Face appearances" }),
  ).toBeVisible();
  await page
    .getByRole("link", { name: "Review this search with Ask AI" })
    .click();
  const question = page.getByLabel("Question", { exact: true });
  await expect(question).toHaveValue("Face ID " + id);
  await question.fill(id);
  const request = page.waitForResponse((r) => r.url().endsWith("/agent/query"));
  await question.press("Enter");
  const result = await (await request).json();
  expect(result).toMatchObject({
    strategy: "track",
    items: [],
    state: "insufficient",
  });
  expect(result.steps.some((s: { tool: string }) => s.tool === "correct")).toBe(
    false,
  );
  await expect(page.getByText("Track lookup")).toBeVisible();
  expect(page.url()).not.toContain(id);
});

test("track pages retain the submitted track ID and recording", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const recording = page.getByLabel("Recording", { exact: true });
  const choice = recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await choice.waitFor({ state: "attached" });
  const video = await choice.getAttribute("value");
  await recording.selectOption(video!);
  const track = crypto.randomUUID();
  const query = "Voice ID " + track;
  const requested: number[] = [];
  await page.route("**/search", async (route) => {
    const r = route.request().postDataJSON();
    expect(r.query).toBe(query);
    expect(r.filters.video_ids).toEqual([video]);
    expect(r.limit).toBe(20);
    requested.push(r.offset);
    const hit = {
      id: track,
      group_id: track,
      fragment_id: crypto.randomUUID(),
      kind: "voice",
      original: "Voice 1",
      video_id: video,
      title: "lantern.mp4",
      label: "Track page " + (r.offset === 0 ? "one" : "two"),
      start_ms: 4000,
      end_ms: 5300,
    };
    await route.fulfill({
      json: {
        items: [],
        citations: [],
        track_kind: "voice",
        tracks: { items: [hit], more: !r.offset },
        state: "complete",
      },
    });
  });
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
  await box.fill(query);
  await box.press("Enter");
  const clips = page.locator(".track-result");
  await expect(clips).toContainText("Track page one");
  await page.getByRole("button", { name: "Next clips" }).click();
  await expect(clips).toContainText("Track page two");
  await expect(page.getByRole("button", { name: "Next clips" })).toBeDisabled();
  async function returnToSearch() {
    await page.getByRole("link", { name: "Jobs", exact: true }).click();
    await expect(clips).toHaveCount(0);
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await expect(box).toHaveValue(query);
    await expect(recording).toHaveValue(video!);
  }
  await returnToSearch();
  await expect(clips).toContainText("Track page two");
  await page.getByRole("button", { name: "Previous clips" }).click();
  await expect(clips).toContainText("Track page one");
  await returnToSearch();
  await expect(clips).toContainText("Track page one");
  expect(requested).toEqual([0, 20, 20, 0, 0]);
});

test("one progressive search returns a final result on the same request", async ({
  page,
}) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  let count = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/search") && request.method() === "POST")
      count++;
  });
  const response = page.waitForResponse(
    (r) => r.url().endsWith("/search") && r.request().method() === "POST",
  );
  await page
    .getByRole("searchbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  const result = await response;
  expect(result.headers()["content-type"]).toContain("text/event-stream");
  expect(result.request().headers()["accept"]).toBe("text/event-stream");
  await expect(
    page.getByRole("link", { name: /Play moment in/ }).first(),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Early transcript matches" }),
  ).toHaveCount(0);
  expect(count).toBe(1);
});
