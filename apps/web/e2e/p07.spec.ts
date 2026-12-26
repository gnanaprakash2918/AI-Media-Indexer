import { test, expect } from "@playwright/test";
import path from "node:path";
import { enter } from "./studio";
test("upload, search and seek a reviewed fixture", async ({ page }) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  const fixture = path.resolve("../../.local/fixtures");
  await page
    .getByLabel("Media file")
    .setInputFiles(path.join(fixture, "lantern.mp4"));
  await page
    .getByLabel("Subtitle file")
    .setInputFiles(path.join(fixture, "lantern.srt"));
  await page.getByRole("button", { name: "Start upload" }).click();
  const scenes = page.getByRole("checkbox", { name: "Detect scenes" });
  await expect(scenes).toBeChecked();
  await page.getByRole("button", { name: "Core only" }).click();
  await expect(scenes).not.toBeChecked();
  await scenes.check();
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve and index" }).click();
  const response = await reviewed;
  expect(response.request().postDataJSON().analyses).toEqual(["scene"]);
  const videoId = (await response.json()).video_id;
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 30000,
  });
  await expect(
    page.getByRole("link", { name: /Scene segmentation/ }),
  ).toBeVisible({ timeout: 10000 });
  const api =
    "/api/v1/libraries/" +
    (await page.getByLabel("Library", { exact: true }).inputValue());
  const outline = await page.request.get(
    api + "/videos/" + videoId + "/hierarchy?at_ms=4000",
  );
  expect(outline.ok()).toBeTruthy();
  const chapter = await outline.json();
  expect(chapter.chapters).toHaveLength(1);
  expect(chapter.events).toContainEqual(
    expect.objectContaining({
      start_ms: 4000,
      excerpt: expect.stringContaining("Blue Lantern"),
    }),
  );
  expect(
    (
      await page.request.get(
        api + "/videos/" + videoId + "/hierarchy?at_ms=14000",
      )
    ).status(),
  ).toBe(422);
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  await expect
    .poll(
      async () => {
        const search = await page.request.post(api + "/search", {
          headers: { "X-CSRF": csrf },
          data: { query: "scenes", filters: { video_ids: [videoId] } },
        });
        return (await search.json()).tracks.items.length;
      },
      { timeout: 20000 },
    )
    .toBeGreaterThan(0);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("searchbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  await page
    .getByRole("link", { name: "Play moment in lantern.mp4 at 00:00:04.000" })
    .and(page.locator('a[href*="/video/' + videoId + '/review"]'))
    .click();
  const preview = page.getByRole("dialog", { name: "Clip preview" });
  await expect(preview.locator("video")).toHaveJSProperty("paused", false);
  await preview.getByRole("link", { name: "Open recording" }).click();
  await expect
    .poll(() =>
      page.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime),
    )
    .toBeCloseTo(4, 2);
  await expect(page.locator("video")).toHaveJSProperty("paused", true);
  await page.reload();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  const navigation = page.getByRole("region", { name: "Chapters and events" });
  const toggle = navigation.getByRole("button", {
    name: "Chapters and events",
  });
  await toggle.click();
  await expect(navigation.getByLabel("Browse chapters")).toHaveValue("0");
  const event = navigation.getByRole("button", {
    name: "Seek to event 00:00:04.000",
  });
  await expect(event).toContainText("Blue Lantern");
  await page.setViewportSize({ width: 375, height: 820 });
  await navigation
    .getByRole("button", { name: "Seek to event 00:00:00.000" })
    .click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0);
  await event.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await expect(navigation.locator('[aria-current="time"]')).toContainText(
    "Blue Lantern",
  );
  expect(
    await navigation.evaluate(
      (element) => element.scrollWidth - element.clientWidth,
    ),
  ).toBeLessThanOrEqual(1);
  const edit = navigation.getByText("Edit event boundaries");
  const save = navigation.getByRole("button", { name: "Save boundaries" });
  await page.locator("video").evaluate((el: HTMLVideoElement) => {
    el.currentTime = 1.5;
  });
  await edit.click();
  await navigation.getByRole("button", { name: "Split at playhead" }).click();
  await expect(navigation).toContainText("at 00:00:01.500?");
  const request = page.waitForRequest(
    (r) => r.url().endsWith("/hierarchy") && r.method() === "POST",
  );
  await save.click();
  const split = navigation.getByRole("button", {
    name: "Seek to event 00:00:01.500",
  });
  await expect(split).toBeVisible();
  const original = await request;
  const repeat = async (key: string) =>
    page.request.post(original.url(), {
      headers: { "X-CSRF": csrf, "Idempotency-Key": key },
      data: original.postDataJSON(),
    });
  expect((await repeat(original.headers()["idempotency-key"])).status()).toBe(
    204,
  );
  expect((await repeat(crypto.randomUUID())).status()).toBe(409);
  await split.click();
  await edit.click();
  await navigation.getByRole("button", { name: "Merge with previous" }).click();
  await save.click();
  await expect(split).toHaveCount(0);
  await expect(event).toBeVisible();
  await edit.click();
  await navigation
    .getByRole("button", { name: "Restore automatic boundaries" })
    .click();
  await save.click();
  await expect(navigation).toContainText("based on visual changes");
  await toggle.click();
  await expect(event).not.toBeVisible();
});

test("batch pairs subtitles, uploads each approved recording and links independent jobs", async ({
  page,
}) => {
  const { readFileSync } = await import("node:fs");
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  const fixture = (name: string, ext: string) => ({
    name: name + "." + ext,
    mimeType: ext === "mp4" ? "video/mp4" : "text/plain",
    buffer: readFileSync(path.resolve("../../.local/fixtures/lantern." + ext)),
  });
  await page
    .getByLabel("Media file", { exact: true })
    .setInputFiles([
      fixture("A", "mp4"),
      fixture("B", "mp4"),
      fixture("B", "srt"),
      fixture("A", "srt"),
    ]);
  await expect(page.locator(".batch-item").first()).toContainText("A.srt");
  const upload = page.getByRole("button", {
    name: "Upload and index 2 recordings",
  });
  await expect(upload).toBeDisabled();
  await expect(page.getByLabel("Detect scenes")).toBeChecked();
  await page.getByRole("button", { name: "Core only" }).click();
  await page.getByRole("checkbox", { name: /I reviewed all/ }).check();
  await upload.click();
  const jobs = page
    .locator(".batch-item")
    .getByRole("link", { name: "View job" });
  await expect(jobs).toHaveCount(2, { timeout: 30000 });
  expect(await jobs.first().getAttribute("href")).not.toBe(
    await jobs.last().getAttribute("href"),
  );
});
