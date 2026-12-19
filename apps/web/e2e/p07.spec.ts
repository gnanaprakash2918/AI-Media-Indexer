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
  await page.locator('a[href*="/video/' + videoId + '/review"]').click();
  await expect
    .poll(() =>
      page.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime),
    )
    .toBeCloseTo(4, 2);
  await expect(page.locator("video")).toHaveJSProperty("paused", true);
  await page.reload();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
});
