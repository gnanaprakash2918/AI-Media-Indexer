import { test, expect } from "@playwright/test";
import path from "node:path";
test("upload, search and seek a reviewed fixture", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Enter studio" }).click();
  await page.getByRole("link", { name: /Studio/ }).click();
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
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve synthetic fixture" }).click();
  const videoId = (await (await reviewed).json()).video_id;
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 30000,
  });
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
