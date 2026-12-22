import { test, expect } from "@playwright/test";
import { enter, indexFixture, review } from "../e2e/studio";

test("rank approved frames and subtitles with local CUDA", async ({ page }) => {
  indexFixture();
  await enter(page);
  const playback = page.waitForResponse((r) => r.url().endsWith("/playback"));
  await review(page);
  const info = await (await playback).json();
  expect(info.frame_count).toBeGreaterThan(0);
  expect(info.cue_count).toBeGreaterThan(0);
  expect(info.embedded_cues).toBe(info.cue_count);
  await page.getByLabel("Describe a moment").fill("a solid blue screen");
  await page.getByRole("button", { name: "Compare samples" }).click();
  const frame = page.getByRole("button", { name: /SigLIP 2/ });
  await expect(frame).toContainText("00:00:04.000", { timeout: 80000 });
  await frame.click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await page.getByLabel("Compare with").selectOption("subtitle");
  await page.getByLabel("Describe a moment").fill("blue light");
  const bge = page.waitForResponse((r) => r.url().endsWith("/similar"), {
    timeout: 80000,
  });
  await page.getByRole("button", { name: "Compare samples" }).click();
  expect((await bge).status()).toBe(200);
  await expect(page.getByRole("button", { name: /BGE-M3/ })).toContainText(
    "00:00:04.000",
    { timeout: 80000 },
  );
  await page.screenshot({
    path: "../../.local/screens/local-retrieval.png",
    fullPage: true,
  });
});
