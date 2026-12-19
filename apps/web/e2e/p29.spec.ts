import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Render timeline, transcript and diaries", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByLabel("Filter transcript").fill("missing");
  await expect(page.getByRole("button", { name: /Blue Lantern/ })).toHaveCount(
    0,
  );
  await page.getByLabel("Filter transcript").fill("");
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
});

test("navigate a timed cue with the source clock", async ({ page }) => {
  await enter(page);
  await review(page);
  await page
    .getByRole("button", { name: "Jump to cue 1" })
    .click({ timeout: 4000 });
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await page.keyboard.press(".");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4.04);
  await page.keyboard.press(",");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
});
