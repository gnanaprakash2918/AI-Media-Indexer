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
