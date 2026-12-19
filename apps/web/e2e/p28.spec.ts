import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Build the review player and source clock", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByRole("button", { name: "Next frame" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0.04);
  await page.getByRole("button", { name: "Previous frame" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0);
});
