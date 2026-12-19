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
