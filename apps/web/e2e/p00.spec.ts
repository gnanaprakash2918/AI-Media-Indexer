import { test, expect } from "@playwright/test";
test("health reaches the browser", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("banner")).toContainText("API online");
});
