import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Present results, explanations and grounded answers", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search" }).click();
  await page.getByRole("searchbox").fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  await page.getByText("Why this matched").first().click();
  await expect(page.getByText(/SRT sidecar/).first()).toBeVisible();
});
