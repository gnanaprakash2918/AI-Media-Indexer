import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Show jobs and live ingest as separate timelines", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Jobs" }).click();
  await page.getByRole("button", { name: "Finished" }).click();
  await expect(page.getByText("committed").first()).toBeVisible();
});
