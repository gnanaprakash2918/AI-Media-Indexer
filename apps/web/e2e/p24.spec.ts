import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Complete the library and intake screens", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Import", exact: true }).click();
  await expect(page.getByText("Permissions", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Start upload" }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Cancel transfer" }).click();
  await expect(page.getByText("Transfer cancelled")).toBeVisible();
});
