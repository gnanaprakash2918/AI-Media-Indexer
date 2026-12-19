import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Complete the library and intake screens", async ({ page }) => {
  await enter(page);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  await expect(page.getByText("Permissions", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Start upload" }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Cancel transfer" }).click();
  await expect(page.getByText("Transfer cancelled")).toBeVisible();
});

test("recording layout, filters and grouped navigation", async ({ page }) => {
  await enter(page);
  const navigation = page.getByRole("navigation");
  await expect(navigation.getByText("Explore")).toBeVisible();
  await page.getByRole("button", { name: "List view" }).click();
  await expect(page.getByRole("button", { name: "List view" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByLabel("Filter recordings").fill("nothing like this");
  await page.getByRole("button", { name: "Clear filter" }).click();
  await page.getByRole("button", { name: "Grid view" }).click();
  await page.screenshot({ path: "../../.local/screens/library.png" });
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});

test("library shortcut opens ingest and survives a signed-out deep link", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Enter studio" }).click();
  await page
    .locator(".library-choice")
    .filter({ hasText: "Studio" })
    .getByRole("link", { name: "Ingest media" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Ingest media" }),
  ).toBeVisible();
  const url = page.url();
  await page.getByRole("button", { name: "Sign out" }).click();
  await page.getByRole("button", { name: "Enter studio" }).waitFor();
  await page.goto(url);
  await page.getByRole("button", { name: "Enter studio" }).click();
  await expect(page.getByLabel("Media file")).toBeAttached();
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});
