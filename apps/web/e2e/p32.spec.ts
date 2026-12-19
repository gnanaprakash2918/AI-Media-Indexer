import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Inspect graph paths, relationships and personal diaries", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Graph" }).click();
  await expect(
    page.getByRole("heading", { name: "Evidence graph" }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: /Open citation/ }).first(),
  ).toBeVisible();
});
