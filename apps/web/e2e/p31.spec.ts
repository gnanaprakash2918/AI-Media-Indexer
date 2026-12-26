import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Save reversible corrections and display disagreements", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  await page.getByLabel("Correct subtitle").fill("Green Lantern");
  await page.getByRole("button", { name: "Save correction" }).click();
  await expect(
    page.getByRole("button", { name: /Green Lantern/ }),
  ).toBeVisible();
  await page.reload();
  await expect(
    page.getByRole("button", { name: /Green Lantern/ }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Undo correction" }).click();
  await expect(
    page.getByRole("button", { name: /Blue Lantern/ }),
  ).toBeVisible();
});
