import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Draw and edit tracks, masks and speaking highlights", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await page.getByRole("button", { name: "Refine color change" }).click();
  await expect(page.getByText(/3.960.*4.000/)).toBeVisible();
});
