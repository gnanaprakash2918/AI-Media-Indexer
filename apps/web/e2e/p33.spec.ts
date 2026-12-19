import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Finish privacy controls, exports and administration", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Privacy" }).click();
  await expect(page.getByText("Personal search unavailable")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Withdraw participation" }),
  ).toHaveCount(0);
});
