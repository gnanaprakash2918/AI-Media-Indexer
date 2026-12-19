import { test, expect } from "@playwright/test";
test("late library data stays out of the next session", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Enter studio" }).click();
  await expect(page.getByText("Workshop")).toBeVisible();
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/videos", async (route) => {
    await wait;
    await route
      .fulfill({ json: { items: [{ title: "Obsolete record" }] } })
      .catch(() => {});
  });
  const loading = page.waitForRequest((r) => r.url().endsWith("/videos"));
  await page.getByRole("link", { name: /Workshop/ }).press("Enter");
  await loading;
  await page.getByRole("button", { name: "Sign out" }).click();
  await page.getByLabel("Fixture role").selectOption("viewer");
  await page.getByRole("button", { name: "Enter studio" }).click();
  release();
  await expect(page.getByRole("link", { name: /Studio/ })).toBeVisible();
  await expect(page.getByText("Workshop")).toHaveCount(0);
  await expect(page.getByText("Obsolete record")).toHaveCount(0);
});
