import { expect, type Page } from "@playwright/test";
export async function enter(page: Page) {
  await page.goto("/");
  await expect(
    page.getByLabel("Library", { exact: true }).locator("option:checked"),
  ).toHaveText("Studio");
  await expect(page.getByRole("heading", { name: "Recordings" })).toBeVisible();
}
export async function review(page: Page) {
  await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .click();
  await expect
    .poll(() =>
      page.locator("video").evaluate((v: HTMLVideoElement) => v.readyState),
    )
    .toBeGreaterThan(0);
}
