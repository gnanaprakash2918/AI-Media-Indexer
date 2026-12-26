import { expect, type Page } from "@playwright/test";
import { execFileSync } from "node:child_process";

export function indexFixture() {
  execFileSync(
    "uv",
    [
      "run",
      "python",
      "-m",
      "tools.dev",
      "smoke",
      "--base",
      "http://127.0.0.1:18000",
    ],
    { cwd: "../..", stdio: "inherit", timeout: 80000 },
  );
}

export async function enter(page: Page) {
  await page.goto("/");
  await expect(
    page.getByLabel("Library", { exact: true }).locator("option:checked"),
  ).toHaveText("Studio");
  await expect(
    page.getByRole("heading", { name: "Recordings", exact: true }),
  ).toBeVisible();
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
