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

test("sign-in and library controls fit narrow screens and match configured access", async ({
  page,
}) => {
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Enter studio" }),
  ).toBeVisible();
  await expect(page.getByText("Sign in with your organization")).toHaveCount(0);
  for (const width of [320, 820, 1340]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
    await page.screenshot({
      path: "../../.local/screens/signin-" + width + ".png",
      fullPage: true,
    });
  }
  await page.getByRole("button", { name: "Enter studio" }).click();
  await page.getByRole("searchbox").fill("absent");
  await expect(page.getByText("No matching libraries")).toBeVisible();
  await page.getByRole("button", { name: "Clear filter" }).click();
  await expect(page.getByRole("link", { name: /Studio/ })).toBeVisible();
});

test("the health indicator and login recover when the API returns", async ({
  page,
}) => {
  let offline = true;
  for (const path of ["**/health/live", "**/api/v1/auth/config"]) {
    await page.route(path, (route) =>
      offline ? route.fulfill({ status: 502, body: "" }) : route.continue(),
    );
  }
  await page.goto("/");
  await expect(page.getByText("API unavailable")).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  offline = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("API online")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Enter studio" }),
  ).toBeVisible();
});

test("theme, desktop rail, mobile drawer and viewer access", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await page.getByLabel("Fixture role").selectOption("viewer");
  await page.getByRole("button", { name: "Enter studio" }).click();
  await expect(page.getByText("Ingest media")).toHaveCount(0);
  await page.getByRole("link", { name: /Studio/ }).click();
  await page.getByRole("button", { name: "Collapse navigation" }).click();
  await expect(
    page.getByRole("link", { name: "Search", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Ingest media")).toHaveCount(0);
  await page.getByRole("button", { name: "Expand navigation" }).click();
  await page.setViewportSize({ width: 320, height: 780 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByLabel("Search subtitles")).toBeVisible();
});
