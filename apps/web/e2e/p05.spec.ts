import { test, expect } from "@playwright/test";
test("the workspace opens once and keeps late results out of another library", async ({
  page,
}) => {
  let sessions = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/local/session")) sessions++;
  });
  await page.goto("/");
  const library = page.getByLabel("Library", { exact: true });
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByText("Enter studio")).toHaveCount(0);
  await expect(page.getByLabel("Fixture role")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Sign out" })).toHaveCount(0);
  const studio = await library.inputValue();
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/videos", async (route) => {
    if (route.request().url().includes(studio)) return route.continue();
    await wait;
    await route
      .fulfill({
        json: {
          items: [{ id: "old", title: "Obsolete record", duration_ms: 300 }],
        },
      })
      .catch(() => {});
  });
  const pending = page.waitForRequest(
    (r) => r.url().endsWith("/videos") && !r.url().includes(studio),
  );
  await library.selectOption({ label: "Workshop" });
  await pending;
  await library.selectOption({ label: "Studio" });
  release();
  await expect(library).toHaveValue(studio);
  await expect(page.getByText("Obsolete record")).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  expect(sessions).toBe(1);
});
test("organization login cannot fall through to the synthetic account", async ({
  page,
}) => {
  let synthetic = false;
  await page.route("**/auth/config", (r) =>
    r.fulfill({ json: { mode: "oidc" } }),
  );
  await page.route("**/local/session", (r) => {
    synthetic = true;
    return r.abort();
  });
  await page.goto("/");
  await expect(page.getByText("Sign in with your organization")).toBeVisible();
  expect(synthetic).toBe(false);
});
test("dashboard and library selection fit narrow screens", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  for (const width of [320, 820, 1340]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
    await page.screenshot({
      path: "../../.local/screens/dashboard-" + width + ".png",
    });
  }
});
test("the health indicator and workspace recover when the API returns", async ({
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
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
});

test("theme, desktop rail, mobile drawer and viewer access", async ({
  page,
}) => {
  await page.route(/\/api\/v1\/(local\/)?session$/, async (route) => {
    const response = await route.fetch();
    if (!response.ok()) return route.fulfill({ response });
    const data = await response.json();
    await route.fulfill({
      response,
      json: {
        ...data,
        memberships: [
          { ...data.memberships[0], role: "viewer", actions: ["read"] },
        ],
      },
    });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(
    page.getByLabel("Library", { exact: true }).locator("option"),
  ).toHaveCount(1);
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
