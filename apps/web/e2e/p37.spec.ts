import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { enter, review } from "./studio";

test("search is reachable above the fold and its coverage link is distinguishable", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const inspect = page.getByRole("link", { name: "Inspect index" });
  await expect(inspect).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  // Hold the returning sidebar at its first frame so a fast fade cannot hide a contrast failure.
  await page.addStyleTag({
    content:
      ".side nav a span, .side .brand span { animation-play-state: paused }",
  });
  for (const width of [375, 1280]) {
    await page.setViewportSize({ width, height: width === 375 ? 667 : 840 });
    if (width === 1280) {
      const label = page.getByTitle("Search", { exact: true }).locator("span");
      await expect(label).toHaveCSS("opacity", "1");
    }
    await expect
      .soft(page.getByRole("textbox", { name: "Search subtitles" }))
      .toBeInViewport({ ratio: 1, timeout: 2000 });
    const scan = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
      .analyze();
    expect
      .soft(scan.violations.map((v) => [v.id, v.nodes.map((n) => n.target)]))
      .toEqual([]);
  }
});

test("keyboard access, review layout and contrast", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await page.locator("video").evaluate(async (v: HTMLVideoElement) => {
    await v.play();
    await new Promise<void>((resolve) => {
      const presented = () => {
        if (v.currentTime > 4.05) resolve();
        else v.requestVideoFrameCallback(presented);
      };
      v.requestVideoFrameCallback(presented);
    });
    v.pause();
  });
  await expect
    .poll(() =>
      page.locator("video").evaluate((v: HTMLVideoElement) => v.currentTime),
    )
    .toBeGreaterThan(4);
  for (const width of [320, 375, 820, 1024, 1340, 1600]) {
    await page.setViewportSize({ width, height: 900 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
    await page.screenshot({
      path: "../../.local/screens/review-" + width + ".png",
      fullPage: true,
    });
  }
  const scan = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(
    scan.violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
  ).toEqual([]);
});

test("separate installed models from current published index evidence", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const coverage = page.getByRole("region", { name: "Index coverage" });
  await expect(
    coverage.getByText("Indexed frames", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("RapidOCR")).toBeVisible();
  const dropdown = coverage.getByLabel("Index coverage source");
  const item = dropdown
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  const id = await item.getAttribute("value");
  await dropdown.selectOption(id!);
  await expect(
    coverage.getByRole("link", { name: "Open recording" }),
  ).toHaveAttribute("href", new RegExp(id!));
  await expect(coverage.locator("dd").first()).toHaveText("1");
  await expect(coverage.locator("dd").nth(2)).toHaveText(/[1-9]/);
});

test("diagnostic level survives reload and search logs match the API request ID", async ({
  page,
}) => {
  test.setTimeout(60000);
  const lines: string[] = [];
  page.on("console", (message) => {
    if (message.text().includes(" web ")) lines.push(message.text());
  });
  await enter(page);
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const level = page.getByLabel("Browser log level");
  await level.selectOption("DEBUG");
  await page.reload();
  await expect(level).toHaveValue("DEBUG");
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const query = "private-probe-term-774";
  // Exercise the real search stream without depending on optional video models.
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  await page.getByRole("textbox", { name: /Search subtitles/ }).fill(query);
  const request = page.waitForResponse(
    (r) => r.url().endsWith("/search") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Find moments" }).click();
  const response = await request;
  const requestId = await response.headerValue("X-Request-ID");
  expect(requestId).toBeTruthy();
  // Playwright resolves waitForResponse at the headers. The client records
  // request.end only after reading the final event.
  expect(response.ok()).toBe(true);
  await expect
    .poll(
      () =>
        lines.some(
          (line) => line.includes("request.end") && line.includes(requestId!),
        ),
      { timeout: 20000 },
    )
    .toBe(true);
  expect(lines.some((l) => l.includes("request.start"))).toBe(true);
  expect(lines.join(" ")).not.toContain(query);
});
