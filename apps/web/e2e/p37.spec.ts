import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { enter, review } from "./studio";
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
  await expect(coverage.getByText("Indexed frames")).toBeVisible();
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
