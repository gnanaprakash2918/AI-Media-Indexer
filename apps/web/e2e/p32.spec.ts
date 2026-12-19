import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Inspect graph paths, relationships and personal diaries", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Graph" }).click();
  await expect(
    page.getByRole("heading", { name: "Evidence graph" }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: /Open citation/ }).first(),
  ).toBeVisible();
});

test("explore approved context, move nodes and return from a timed link", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Graph" }).click();
  const svg = page.getByRole("group", { name: "Context network" });
  const quote = svg
    .getByRole("button", { name: /Subtitle Blue Lantern/ })
    .first();
  await expect(quote).toBeVisible();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect(page.getByLabel("Zoom", { exact: true })).toHaveText("130%");
  await page.getByRole("button", { name: "Reset layout" }).click();
  const dot = quote.locator(".dot");
  const box = await dot.boundingBox();
  const original = await quote.getAttribute("transform");
  await page.mouse.move(box!.x + box!.width / 2, box!.y + box!.height / 2);
  await page.mouse.down();
  await page.mouse.move(box!.x + 60, box!.y + 30, { steps: 8 });
  await page.mouse.up();
  await expect(quote).not.toHaveAttribute("transform", original!);
  await page.getByRole("button", { name: "Reset layout" }).click();
  await quote.press("Enter");
  await page.getByRole("button", { name: "1 hop" }).click();
  await expect(svg.locator(".video")).toHaveCount(0);
  await page.getByRole("button", { name: "2 hops" }).click();
  await expect(svg.locator(".video").first()).toBeVisible();
  await svg
    .getByRole("button", { name: /Recording/ })
    .first()
    .press("Enter");
  await expect(
    page
      .getByLabel("Selected context")
      .getByRole("heading", { name: "lantern.mp4" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Table view" }).click();
  await expect(page.getByRole("table")).toBeVisible();
  const field = page.getByLabel("Filter evidence");
  await field.fill("missingterm");
  await expect(page.getByText("No matching evidence")).toBeVisible();
  await page.getByRole("button", { name: "Clear filter" }).click();
  await page.getByRole("button", { name: "Graph view" }).click();
  await field.fill("Lantern");
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 820 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  await page
    .getByRole("link", { name: /Open citation/ })
    .first()
    .click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await page.getByRole("link", { name: "Back to graph" }).click();
  await expect(field).toHaveValue("Lantern");
  await expect(page.getByRole("button", { name: "2 hops" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
});
