import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Refine a measured color change at the playhead", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await page.getByRole("button", { name: "Refine color change" }).click();
  await expect(page.getByText(/3.960.*4.000/)).toBeVisible();
});

test("open the tracking editor at the player position, refine and clear a prompt", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const open = page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true });
  await open.click();
  await expect(
    page.getByRole("heading", { name: "Object tracking" }),
  ).toBeVisible();
  await button("Center box").click();
  await expect(page.locator(".selection-rect")).toBeVisible();
  await button("Exclude").click();
  await page.getByTestId("mask-canvas").click();
  await expect(page.locator(".prompt-dot.no")).toBeVisible();
  await button("Undo last point").click();
  await expect(page.locator(".prompt-dot")).toHaveCount(0);
  await button("Include").click();
  await page.getByText("Enter a point in pixels").click();
  await page.getByLabel("Point X").fill("120");
  await page.getByLabel("Point Y").fill("90");
  await button("Add point").click();
  await expect(page.locator(".prompt-dot.yes")).toBeVisible();
  await page.getByLabel("Direction").selectOption("back");
  await expect(
    page.getByRole("checkbox", { name: /approve local masking/ }),
  ).not.toBeChecked();
  await button("Clear").click();
  await expect(page.locator(".selection-rect")).toHaveCount(0);
  await expect(button("Include")).toBeDisabled();
  await button("Detect scenes").click();
  await expect(button("Scene 2")).toBeVisible({ timeout: 15000 });
  await button("Scene 2").click();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:04.000",
  );
});

for (const reverse of [false, true]) {
  test(`redraw at the first missing ${reverse ? "backward" : "forward"} frame`, async ({
    page,
  }) => {
    await enter(page);
    await review(page);
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    const run = {
      id: "partial",
      state: "committed",
      label: "Moving disk",
      prompt: { reverse, duration_ms: 500 },
      start_ms: 400,
      end_ms: 480,
    };
    await page.route("**/videos/*/masks", (route) =>
      route.fulfill({ json: { items: [run], available: true } }),
    );
    await page.route("**/videos/*/masks/partial", (route) =>
      route.fulfill({
        json: {
          reason: "lost",
          frames: [400, 440].map((at) => ({
            at,
            end: at + 40,
            pts: String(at),
            box: [0.1, 0.2, 0.5, 0.6],
            png: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFgAI/ScLttAAAAABJRU5ErkJggg==",
          })),
        },
      }),
    );
    await page
      .getByRole("main")
      .getByRole("link", { name: "Tracking & masks", exact: true })
      .click();
    await button(run.label).click();
    await expect(page.getByText(/Last reliable mask/)).toContainText(
      reverse ? "00:00:00.400" : "00:00:00.440",
    );
    await button("Redraw at first miss").click();
    await expect(page.locator(".track-transport time")).toHaveText(
      reverse ? "00:00:00.360" : "00:00:00.480",
    );
    await expect(page.getByTestId("tracked-pixels")).toHaveCount(0);
    await expect(page.locator(".selection-rect")).toHaveCount(0);
    await expect(page.getByLabel("Track name")).toHaveValue(run.label);
    await expect(page.getByLabel("Direction")).toHaveValue(
      reverse ? "back" : "forward",
    );
    await expect(page.getByLabel("Length")).toHaveValue("500");
    await button("Center box").click();
    await expect(
      page.getByRole("checkbox", { name: /approve local masking/ }),
    ).not.toBeChecked();
    await expect(button("Track & mask")).toBeDisabled();
  });
}
