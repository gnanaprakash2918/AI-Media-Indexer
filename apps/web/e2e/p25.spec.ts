import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Show jobs and live ingest as separate timelines", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Jobs" }).click();
  await page.getByRole("button", { name: "Finished" }).click();
  await expect(page.getByText("committed").first()).toBeVisible();
});
test("detail refresh recovers and never pairs a stale running badge with a failure", async ({
  page,
}) => {
  await enter(page);
  const root = new URL(page.url()).pathname;
  let mode = "running";
  await page.route("**/api/v1/libraries/*/jobs/example", (route) =>
    mode === "error"
      ? route.fulfill({ status: 503 })
      : route.fulfill({
          json: {
            id: "example",
            title: "Sample.mp4",
            stage: "transcribe",
            state: mode,
            revision: 2,
            attempts: 1,
            step: "job.analyzing",
            frame_count: mode === "committed" ? 12 : null,
            cue_count: mode === "committed" ? 3 : null,
            created_at: "2026-12-19T12:00:00Z",
            started_at: "2026-12-19T12:00:01Z",
            duration_ms: 71000,
            video_id: "v",
          },
        }),
  );
  await page.goto(root + "/jobs/example");
  await expect(page.getByText("running", { exact: true })).toBeVisible();
  await expect(page.getByText("Indexing progress")).toBeVisible();
  mode = "error";
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page.getByText("running", { exact: true })).toHaveCount(0);
  mode = "committed";
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Open recording" }),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(
    page.getByText("Video and transcript index · 12 frames", { exact: false }),
  ).toBeVisible();
  for (const width of [320, 768, 1440]) {
    await page.setViewportSize({ width, height: 850 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  await page.screenshot({ path: "../../.local/screens/job-test.png" });
});

test("committed core job reports pending and failed analysis separately", async ({
  page,
}) => {
  await enter(page);
  const root = new URL(page.url()).pathname;
  let sound = "running";
  await page.route("**/api/v1/libraries/*/jobs/parent", (route) =>
    route.fulfill({
      json: {
        id: "parent",
        stage: "subtitle",
        title: "sample.mp4",
        state: "committed",
        attempts: 1,
        revision: 1,
        created_at: "2026-12-19T12:00:00Z",
        frame_count: 12,
        cue_count: 1,
        analyses: [
          { id: "one", stage: "object", state: "committed" },
          { id: "two", stage: "sound", state: sound },
        ],
      },
    }),
  );
  await page.goto(root + "/jobs/parent");
  await expect(
    page.getByText(/1 of 2 analyses complete.*pending/),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: /Sound recognition/ }),
  ).toHaveAttribute("href", root + "/jobs/two");
  sound = "failed";
  await expect(
    page.getByText(/1 of 2 analyses complete.*Needs attention/),
  ).toBeVisible();
  sound = "committed";
  await expect(
    page.getByText(/2 of 2 analyses complete.*All selected streams processed/),
  ).toBeVisible();
});
