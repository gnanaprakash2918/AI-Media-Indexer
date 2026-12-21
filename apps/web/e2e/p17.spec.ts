import { test, expect } from "@playwright/test";
import { enter } from "./studio";

test("busy face suggestions retry and a failed model can be retried in place", async ({
  page,
}) => {
  await enter(page);
  const video = crypto.randomUUID();
  const tracks = [1, 2].map((n) => ({
    id: crypto.randomUUID(),
    group_id: crypto.randomUUID(),
    label: "Face " + n,
    original: "Face " + n,
    count: 1,
    revision: 0,
    state: "estimated",
    first_ms: n * 3000,
  }));
  await page.route("**/tracks/face", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        items: [
          {
            video_id: video,
            title: "Synthetic",
            duration_ms: 12000,
            tracks,
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/face/samples", (route) =>
    route.fulfill({ json: {} }),
  );
  await page.route("**/search", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({ json: { tracks: { items: [], more: false } } })
      : route.continue(),
  );
  const statuses = [429, 503, 504, 500, 200];
  await page.route("**/tracks/face/similar", (route) => {
    const status = statuses.shift();
    return route.fulfill({
      status,
      json:
        status === 200
          ? { items: [], clusters: [], limited: false }
          : { detail: "private provider error" },
    });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await page.getByRole("button", { name: "Suggest face groups" }).click();
  const box = page.getByRole("region", { name: "Similar tracks" });
  const retry = box.getByRole("button", { name: "Retry comparison" });
  await expect(box.getByRole("alert")).toContainText("SFace");
  await expect(box).not.toContainText("private provider");
  await retry.click();
  await expect(box.getByRole("alert")).toContainText("timed out");
  await retry.click();
  await expect(box.getByRole("alert")).toContainText("restart the API");
  await retry.click();
  await expect(box).toContainText("No similar groups found");
  expect(statuses).toHaveLength(0);
});
