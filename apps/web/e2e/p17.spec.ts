import { test, expect } from "@playwright/test";
import { enter } from "./studio";

test("loaded face portraits fill their circles in the gallery and cluster editor", async ({
  page,
}) => {
  await enter(page);
  const link = page.getByRole("link", { name: /lantern.mp4/ }).first();
  const video = (await link.getAttribute("href"))!
    .split("/video/")[1]
    .split("/")[0];
  const id = crypto.randomUUID();
  const track = {
    id,
    group_id: id,
    original: "Face 1",
    label: "Face 1",
    state: "estimated",
    revision: 0,
    first_ms: 0,
    count: 1,
  };
  await page.route("**/tracks/face", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        items: [
          {
            video_id: video,
            title: "Synthetic",
            duration_ms: 8000,
            tracks: [track],
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/face/samples", (route) =>
    route.fulfill({
      json: { [id]: { start_ms: 0, box: [0.3, 0.2, 0.6, 0.7] } },
    }),
  );
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  const portrait = page.locator(".group-portrait");
  const canvas = portrait.locator("canvas");
  await portrait.scrollIntoViewIfNeeded();
  // A decoded frame can still have zero display area once its placeholder leaves.
  await expect(canvas).toHaveAttribute("data-ready", "true");
  for (const width of [1280, 360]) {
    await page.setViewportSize({ width, height: 900 });
    const circle = await portrait.boundingBox();
    expect(circle!.width).toBeGreaterThan(48);
    expect(await canvas.boundingBox()).toEqual(circle);
    await expect(canvas).toHaveCSS("opacity", "1");
  }
  await page.getByRole("button", { name: "Manage clusters" }).click();
  const tile = page.locator(".cluster-grid canvas");
  await tile.scrollIntoViewIfNeeded();
  await expect(tile).toHaveAttribute("data-ready", "true");
  await expect(tile).toBeVisible();
  expect(await tile.boundingBox()).toEqual(
    await page.locator(".cluster-grid .preview").boundingBox(),
  );
});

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
