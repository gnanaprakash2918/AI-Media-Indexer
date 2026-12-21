import { test, expect } from "@playwright/test";
import path from "node:path";
import { readFileSync } from "node:fs";
import { enter } from "./studio";
test("Complete the library and intake screens", async ({ page }) => {
  await enter(page);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  await expect(page.getByText("Permissions", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Choose recording" }),
  ).toBeEnabled();
  await page
    .getByLabel("Media file")
    .setInputFiles(path.resolve("../../.local/fixtures/lantern.mp4"));
  await expect(
    page.getByRole("button", { name: "Start upload" }),
  ).toBeEnabled();
});

test("recording layout, filters and grouped navigation", async ({ page }) => {
  await enter(page);
  const navigation = page.getByRole("navigation");
  await expect(navigation.getByText("Explore")).toBeVisible();
  await page.getByRole("button", { name: "List view" }).click();
  await expect(page.getByRole("button", { name: "List view" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByLabel("Filter recordings").fill("nothing like this");
  await page.getByRole("button", { name: "Clear filter" }).click();
  await page.getByRole("button", { name: "Grid view" }).click();
  await page.screenshot({ path: "../../.local/screens/library.png" });
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});

test("ingest opens from a deep link in a fresh browser session", async ({
  page,
  context,
}) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Ingest media" }),
  ).toBeVisible();
  const url = page.url();
  await context.clearCookies();
  await page.goto(url);
  await expect(page.getByLabel("Media file")).toBeAttached();
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});
test("recover and delete an owner recording, including evidence and media", async ({
  page,
}) => {
  await enter(page);
  const id = crypto.randomUUID();
  const name = id + ".mp4";
  const root =
    "/api/v1/libraries/" +
    (await page.getByLabel("Library", { exact: true }).inputValue());
  const session = await (await page.request.get("/api/v1/session")).json();
  const headers = { "X-CSRF": session.csrf };
  const other =
    "/api/v1/libraries/" +
    session.memberships.find((m: { id: string }) => !root.endsWith(m.id)).id;
  await page.goto("/ingest");
  await page.getByLabel("Media file").setInputFiles({
    name,
    mimeType: "video/mp4",
    buffer: readFileSync(path.resolve("../../.local/fixtures/lantern.mp4")),
  });
  await page.getByLabel("Subtitle file").setInputFiles({
    name: "index.srt",
    mimeType: "text/plain",
    buffer: Buffer.from("1\n00:00:01,000 --> 00:00:03,000\n" + id + "\n"),
  });
  await page.getByRole("button", { name: "Start upload" }).click();
  await expect(
    page.getByRole("button", { name: "Approve and index" }),
  ).toBeEnabled();
  await page.reload();
  await page
    .locator(".job-entry")
    .filter({ hasText: name })
    .getByRole("button", { name: "Review upload" })
    .click();
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve and index" }).click();
  const { video_id: video, job_id: parent } = await (await reviewed).json();
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 30000,
  });
  const children = (
    await (await page.request.get(root + "/jobs/" + parent)).json()
  ).analyses;
  expect(children.length).toBeGreaterThan(0);
  // A one-recording page must include every selected stage, even if the
  // most recent entry is a child that ran independently of the core.
  const grouped = await page.request.get(root + "/jobs?by_video=true&limit=1");
  expect(grouped.ok()).toBeTruthy();
  const { items } = await grouped.json();
  expect(items.map((row: { id: string }) => row.id).sort()).toEqual(
    [parent, ...children.map((child: { id: string }) => child.id)].sort(),
  );
  const detail = await (
    await page.request.get(root + "/jobs/" + children[0].id)
  ).json();
  expect(detail.other_stages.map((row: { id: string }) => row.id)).toContain(
    parent,
  );
  const url = "/videos/" + video;
  const playback = root + url + "/playback";
  const asset =
    root +
    "/media/" +
    (await (await page.request.get(playback)).json()).asset_id;
  const hits = async () =>
    (
      await (
        await page.request.post(root + "/search", {
          headers,
          data: { query: '"' + id + '"' },
        })
      ).json()
    ).items;
  const graph = async () =>
    JSON.stringify(
      await (await page.request.get(root + "/graph/evidence")).json(),
    );
  expect(await hits()).toHaveLength(1);
  expect(await graph()).toContain(id);
  expect((await page.request.delete(other + url, { headers })).status()).toBe(
    404,
  );
  expect((await page.request.delete(root + url)).status()).toBe(403);
  await page.getByRole("link", { name: "Dashboard" }).click();
  const remove = page.getByRole("button", { name: "Delete " + name });
  await remove.click();
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  expect((await page.request.get(asset)).ok()).toBeTruthy();
  await page.getByRole("button", { name: "Grid view" }).click();
  await remove.click();
  // Range reads may finish before deletion or lose authorization afterwards.
  // Capture every response, including requests that outlive the mounted video.
  const [responses] = await Promise.all([
    Promise.all(
      Array.from({ length: 12 }, () =>
        page.request.get(asset, { headers: { Range: "bytes=0-15" } }),
      ),
    ),
    page.getByRole("button", { name: "Delete recording", exact: true }).click(),
  ]);
  for (const response of responses)
    expect([206, 404]).toContain(response.status());
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Recordings" })).toBeVisible();
  await expect(remove).toHaveCount(0);
  for (const path of [asset, playback, root + url + "/window"])
    expect((await page.request.get(path)).status()).toBe(404);
  for (const { id } of children)
    expect((await page.request.get(root + "/jobs/" + id)).status()).toBe(404);
  expect(await hits()).toHaveLength(0);
  expect(await graph()).not.toContain(id);
});

test("dashboard defers heavy tools until opened", async ({ page }) => {
  const loaded: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (
      /\/(ReviewPage|TrackingPage|Explorer|SearchPage|Tracks)\.tsx$/.test(path)
    )
      loaded.push(path);
  });
  await enter(page);
  expect(loaded).toEqual([]);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  await expect(
    page.getByRole("searchbox", { name: "Search subtitles" }),
  ).toBeVisible();
  expect(loaded).toContain("/src/features/search/SearchPage.tsx");
  expect(loaded).not.toContain("/src/features/graph/Explorer.tsx");
});
