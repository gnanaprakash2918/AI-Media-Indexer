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
  const fragment = crypto.randomUUID();
  let chosen = false;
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
            tracks: [
              { ...track, preview_fragment: chosen ? fragment : undefined },
            ],
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/face/preview", (route) => {
    expect(route.request().postDataJSON()).toEqual({
      track_id: id,
      group_id: id,
      fragment_id: fragment,
      reset: chosen,
    });
    chosen = !chosen;
    return route.fulfill({ status: 204 });
  });
  await page.route("**/search", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({
          json: {
            tracks: {
              items: [
                {
                  ...track,
                  kind: "face",
                  fragment_id: fragment,
                  video_id: video,
                  start_ms: 0,
                  end_ms: 1000,
                  title: "Synthetic",
                  overlap: false,
                },
              ],
              more: false,
            },
          },
        })
      : route.continue(),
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
  const pick = page.getByRole("button", { name: "Use as group photo" });
  await pick.click();
  const reset = page.getByRole("button", { name: "Reset group preview" });
  await expect(reset).toHaveAttribute("aria-pressed", "true");
  await reset.click();
  await expect(pick).toBeVisible();
  expect(chosen).toBe(false);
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
          ? { items: [], clusters: [], limited: false, model: "EdgeFace Base" }
          : { detail: "private provider error" },
    });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await page.getByRole("button", { name: "Suggest face groups" }).click();
  const box = page.getByRole("region", { name: "Similar tracks" });
  const retry = box.getByRole("button", { name: "Retry comparison" });
  await expect(box.getByRole("alert")).toContainText("Face comparison");
  await expect(box).not.toContainText("private provider");
  await retry.click();
  await expect(box.getByRole("alert")).toContainText("timed out");
  await retry.click();
  await expect(box.getByRole("alert")).toContainText("restart the API");
  await retry.click();
  await expect(box).toContainText("No similar groups found");
  await expect(box).toContainText("EdgeFace Base");
  expect(statuses).toHaveLength(0);
});

for (const kind of ["face", "voice"]) {
  test(
    "Group similar rechecks five automatic " +
      kind +
      " groups and offers review",
    async ({ page }) => {
      await enter(page);
      const video = crypto.randomUUID();
      const ids = Array.from({ length: 5 }, () => crypto.randomUUID());
      const tracks = Array.from({ length: 10 }, (_, i) => ({
        id: crypto.randomUUID(),
        group_id: ids[Math.floor(i / 2)],
        label: kind + " " + (i + 1),
        original: kind + " " + (i + 1),
        count: 1,
        revision: 1,
        automatic: true,
        state: "estimated",
        first_ms: i * 3000,
      }));
      const collection = "**/tracks/" + kind;
      await page.route(collection, (route) =>
        route.fulfill({
          json: {
            available: true,
            grouping_available: true,
            items: [
              {
                video_id: video,
                title: "Fixture",
                duration_ms: 35000,
                job: null,
                tracks,
              },
            ],
          },
        }),
      );
      await page.route(collection + "/samples", (route) =>
        route.fulfill({ json: {} }),
      );
      await page.route("**/search", (route) =>
        route.fulfill({ json: { tracks: { items: [], more: false } } }),
      );
      let compared = 0;
      await page.route(collection + "/auto-group", (route) => {
        compared++;
        return route.fulfill({ json: { groups: 0, members: 0 } });
      });
      await page.route(collection + "/similar", (route) =>
        route.fulfill({
          json: {
            items: [],
            limited: false,
            clusters: [
              tracks
                .filter((_, i) => i % 2 === 0)
                .map((t) => ({
                  ...t,
                  kind,
                  fragment_id: crypto.randomUUID(),
                  video_id: video,
                  start_ms: t.first_ms,
                  end_ms: t.first_ms + 2000,
                })),
            ],
          },
        }),
      );
      await page.route("**/videos/" + video + "/playback", (route) =>
        route.fulfill({ status: 404 }),
      );
      await page
        .getByRole("link", { name: "Faces & voices", exact: true })
        .click();
      const button = (name: string) =>
        page.getByRole("button", { name, exact: true });
      if (kind === "voice") await button("Voices").click();
      await expect(button("Group similar")).toBeVisible();
      await button("Group similar").click();
      await expect(button("Select all matches")).toBeVisible();
      expect(compared).toBe(1);
      await button("Select all matches").click();
      await button("Group selected tracks").click();
      await expect(page.getByText("10 tracks selected")).toBeVisible();
      await page.getByLabel("Group name", { exact: true }).fill("Reviewed");
      let merged;
      await page.route(collection + "/labels", (route) => {
        merged = route.request().postDataJSON().members;
        tracks.forEach((t) => {
          t.group_id = ids[0];
          t.label = "Reviewed";
          t.automatic = false;
          t.revision++;
        });
        return route.fulfill({ json: { group_id: ids[0] } });
      });
      await button("Group & save").click();
      await expect(
        page.getByRole("heading", {
          name: "1 " + kind + " group",
          exact: true,
        }),
      ).toBeVisible();
      expect(merged).toEqual(tracks.map((t) => ({ id: t.id, revision: 1 })));
    },
  );
}

test("a voice ID stays expanded when the index changes as a clip closes", async ({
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
    label: "Voice 1",
    original: "Voice 1",
    revision: 0,
    count: 1,
    first_ms: 0,
    state: "estimated",
  };
  const clip = {
    ...track,
    fragment_id: crypto.randomUUID(),
    video_id: video,
    kind: "voice",
    title: "Fixture",
    start_ms: 0,
    end_ms: 2200,
  };
  await page.route("**/tracks/voice", (r) =>
    r.fulfill({
      json: {
        available: true,
        grouping_available: true,
        items: [
          {
            video_id: video,
            duration_ms: 8000,
            tracks: [track],
            job: null,
            title: "Fixture",
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/voice/samples", (r) => r.fulfill({ json: {} }));
  await page.route("**/search", (r) =>
    r.fulfill({ json: { tracks: { items: [clip], more: false } } }),
  );
  await page.getByRole("link", { name: "Faces & voices" }).click();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  let release!: () => void;
  const hold = new Promise<void>((res) => (release = res));
  await page.route("**/api/v1/session", async (route) => {
    const response = await route.fetch();
    const session = await response.json();
    for (const member of session.memberships)
      member.generation = crypto.randomUUID();
    await hold;
    await route.fulfill({ response, json: session });
  });
  const identity = page.locator(".track-identity");
  await page.locator(".track-result .clip-trigger").click();
  await page.getByRole("button", { name: "Close clip" }).click();
  await identity.locator("summary").click();
  await expect(identity.getByRole("button", { name: "Copy ID" })).toBeVisible();

  const checked = page.waitForResponse("**/tracks/voice");
  release();
  await checked;
  await expect(identity.getByRole("button", { name: "Copy ID" })).toBeVisible();
  await identity.locator("summary").click();
  await expect(identity.getByRole("button", { name: "Copy ID" })).toBeHidden();
});
