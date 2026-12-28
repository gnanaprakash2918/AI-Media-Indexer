import { test, expect, type Page } from "@playwright/test";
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
  await page.getByRole("button", { name: "Clip details", exact: true }).click();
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

test("cross-video matches wait for review and only save the selected groups", async ({
  page,
}) => {
  await enter(page);
  const items = ["First", "Second", "Third"].map((title) => {
    const id = crypto.randomUUID();
    return {
      video_id: crypto.randomUUID(),
      title,
      duration_ms: 8000,
      job: null,
      tracks: [
        {
          id,
          group_id: id,
          label: "Face 1",
          original: "Face 1",
          state: "estimated",
          first_ms: 500,
          count: 1,
          revision: 0,
        },
      ],
    };
  });
  await page.route("**/tracks/face", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        items,
      },
    }),
  );
  await page.route("**/tracks/face/samples", (route) =>
    route.fulfill({ json: {} }),
  );
  await page.route("**/tracks/voice/names", (route) =>
    route.fulfill({ json: [] }),
  );
  const preview = (index: number) => ({
    index,
    start_ms: 500,
    end_ms: 1900,
    at: 600,
    box: [0.1, 0.2, 0.4, 0.5],
  });
  let scans = 0;
  await page.route("**/tracks/face/name-matches", (route) => {
    scans++;
    expect(route.request().postDataJSON().groups).toHaveLength(3);
    expect(route.request().postDataJSON()).not.toHaveProperty("label");
    return route.fulfill({
      json: { anchor: preview(0), items: [preview(2), preview(1)] },
    });
  });
  const writes: unknown[] = [];
  await page.route("**/tracks/face/confirm-name", (route) => {
    writes.push(route.request().postDataJSON());
    return route.fulfill({ status: 204 });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  const open = page.getByRole("button", { name: "Label Face 1", exact: true });
  await open.click();
  const dialog = page.getByRole("dialog");
  const input = dialog.getByLabel("Name", { exact: true });
  await input.fill("River");
  expect(scans).toBe(0);
  const find = dialog.getByRole("button", {
    name: "Find matches in other videos",
  });
  await find.click();
  const second = dialog.getByRole("checkbox", { name: /Second/ });
  const third = dialog.getByRole("checkbox", { name: /Third/ });
  await expect(third).not.toBeChecked();
  await second.check();
  await input.fill("River B");
  await expect(dialog.getByRole("checkbox")).toHaveCount(0);
  expect(writes).toHaveLength(0);
  await find.click();
  await third.check();
  await expect(second).not.toBeChecked();
  await page.setViewportSize({ width: 360, height: 740 });
  expect(
    await dialog.evaluate((node) => node.scrollWidth <= node.clientWidth),
  ).toBe(true);
  await dialog.getByRole("button", { name: "Save in 2 videos" }).click();
  await expect(dialog).toHaveCount(0);
  expect(writes).toEqual([
    {
      decision: "reviewed_local_nonpersonal",
      label: "River B",
      groups: [items[0], items[2]].map(({ video_id, tracks: [track] }) => ({
        video_id,
        group_id: track.group_id,
        members: [{ id: track.id, revision: 0 }],
      })),
    },
  ]);
});

async function mockFaceTracks(page: Page, method = () => "face_dbscan_edge") {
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
        grouping_method: method() || undefined,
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
}

test("the cluster editor shares voice names across fields and keeps naming available offline", async ({
  page,
}) => {
  await mockFaceTracks(page);
  let requests = 0;
  await page.route("**/tracks/voice/names", (route) => {
    requests++;
    return requests === 1
      ? route.fulfill({ json: ["Alex Rivera", "ALEX RIVERA", "Nora", "Sam"] })
      : route.fulfill({ status: 503 });
  });
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await button("Clip details").click();
  // Simulate a reviewer tabbing into the first field before the next paint.
  await page.evaluate(() => {
    const observer = new MutationObserver(() => {
      const field = document.querySelector<HTMLInputElement>(
        ".cluster-editor [data-name-field]",
      );
      if (!field) return;
      observer.disconnect();
      field.focus();
    });
    observer.observe(document.body, { childList: true, subtree: true });
  });
  await button("Manage clusters").click();
  const first = page.getByLabel("Name cluster Face 1");
  await page.evaluate(
    () =>
      new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
  );
  await expect(first).toBeFocused();
  await first.fill("ale");
  const options = page.getByRole("listbox").getByRole("option");
  await expect(options).toHaveCount(1);
  await options.first().click();
  await expect(first).toHaveValue("Alex Rivera");
  await first.press("Enter");
  const second = page.getByLabel("Name cluster Face 2");
  await expect(second).toBeFocused();
  await expect(options).toHaveCount(2);
  await second.fill("no");
  await second.press("ArrowDown");
  await second.press("Enter");
  await expect(second).toHaveValue("Nora");
  const create = page.getByLabel("New cluster name");
  await create.fill("sam");
  await options.first().click();
  await expect(create).toHaveValue("Sam");
  expect(requests).toBe(1);
  await button("Close cluster editor").click();
  const unavailable = page.waitForResponse("**/tracks/voice/names");
  await button("Manage clusters").click();
  await unavailable;
  await first.fill("Alex");
  await expect(first).toHaveValue("Alex");
  await expect(page.getByRole("listbox")).toHaveCount(0);
});

test("automatic grouping waits only on busy, diagnoses stale services and never replays failed writes", async ({
  page,
}) => {
  let method = "";
  await mockFaceTracks(page, () => method);
  const results: [number, string][] = [
    [429, ""],
    [503, "process"],
    [409, "playback"],
    [504, ""],
    [500, "private provider error"],
    [404, ""],
    [200, ""],
  ];
  const keys: string[] = [];
  await page.route("**/tracks/face/auto-group", (route) => {
    const [status, issue] = results.shift()!;
    keys.push(route.request().headers()["idempotency-key"]);
    return route.fulfill({
      status,
      headers: { "X-Grouping-Issue": issue },
      json:
        status === 200
          ? { groups: 1, members: 2 }
          : { detail: "private provider error" },
    });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await expect(page.getByText(/uses older face grouping/)).toBeVisible();
  method = "face_dbscan_edge";
  await page.getByRole("button", { name: "Recheck API" }).click();
  await expect(page.getByText(/uses older face grouping/)).toHaveCount(0);
  const run = page.getByRole("button", { name: "Cluster Faces" });
  await run.click();
  await expect(page.getByText(/Waiting for another comparison/)).toBeVisible();
  const error = page.locator(".cluster-feedback[role=alert]");
  await expect(error).toContainText("stopped before finishing");
  await expect(error).toContainText("HTTP 503");
  expect(keys[0]).toBeTruthy();
  expect(keys[1]).toEqual(keys[0]);
  for (const text of [
    "playback copy",
    "timed out",
    "restart the API",
    "check access",
  ]) {
    await run.click();
    await expect(error).toContainText(text);
    await expect(error).not.toContainText("private provider error");
  }
  await run.click();
  await expect(
    page.getByText("Grouped 2 tracks into 1 cluster."),
  ).toBeVisible();
  await expect(error).toHaveCount(0);
  expect(new Set(keys).size).toEqual(6);
  expect(results).toHaveLength(0);
});

test("leaving Faces cancels a pending automatic grouping retry", async ({
  page,
}) => {
  await mockFaceTracks(page);
  let calls = 0;
  await page.route("**/tracks/face/auto-group", (route) => {
    calls++;
    return route.fulfill({ status: 429 });
  });
  await page.route("**/tracks/voice", (route) =>
    route.fulfill({
      json: { items: [], available: true, grouping_available: true },
    }),
  );
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await page.clock.install();
  await page.getByRole("button", { name: "Cluster Faces" }).click();
  await expect(page.getByText(/Waiting for another comparison/)).toBeVisible();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  await expect(page.getByText(/Waiting for another comparison/)).toHaveCount(0);
  await page.clock.fastForward(5000);
  expect(calls).toEqual(1);
});

test("busy face suggestions retry and a failed model can be retried in place", async ({
  page,
}) => {
  await mockFaceTracks(page);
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
  await page.getByRole("button", { name: "Clip details", exact: true }).click();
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
      await button("Clip details").click();
      await expect(button("Group similar")).toBeVisible();
      await button("Group similar").click();
      await expect(button("Select all matches")).toBeVisible();
      expect(compared).toBe(1);
      await button("Select all matches").click();
      const other = kind === "face" ? "voice" : "face";
      await page.route("**/tracks/" + other + "/names", (route) =>
        route.fulfill({ json: ["Reviewed"] }),
      );
      await button("Group selected tracks").click();
      await expect(page.getByText("10 tracks selected")).toBeVisible();
      const name = page.getByLabel("Group name", { exact: true });
      await name.fill("review");
      await page.getByRole("listbox").getByRole("option").click();
      await expect(name).toHaveValue("Reviewed");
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
  await page.getByRole("button", { name: "Clip details", exact: true }).click();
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

test("Face Gallery labels one track, zooms, merges and rechecks the affected cluster", async ({
  page,
}) => {
  await enter(page);
  const video = crypto.randomUUID();
  const tracks = [1, 2, 3, 4].map((n) => ({
    id: crypto.randomUUID(),
    group_id: crypto.randomUUID(),
    label: n === 1 ? "Morgan" : "Face " + n,
    original: "Face " + n,
    count: 1,
    revision: n === 1 ? 1 : 0,
    state: "estimated",
    first_ms: n * 1000,
  }));
  await page.route("**/tracks/face", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        grouping_method: "face_dbscan",
        items: [
          {
            video_id: video,
            title: "Synthetic",
            duration_ms: 9000,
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
  await page.route("**/tracks/face/clusters", (route) => {
    const data = route.request().postDataJSON();
    expect(data.action).toBe("move");
    expect(data.selection).toEqual([{ id: tracks[1].id, revision: 0 }]);
    expect(data.destination).toEqual(tracks[0].group_id);
    tracks[1].group_id = tracks[0].group_id;
    tracks[1].label = "Morgan";
    tracks[1].revision = 1;
    return route.fulfill({
      json: { group_id: tracks[0].group_id, label: "Morgan" },
    });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await expect(
    page.getByRole("heading", { name: "Face Gallery" }),
  ).toBeVisible();
  await button("Unresolved (3)").click();
  await expect(page.locator(".map-faces article")).toHaveCount(3);
  await button("Zoom Face 2").click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  let requests = 0;
  await page.route("**/videos/" + video + "/tracks/voice/names", (route) => {
    requests++;
    return route.fulfill({ json: ["Alex Rivera", "Morgan", "Sam"] });
  });
  await button("Label Face 2").click();
  const name = page.getByLabel("Name", { exact: true });
  await name.fill("a");
  await expect(page.getByRole("listbox")).toBeVisible();
  await button("Save").click({ trial: true });
  await page.setViewportSize({ width: 360, height: 640 });
  await button("Cancel").click({ trial: true });
  await name.fill("rIv");
  const choices = page.getByRole("dialog").getByRole("option");
  await expect(choices).toHaveCount(1);
  await expect(choices.first()).toContainText("Alex Rivera");
  await expect(choices.first()).toContainText("Voice name");
  await name.press("ArrowDown");
  await name.press("Enter");
  await expect(name).toHaveValue("Alex Rivera");
  await expect(button("Save")).toBeVisible();
  await name.fill("a");
  await name.press("Escape");
  await expect(name).toHaveValue("a");
  await expect(page.getByRole("listbox")).toHaveCount(0);
  await name.fill("mor");
  await expect(choices).toHaveCount(1);
  await expect(choices.first()).toContainText("Merge faces");
  await choices.first().click();
  await expect(name).toHaveValue("Morgan");
  expect(requests).toBe(1);
  await button("Merge").click();
  await button("Named (2)").click();
  await expect(page.locator(".map-faces article")).toHaveCount(2);
  await button("Single tracks (2)").click();
  await expect(page.locator(".map-faces article")).toHaveCount(2);
  await button("Grouped (1)").click();
  expect(
    await button("Grouped (1)").evaluate(
      (el) => el.scrollWidth <= el.clientWidth,
    ),
  ).toBe(true);
  await expect(page.locator(".map-clusters > article")).toHaveCount(1);
  await expect(page.getByText(/4 face tracks. 2 in 1 group/)).toBeVisible();
  const cluster = page.locator(".map-expand").first();
  const faces = cluster.locator(".map-face");
  await expect(faces).toHaveCount(2);
  await page.mouse.move(0, 0);
  await expect(faces.last()).toHaveCSS("translate", "8px");
  await cluster.press("Enter");
  await expect(cluster).toHaveAttribute("aria-expanded", "true");
  await expect(faces.last()).toHaveCSS("translate", "16px -3px");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(faces.last()).toHaveCSS("transition-duration", "0s");
  await expect(page.locator(".map-members article")).toHaveCount(2);
  await page.locator(".map-star").first().click();
  await expect(page.locator(".map-star").first()).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.screenshot({
    path: "../../.local/screens/mapping-clusters.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 375, height: 770 });
  await button("All tracks (4)").click();
  expect(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
  ).toBeTruthy();
  await button("Delete Face 3").click();
  await button("Cancel").click();
  await expect(page.locator(".map-faces article")).toHaveCount(4);
});
test("voice segments use the same group label and exclude unassigned audio from the group count", async ({
  page,
}) => {
  await enter(page);
  const video = crypto.randomUUID();
  const group = crypto.randomUUID();
  const tracks = ["Voice 1", "Voice 7", "Unassigned"].map((label, i) => ({
    id: crypto.randomUUID(),
    group_id: i < 2 ? group : crypto.randomUUID(),
    label,
    original: label,
    count: 1,
    revision: i < 2 ? 1 : 0,
    automatic: i < 2,
    state: i < 2 ? "estimated" : "uncertain",
    first_ms: i * 3000,
  }));
  await page.route("**/tracks/voice", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        grouping_method: "wespeaker",
        items: [
          {
            video_id: video,
            title: "Synthetic call",
            duration_ms: 9000,
            tracks,
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/voice/samples", (route) =>
    route.fulfill({ json: {} }),
  );
  await page.route("**/search", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({
          json: {
            tracks: {
              items: tracks.map((track) => ({
                ...track,
                kind: "voice",
                fragment_id: crypto.randomUUID(),
                video_id: video,
                title: "Synthetic call",
                start_ms: track.first_ms,
                end_ms: track.first_ms + 2000,
              })),
              more: false,
            },
          },
        })
      : route.continue(),
  );
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  const table = page.getByRole("table", { name: "Voice segments" });
  await expect(table.locator(".map-id")).toHaveText(["Voice 1", "Voice 1"]);
  await expect(table.getByText("Unassigned", { exact: true })).toBeVisible();
  await expect(
    page.getByText(/2 tracks in 1 voice group.*1 unassigned segment/),
  ).toBeVisible();
  await page.getByRole("button", { name: "Clusters (1)", exact: true }).click();
  await expect(page.locator(".map-expand")).toHaveCount(1);
  await page.getByRole("button", { name: "Clip details", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "1 voice group" }),
  ).toBeVisible();
});

test("Voice Intelligence edits one turn and presents the same audio under its speaker", async ({
  page,
}) => {
  await enter(page);
  const video = crypto.randomUUID();
  const track = {
    id: crypto.randomUUID(),
    group_id: crypto.randomUUID(),
    label: "Voice 1",
    original: "Voice 1",
    count: 2,
    revision: 0,
    state: "estimated",
    first_ms: 0,
  };
  const items = [0, 1].map((i) => ({
    ...track,
    kind: "voice",
    fragment_id: crypto.randomUUID(),
    video_id: video,
    title: "Synthetic call",
    start_ms: i * 3000,
    end_ms: i * 3000 + 2000,
  }));
  await page.route("**/tracks/voice", (route) =>
    route.fulfill({
      json: {
        available: true,
        grouping_available: true,
        grouping_method: "wespeaker",
        items: [
          {
            video_id: video,
            title: "Synthetic call",
            duration_ms: 9000,
            tracks: [track],
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/voice/samples", (route) =>
    route.fulfill({ json: {} }),
  );
  await page.route("**/search", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({ json: { tracks: { items, more: false } } })
      : route.continue(),
  );
  let removed = false;
  await page.route("**/tracks/voice/remove-member", (route) => {
    expect(route.request().postDataJSON()).toEqual({
      member: { id: track.id, revision: 0 },
      fragment_id: items[1].fragment_id,
      decision: "remove_indexed_member",
    });
    removed = true;
    items.pop();
    track.count = 1;
    return route.fulfill({ status: 204 });
  });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Voice Intelligence" }),
  ).toBeVisible();
  await expect(page.locator(".map-table .clip-trigger")).toHaveCount(2);
  await page.screenshot({
    path: "../../.local/screens/mapping-voices.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Clusters (1)", exact: true }).click();
  await page.locator(".map-expand").first().click();
  await expect(page.locator(".map-table tbody tr")).toHaveCount(2);
  await page
    .getByRole("button", { name: "Delete Voice 1", exact: true })
    .last()
    .click();
  await page.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "All Segments (1)" }),
  ).toBeVisible();
  expect(removed).toBeTruthy();
  await expect(page.locator(".map-table tbody tr")).toHaveCount(1);
});

test("many face tracks open on repeated groups and keep single observations available", async ({
  page,
}) => {
  await enter(page);
  const video = crypto.randomUUID();
  const identities = Array.from({ length: 32 }, () => crypto.randomUUID());
  const tracks = Array.from({ length: 320 }, (_, i) => ({
    id: crypto.randomUUID(),
    group_id: i < 192 ? identities[i % 32] : crypto.randomUUID(),
    first_ms: i * 1200,
    label: i < 192 ? "Face " + ((i % 32) + 1) : "Face " + (i + 1),
    original: "Face " + (i + 1),
    state: "estimated",
    count: 1,
    revision: i < 192 ? 1 : 0,
    automatic: i < 192 && i % 32 !== 0,
  }));
  await page.route("**/tracks/face", (r) =>
    r.fulfill({
      json: {
        available: true,
        grouping_available: true,
        grouping_method: "face_query_decompose",
        items: [
          {
            video_id: video,
            title: "Synthetic crowd",
            duration_ms: 480000,
            tracks,
            job: null,
          },
        ],
      },
    }),
  );
  await page.route("**/tracks/face/samples", (r) => r.fulfill({ json: {} }));
  await page.route("**/tracks/face/auto-group", (r) =>
    r.fulfill({
      json: {
        groups: 0,
        members: 0,
        compared: 307,
        model: "ArcFace + HDBSCAN",
        primary: 32,
      },
    }),
  );
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  const btn = (name: string) => page.getByRole("button", { name, exact: true });
  await expect(btn("Grouped (32)")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".map-clusters > article")).toHaveCount(24);
  await expect(
    page.getByText(/320 face tracks. 192 in 32 groups/),
  ).toBeVisible();
  await expect(
    page.getByText("ArcFace + HDBSCAN · EdgeFace + SFace", { exact: false }),
  ).toBeVisible();
  await btn("Single tracks (128)").click();
  await expect(page.locator(".map-faces article")).toHaveCount(24);
  await expect(btn("Label Face 193")).toBeVisible();
  await btn("All tracks (320)").click();
  await btn("Cluster Faces").click();
  await expect(
    page.getByText(/Kept 6 edited or protected tracks unchanged/),
  ).toContainText("7 without a usable face sample");
  await expect(page.getByText(/HDBSCAN found 32 initial groups/)).toBeVisible();
  await expect(btn("Grouped (32)")).toHaveAttribute("aria-pressed", "true");
  await expect(btn("Suggest face groups")).toBeVisible();
  await page.screenshot({ path: "../../.local/screens/grouped-recording.png" });
});
