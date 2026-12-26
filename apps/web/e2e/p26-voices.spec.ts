import { expect, test } from "@playwright/test";
import { enter } from "./studio";

test("name a whole voice, find its clips and filter the transcript", async ({
  page,
}) => {
  const video = crypto.randomUUID();
  const group = crypto.randomUUID();
  const members = ["Voice 1", "Voice 7"].map((original, i) => ({
    id: crypto.randomUUID(),
    original,
    label: original,
    group_id: group,
    revision: i + 2,
    count: 1,
    state: "estimated",
    first_ms: i * 3000,
  }));
  const other = {
    ...members[0],
    id: crypto.randomUUID(),
    group_id: crypto.randomUUID(),
    label: "River",
  };
  const unassigned = {
    ...other,
    id: crypto.randomUUID(),
    group_id: crypto.randomUUID(),
    label: "Unassigned",
    state: "uncertain",
  };
  const second = crypto.randomUUID();
  await page.route("**/tracks/voice", (r) =>
    r.fulfill({
      json: {
        available: true,
        grouping_available: false,
        items: [
          {
            video_id: video,
            title: "Morning show",
            duration_ms: 9000,
            tracks: [...members, unassigned],
            job: null,
          },
          {
            video_id: second,
            title: "Evening show",
            duration_ms: 9000,
            tracks: [other],
            job: null,
          },
        ],
      },
    }),
  );
  let edit;
  await page.route("**/videos/" + video + "/tracks/face/names", (r) =>
    r.fulfill({ json: ["River", "Robin"] }),
  );
  await page.route("**/tracks/voice/labels", (r) => {
    edit = r.request().postDataJSON();
    members.forEach((t) => {
      t.label = "River";
      t.revision++;
    });
    return r.fulfill({ json: { group_id: group } });
  });
  const requests: { query: string; filters: unknown; offset: number }[] = [];
  await page.route("**/search", (r) => {
    if (r.request().method() !== "POST") return r.continue();
    const body = r.request().postDataJSON();
    requests.push(body);
    const items = members.map((t) => ({
      ...t,
      kind: "voice",
      fragment_id: crypto.randomUUID(),
      video_id: video,
      title: "Morning show",
      start_ms: t.first_ms,
      end_ms: t.first_ms + 2000,
      excerpt: t === members[0] ? "train" : "noon",
    }));
    return r.fulfill({
      json: {
        tracks: {
          items: body.query === "voice" ? items : items.slice(0, 1),
          more: false,
        },
      },
    });
  });
  await enter(page);
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await page.getByRole("link", { name: "Faces & voices", exact: true }).click();
  await button("Voices").click();
  const table = page.getByRole("table", { name: "Voice segments" });
  await table
    .getByRole("button", { name: "Name voice", exact: true })
    .last()
    .click();
  await expect(page.getByRole("dialog")).toContainText("2 clips");
  const speaker = page.getByLabel("Speaker Name");
  await speaker.fill("ri");
  await page.getByRole("option", { name: /River.*Face name/ }).click();
  await expect(speaker).toHaveValue("River");
  expect(edit).toBeUndefined();
  await button("Save").click();
  await expect(
    table.getByRole("button", { name: "River", exact: true }),
  ).toHaveCount(2);
  expect(edit).toEqual({
    label: "River",
    members: members.map((t, i) => ({ id: t.id, revision: i + 2 })),
  });
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await button("Voices").click();
  const input = page.getByRole("searchbox", { name: "Search voices" });
  await expect(page.getByText("Unassigned", { exact: true })).toHaveCount(0);
  for (const term of ["7", "Voice ID 7", "Speaker 7", members[1].id, group]) {
    await input.fill(term);
    await expect(page.locator(".voice-option")).toHaveText([/Morning show/]);
  }
  await input.fill("riVer");
  await expect(page.locator(".voice-option")).toHaveCount(2);
  await input.press("Enter");
  await expect(page.locator(".voice-option")).toHaveCount(2);
  for (const width of [320, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
    if (width === 320)
      await page.screenshot({
        path: "../../.local/screens/voices-320.png",
        fullPage: true,
      });
  }
  await page
    .locator(".voice-option")
    .filter({ hasText: "Morning show" })
    .getByRole("button", { name: /Find clips/ })
    .click();
  await expect(page.locator(".track-result")).toHaveCount(2);
  const phrase = page.getByRole("searchbox", { name: "Transcript words" });
  await phrase.fill("train");
  await phrase.press("Enter");
  await expect(page.locator(".track-result")).toHaveCount(1);
  expect(requests.at(-1)).toMatchObject({
    query: "voice with train",
    offset: 0,
    filters: { channels: ["voice"], video_ids: [video], group_id: group },
  });
  expect(page.url()).not.toContain("River");
  expect(page.url()).not.toContain(group);
});

test("new groups appear after indexing and duplicate names require a merge", async ({
  page,
}) => {
  const video = crypto.randomUUID();
  const tracks = ["Voice 1", "River"].map((label, i) => ({
    id: crypto.randomUUID(),
    original: "Voice " + (i + 1),
    label,
    group_id: crypto.randomUUID(),
    revision: i,
    count: 1,
    state: "estimated",
    first_ms: i * 3000,
  }));
  let ready = false;
  await page.route("**/tracks/voice", (route) =>
    route.fulfill({
      json: {
        available: true,
        items: [
          {
            video_id: video,
            title: "Synthetic interview",
            duration_ms: 9000,
            tracks: ready ? tracks : [],
            job: { id: video, state: ready ? "committed" : "running" },
          },
        ],
      },
    }),
  );
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  await expect(page.getByText(/Separating voices/)).toBeVisible();
  ready = true;
  await page.getByRole("button", { name: "Name voice", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByLabel("Speaker Name").fill("river");
  await expect(dialog).toContainText(/Saving will merge/);
  await expect(dialog.getByRole("button", { name: "Merge" })).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Save" })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(page.locator(".voice-option")).toHaveCount(2);
});

test("viewers search by saved name without requesting the review catalog", async ({
  page,
}) => {
  await page.route(/\/api\/v1\/(local\/)?session$/, async (route) => {
    const response = await route.fetch();
    if (!response.ok()) return route.fulfill({ response });
    const data = await response.json();
    await route.fulfill({
      response,
      json: {
        ...data,
        memberships: [
          { ...data.memberships[0], role: "viewer", actions: ["read"] },
        ],
      },
    });
  });
  let reviews = 0;
  await page.route("**/tracks/voice", (r) => {
    reviews++;
    return r.abort();
  });
  let request;
  await page.route("**/search", (r) => {
    if (r.request().method() !== "POST") return r.continue();
    request = r.request().postDataJSON();
    return r.fulfill({ json: { tracks: { items: [], more: false } } });
  });
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Voices", exact: true }).click();
  const input = page.getByRole("searchbox", { name: "Search voices" });
  await input.fill("River");
  await input.press("Enter");
  await expect(page.getByText(/No matching indexed clips/)).toBeVisible();
  expect(request).toMatchObject({
    query: "voice named River",
    filters: { channels: ["voice"], video_ids: [] },
  });
  expect(reviews).toBe(0);
  await expect(page.getByRole("button", { name: /name voice/i })).toHaveCount(
    0,
  );
  await expect(page.getByRole("link", { name: "Faces & voices" })).toHaveCount(
    0,
  );
  expect(page.url()).not.toContain("River");
});
