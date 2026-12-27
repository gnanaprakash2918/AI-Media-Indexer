import { test, expect } from "@playwright/test";
import { enter } from "./studio";

for (const framesOnly of [true, false]) {
  const label = framesOnly ? "Video frames" : "All media";
  test(
    label + " can inspect every sample when only one scene was selected",
    async ({ page }) => {
      await enter(page);
      await page.getByRole("link", { name: "Search", exact: true }).click();
      if (framesOnly)
        await page.getByRole("button", { name: label, exact: true }).click();
      const picker = page.getByRole("combobox", {
        name: "Recording",
        exact: true,
      });
      const video_id = (await picker
        .locator("option")
        .nth(1)
        .getAttribute("value"))!;
      await picker.selectOption(video_id);
      const calls: {
        individual_frames?: boolean;
        bulk?: boolean;
        cursor?: string;
        query: string;
        video_id?: string;
        filters?: { video_ids: string[] };
      }[] = [];
      await page.route(
        framesOnly ? "**/search/frames" : "**/search",
        (route) => {
          const request = route.request().postDataJSON();
          calls.push(request);
          const expanded = !!request.individual_frames;
          const next_cursor = expanded && !request.cursor ? "rest" : null;
          const visual = {
            frame_count: 3,
            individual_frames: expanded,
            items: (request.cursor ? [200, 300] : [100]).map((start_ms) => ({
              video_id,
              start_ms,
              clip_start_ms: 0,
              end_ms: 4000,
              match_end_ms: start_ms,
              title: "One continuous shot",
              visual_group: 0,
              score: 0.23,
            })),
          };
          return route.fulfill({
            json: framesOnly
              ? { ...visual, next_cursor }
              : {
                  next_cursor,
                  state: "complete",
                  items: [],
                  citations: [],
                  run_id: "scan",
                  retrieval: { items: [], missing: [], visual },
                },
          });
        },
      );
      const field = framesOnly
        ? page.getByLabel("Describe a scene")
        : page.getByRole("textbox", { name: /Search subtitles/ });
      await field.fill("a blue lantern");
      await field.press("Enter");
      const links = page.getByRole("link", { name: /One continuous shot/ });
      await expect(links).toHaveCount(1);
      const toggle = page.getByLabel("Show individual frames");
      await toggle.check({ timeout: 4000 });
      await page
        .getByRole("button", {
          name: framesOnly ? "Load all frames" : "Load all matches",
        })
        .click({ timeout: 4000 });
      await expect(links).toHaveCount(3);
      await expect(links.last()).toHaveAttribute("href", /review\?at=300$/);
      await toggle.uncheck();
      await expect(links).toHaveCount(1);
      expect(calls.map((c) => !!c.individual_frames)).toEqual([
        false,
        true,
        true,
        false,
      ]);
      expect(calls[2].bulk).toBe(true);
      for (const c of calls) {
        expect(c.query).toBe("a blue lantern");
        expect(c.video_id ?? c.filters?.video_ids[0]).toBe(video_id);
      }
    },
  );
}

test("continuations retain earlier matches, use submitted scope and discard stale evidence", async ({
  page,
}) => {
  await enter(page);
  const href = await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .getAttribute("href");
  const video_id = href!.split("/video/")[1].split("/")[0];
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  const requests: { query: string; cursor?: string; bulk?: boolean }[] = [];
  let release!: () => void;
  const waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/search", async (route) => {
    const request = route.request().postDataJSON();
    requests.push(request);
    if (request.cursor && request.query === "pause") await waiting;
    if (request.cursor && request.query === "expired")
      return route.fulfill({
        status: 409,
        json: { detail: "Library changed" },
      });
    const index = request.cursor === "last" ? 3 : request.cursor ? 2 : 1;
    const more = request.query === "every" && index === 2;
    const id = "cue-" + index;
    const hit = {
      id,
      video_id,
      title: "Recording " + index,
      start_ms: index * 1000,
      end_ms: index * 1000 + 500,
      excerpt: "Lantern number " + index,
      language: "en",
      channel: "subtitle",
      explanation: {
        metric: "filter",
        score: 1,
        confidence: 2,
        reason: "terms",
        signals: [],
        votes: [],
        match_score: index === 1 ? 0.82 : 0.65,
      },
    };
    return route.fulfill({
      json: {
        run_id: id,
        state: index === 1 || more ? "partial" : "complete",
        items: [hit],
        citations: [{ id, method: "demo", uncertainty_ms: 0 }],
        next_cursor: index === 1 ? "next" : more ? "last" : null,
      },
    });
  });
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill("lantern");
  await box.press("Enter");
  const more = page.getByRole("button", { name: "Load more matches" });
  await expect(page.getByText("Match 82/100", { exact: true })).toBeVisible();
  await more.click({ timeout: 5000 });
  await expect(page.getByText("Match 65/100", { exact: true })).toBeVisible();
  await expect(page.locator(".match-card")).toHaveCount(2);
  await expect(more).toHaveCount(0);
  expect(requests[1]).toEqual({ ...requests[0], cursor: "next" });
  expect(requests[1].bulk).toBeUndefined();
  await box.fill("every");
  await expect(page.locator(".match-card")).toHaveCount(0);
  await box.press("Enter");
  await page
    .getByRole("button", { name: "Load all matches" })
    .click({ timeout: 5000 });
  await expect(page.locator(".match-card")).toHaveCount(3);
  await expect(more).toHaveCount(0);
  expect(
    requests.filter((r) => r.query === "every").map((r) => r.bulk),
  ).toEqual([undefined, true, true]);
  await box.fill("pause");
  await box.press("Enter");
  await page
    .getByRole("button", { name: "Load all matches" })
    .click({ timeout: 5000 });
  await page
    .getByRole("button", { name: "Stop loading", exact: true })
    .click({ timeout: 5000 });
  release();
  await expect(more).toBeEnabled();
  await expect(page.locator(".match-card")).toHaveCount(1);
  await box.fill("expired");
  await box.press("Enter");
  await more.click({ timeout: 5000 });
  await expect(page.getByText(/search again/i).first()).toBeVisible();
  await expect(page.locator(".match-card")).toHaveCount(0);
});

test("clip search can continue past an entire rejected batch", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Video clips", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  await page.route("**/search/clips", (route) => {
    const last = route.request().postDataJSON().cursor === "after-eight";
    return route.fulfill({
      json: {
        clip_count: 9,
        checked: last ? 1 : 8,
        model: "demo",
        items: last
          ? [
              {
                video_id,
                start_ms: 500,
                clip_start_ms: 500,
                end_ms: 2800,
                title: "Ninth window",
                score: 0.76,
              },
            ]
          : [],
        next_cursor: last ? null : "after-eight",
      },
    });
  });
  const field = page.getByLabel("Describe an action");
  await field.fill("opening a book");
  await field.press("Enter");
  const more = page.getByRole("button", { name: "Check more clips" });
  await more.click({ timeout: 5000 });
  await expect(page.getByText(/9 checked/)).toBeVisible();
  await expect(page.getByText("Ninth window")).toBeVisible();
  await expect(more).toHaveCount(0);
});

test("frame continuations preserve grouped samples for individual review", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Video frames", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  await page.route("**/search/frames", (route) => {
    const last = route.request().postDataJSON().cursor === "more";
    return route.fulfill({
      json: {
        frame_count: 2,
        items: [
          {
            video_id,
            start_ms: last ? 4500 : 500,
            clip_start_ms: 0,
            end_ms: last ? 5500 : 4000,
            title: "Lantern frame",
            score: last ? 0.57 : 0.7,
          },
        ],
        next_cursor: last ? null : "more",
      },
    });
  });
  const field = page.getByLabel("Describe a scene");
  await field.fill("light at night");
  await field.press("Enter");
  const more = page.getByRole("button", { name: "Load more frames" });
  await more.click({ timeout: 5000 });
  await expect(more).toHaveCount(0);
  await expect(page.getByText("Lantern frame")).toHaveCount(1);
  await page.getByLabel("Show individual frames").check({ timeout: 5000 });
  await expect(page.getByText("Lantern frame")).toHaveCount(2);
});

test("rapid returns keep separate playable timestamps across frame pages", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Video frames", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  await page.route("**/search/frames", (route) => {
    const last = Boolean(route.request().postDataJSON().cursor);
    return route.fulfill({
      json: {
        frame_count: 3,
        items: (last ? [1700] : [100, 800]).map((at) => ({
          video_id,
          start_ms: at,
          visual_group: at,
          match_end_ms: at,
          clip_start_ms: 0,
          end_ms: 4000,
          title: "Returning subject",
          score: 0.5,
        })),
        next_cursor: last ? null : "more",
      },
    });
  });
  const field = page.getByLabel("Describe a scene");
  await field.fill("a red circle");
  await field.press("Enter");
  await page.getByRole("button", { name: "Load more frames" }).click();
  const links = page.getByRole("link", { name: /Returning subject/ });
  await expect(links).toHaveCount(3);
  for (const [i, at] of [100, 800, 1700].entries())
    await expect(links.nth(i)).toHaveAttribute(
      "href",
      new RegExp("review\\?at=" + at + "$"),
    );
});

test("Accurate separates uncited clips and opens the full Fast ranking", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  const hit = (reference: number) => ({
    video_id,
    reference,
    title: "Lantern " + reference,
    channel: "subtitle",
    start_ms: reference * 1000,
    end_ms: reference * 1000 + 700,
    excerpt: "Blue lamp " + reference,
    matches: { transcript: { at: reference * 1000, score: 0.6 } },
    explanation: {
      confidence: 2,
      metric: "fusion",
      score: 0.02,
      match_score: 0.9 - 0.1 * reference,
      reason: "terms",
      signals: [],
      votes: [],
    },
  });
  await page.route("**/search", (route) => {
    const { mode, cursor } = route.request().postDataJSON();
    const results =
      mode === "accurate"
        ? {
            agent: {
              strategy: "caption",
              state: "grounded",
              limitations: [],
              steps: [{ tool: "verify", count: 2, result: "supported" }],
              items: [hit(1)],
              alternatives: [hit(2)],
              answer: { citation: 1, kind: "extract", text: "Blue lamp 1" },
            },
          }
        : {
            retrieval: {
              items: [hit(cursor ? 2 : 1)],
              missing: [],
              has_more: !cursor,
            },
            next_cursor: cursor ? null : "next",
          };
    return route.fulfill({
      json: { state: "complete", items: [], citations: [], ...results },
    });
  });
  await page.getByLabel("Mode", { exact: true }).selectOption("accurate");
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill("When is the blue lamp mentioned?");
  await box.press("Enter");
  await expect(
    page.getByRole("link", { name: "Review source 1" }),
  ).toBeVisible();
  await expect(page.getByText("Blue lamp 2")).toBeHidden();
  await page.getByText(/Other candidate clips/).click({ timeout: 5000 });
  await expect(page.getByText("Blue lamp 2")).toBeVisible();
  await page
    .getByRole("button", { name: "Review all candidates in Fast" })
    .click({ timeout: 5000 });
  await page
    .getByRole("button", { name: "Load more matches" })
    .click({ timeout: 5000 });
  await expect(page.locator(".search-page .match-score")).toHaveText([
    "Match 80/100",
    "Match 70/100",
  ]);
});
