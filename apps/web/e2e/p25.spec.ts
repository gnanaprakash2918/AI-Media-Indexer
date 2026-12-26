import { test, expect, type Page } from "@playwright/test";
import { enter, indexFixture } from "./studio";

// Running P25 on its own starts with a seeded library but no P07 upload.
test.beforeAll(async ({ request }) => {
  test.setTimeout(90000);
  const session = await request.post("/api/v1/local/session", {
    headers: { "X-Indexer": "1" },
  });
  await expect(session).toBeOK();
  const { memberships } = await session.json();
  const videos = await request.get(
    `/api/v1/libraries/${memberships[0].id}/videos`,
  );
  await expect(videos).toBeOK();
  const { items } = await videos.json();
  if (!items.some((item: { title: string }) => item.title === "lantern.mp4"))
    indexFixture();
});

test("job polling sleeps in a hidden tab and refreshes on return", async ({
  page,
}) => {
  await page.clock.install();
  // A replayed job event is independent of the polling timer under test.
  await page.route("**/events", (route) => route.fulfill({ status: 204 }));
  let loads = 0;
  await page.route("**/jobs?*", (route) => {
    loads++;
    return route.fulfill({ json: { items: [], by_video: true } });
  });
  await enter(page);
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await expect(page.getByRole("button", { name: "Finished" })).toBeVisible();
  await expect.poll(() => loads).toBe(1);
  const hide = (hidden: boolean) =>
    page.evaluate((value) => {
      Object.defineProperty(document, "hidden", { configurable: true, value });
      document.dispatchEvent(new Event("visibilitychange"));
    }, hidden);
  await hide(true);
  await page.clock.fastForward(15000);
  await page.evaluate(async () => (await fetch("/health/live")).ok);
  expect(loads).toBe(1);
  await hide(false);
  await expect.poll(() => loads).toBe(2);
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Recordings" })).toBeVisible();
  await hide(true);
  await hide(false);
  await page.clock.fastForward(10000);
  expect(loads).toBe(2);
});

test("reindex a silent video from the dashboard or review and follow live clip progress", async ({
  page,
}) => {
  const calls: unknown[] = [];
  await page.route("**/libraries/*/videos", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const video = body.items.find(
      (item: { title: string }) => item.title === "lantern.mp4",
    );
    await route.fulfill({
      response,
      json: {
        ...body,
        items: [{ ...video, can_reindex: true, clip_count: 0, cue_count: 0 }],
      },
    });
  });
  await page.route("**/videos/*/playback", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: {
        ...(await response.json()),
        local_retrieval: true,
        clip_count: 0,
        cue_count: 0,
      },
    });
  });
  await page.route("**/videos/*/reindex", (route) => {
    const r = route.request();
    expect(r.method()).toBe("POST");
    expect(r.headers()["idempotency-key"]).toBeTruthy();
    calls.push(r.postDataJSON());
    return calls.length === 1
      ? route.fulfill({ status: 503 })
      : route.fulfill({ status: 202, json: { job_id: "rebuild" } });
  });
  await page.route("**/jobs/rebuild", (route) =>
    route.fulfill({
      json: {
        id: "rebuild",
        stage: "embeddings",
        state: "running",
        step: "job.clips",
        title: "lantern.mp4",
        revision: 1,
        attempts: 1,
        created_at: "2026-12-19T12:00:00Z",
        frame_count: 10,
        clip_count: 0,
        measurement: { unit: "clips", count: 3, position: 8000, total: 12000 },
      },
    }),
  );
  await enter(page);
  const button = page.getByRole("button", { name: /Reindex video/ });
  await expect(button).toHaveCount(1);
  await expect(page.getByText(/0 clips/)).toBeVisible();
  for (const width of [320, 768, 1440]) {
    await page.setViewportSize({ width, height: 850 });
    await expect(button).toBeVisible();
    const bounds = await button.boundingBox();
    const remove = await page
      .getByRole("button", { name: /Delete lantern/ })
      .boundingBox();
    expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(remove!.x);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  await button.click();
  await expect(page.getByRole("alert")).toContainText(/unavailable/);
  await page.getByRole("button", { name: "Grid view" }).click();
  await button.click();
  await expect(page).toHaveURL(/\/jobs\/rebuild$/);
  await expect(page.getByText("3 clips", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Current stage progress")).toHaveAttribute(
    "value",
    "8000",
  );
  await page.goBack();
  await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .click();
  await expect(page.getByText(/0 indexed clips/)).toBeVisible();
  await page
    .getByRole("button", { name: "Reindex video", exact: true })
    .click();
  await expect(page).toHaveURL(/\/jobs\/rebuild$/);
  expect(calls).toEqual(
    Array(3).fill({
      embeddings_only: true,
      frames_only: false,
      language: "und",
    }),
  );
});

async function simulateStream(page: Page) {
  await page.addInitScript(() => {
    class Stream extends EventTarget {
      constructor() {
        super();
        window.addEventListener("test-cursor-expired", this.reset);
      }
      reset = () => this.dispatchEvent(new MessageEvent("snapshot.required"));
      close() {
        window.removeEventListener("test-cursor-expired", this.reset);
      }
    }
    Object.defineProperty(window, "EventSource", { value: Stream });
  });
}

test("ingestion updates keep search results and the clip player mounted until access changes", async ({
  page,
}) => {
  await simulateStream(page);
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const query = page.getByRole("searchbox", { name: "Search subtitles" });
  let searches = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/search"))
      searches++;
  });
  await query.fill('"Blue Lantern"');
  await query.press("Enter");
  const result = page.getByRole("link", { name: /Play moment in/ }).first();
  const input = await query.elementHandle();
  await result.click();
  const modal = page.getByRole("dialog", { name: "Clip preview" });
  await expect(modal).toBeVisible();
  const player = await modal.locator("video").elementHandle();
  let revoked = false;
  await page.route("**/api/v1/session", async (route) => {
    const response = await route.fetch();
    const session = await response.json();
    for (const member of session.memberships) {
      member.generation = crypto.randomUUID();
      if (revoked) member.epoch = String(Number(member.epoch) + 1);
    }
    await route.fulfill({ response, json: session });
  });
  async function update(trigger: () => Promise<unknown>) {
    const validation = page.waitForResponse("**/api/v1/session", {
      timeout: 5000,
    });
    await trigger();
    await (await validation).finished();
    await page.evaluate(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
  }
  const expired = () =>
    page.evaluate(() => window.dispatchEvent(new Event("test-cursor-expired")));
  await update(expired);
  await expect(modal).toBeVisible();
  expect(await player.evaluate((node) => node.isConnected)).toBe(true);
  await update(() => page.goBack());
  await expect(modal).toHaveCount(0);
  await expect(result).toBeVisible();
  expect(await input.evaluate((node) => node.isConnected)).toBe(true);
  expect(searches).toBe(1);
  revoked = true;
  await update(expired);
  await expect(query).toHaveValue("");
  await expect(result).toHaveCount(0);
});

test("an expired replay cursor revalidates access and updates jobs in place", async ({
  page,
}) => {
  await simulateStream(page);
  await enter(page);
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await expect(page.getByRole("button", { name: "Finished" })).toBeVisible();
  const finished = await page
    .getByRole("button", { name: "Finished" })
    .elementHandle();
  const session = page.waitForResponse("**/api/v1/session", { timeout: 5000 });
  const refreshed = page.waitForResponse(/\/jobs\?/, { timeout: 5000 });
  await page.evaluate(() =>
    window.dispatchEvent(new Event("test-cursor-expired")),
  );
  const [access, jobs] = await Promise.all([session, refreshed]);
  expect(access.ok() && jobs.ok()).toBeTruthy();
  await expect(page.getByRole("button", { name: "Finished" })).toHaveCount(1);
  expect(await finished.evaluate((node) => node.isConnected)).toBe(true);
});

test("Show jobs and live ingest as separate timelines", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Jobs" }).click();
  await page.getByRole("button", { name: "Finished" }).click();
  await expect(page.getByText("committed").first()).toBeVisible();
  const recording = page
    .locator(".recording-work")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await recording.getByRole("button", { name: /lantern.mp4/ }).click();
  await recording
    .getByRole("link", { name: /Subtitle indexing/ })
    .first()
    .click();
  const summary = page.getByRole("region", { name: "Job summary" });
  await expect(summary).toContainText("Total elapsed");
  await expect(summary).toContainText("Prepare playback");
  await expect(summary).toContainText("Read subtitles");
  await expect(summary).toContainText("Save playback");
  await expect(summary).toContainText("Build timeline");
  await expect(summary).toContainText("Publish to library");
  await expect(summary).not.toContainText("Whisper");
});

test("completed summary counts parallel analyses once and isolates retries and rebuilds", async ({
  page,
}) => {
  await enter(page);
  const root = new URL(page.url()).pathname;
  const time = (ms: number) =>
    new Date(Date.UTC(2026, 11, 19, 12, 0, 0, ms)).toISOString();
  const child = (stage: string, start: number, end: number) => ({
    id: stage,
    stage,
    state: "committed",
    attempts: 1,
    cue_count: 7,
    created_at: time(12000),
    started_at: time(start),
    finished_at: time(end),
  });
  const job = {
    id: "main",
    stage: "transcribe",
    title: "Workshop.mp4",
    state: "committed",
    attempts: 2,
    created_at: time(0),
    started_at: time(3000),
    finished_at: time(12000),
    frame_count: 25,
    cue_count: 8,
    clip_count: 4,
    duration_ms: 60000,
    timing: {
      queue_ms: 500,
      previous_ms: 2500,
      steps: [
        { step: "setup", duration_ms: 20 },
        { step: "job.preparing", duration_ms: 980 },
        { step: "job.analyzing", duration_ms: 4000 },
        { step: "job.embedding", duration_ms: 1000 },
        { step: "job.frames", duration_ms: 2100 },
        { step: "job.clips", duration_ms: 800 },
        { step: "job.publishing", duration_ms: 100 },
      ],
    },
    analyses: [child("face", 12500, 18000), child("voice", 13000, 21000)],
    other_stages: [child("embeddings", 50000, 90000)],
  };
  let done = false;
  await page.route("**/api/v1/libraries/*/jobs/main", (route) =>
    route.fulfill({
      json: done
        ? job
        : {
            ...job,
            analyses: [
              job.analyses[0],
              { ...job.analyses[1], state: "running", finished_at: undefined },
            ],
          },
    }),
  );
  await page.goto(root + "/jobs/main");
  const summary = page.getByRole("region", { name: "Job summary" });
  await expect(summary).toContainText("Core elapsed");
  await expect(summary).not.toContainText("Total elapsed");
  done = true;
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(summary).toContainText(/Total elapsed\s*21s/);
  await expect(summary).toContainText(/Queue wait\s*500ms/);
  await expect(summary).toContainText(/Earlier attempts and waits\s*2.5s/);
  await expect(summary).toContainText(/Whisper transcription\s*4s/);
  await expect(summary).toContainText(/Frame indexing\s*2.1s/);
  await expect(summary).toContainText(/Clip indexing\s*800ms/);
  await expect(summary).toContainText(/5.5s/);
  await expect(
    summary.getByRole("link", { name: /Speaker diarization/ }),
  ).toContainText("8s");
  await expect(summary).toContainText("7 turns");
  await expect(summary).not.toContainText("Rebuild search index");
  for (const width of [320, 768, 1440]) {
    await page.setViewportSize({ width, height: 940 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  await page.screenshot({
    path: "../../.local/screens/job-summary.png",
    fullPage: true,
  });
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

test("one entry per video keeps the selected tab and expanded stages on return", async ({
  page,
}) => {
  await enter(page);
  const row = (
    id: string,
    video_id: string | undefined,
    stage: string,
    state: string,
  ) => ({
    id,
    video_id,
    title: video_id ? "Same filename.mp4" : undefined,
    stage,
    state,
    attempts: 1,
    revision: 4,
    created_at: "2026-12-19T10:00:00Z",
  });
  const rows = [
    row("face", "a", "face", "running"),
    row("voice", "a", "voice", "ready"),
    row("core", "a", "transcribe", "committed"),
    row("other", "b", "transcribe", "committed"),
    row("error", "c", "ocr", "failed"),
    row("solo", undefined, "fixture", "committed"),
    row("solo2", undefined, "fixture", "committed"),
  ];
  await page.route(/\/jobs(\?.*)?$/, (route) =>
    route.fulfill({ json: { items: rows } }),
  );
  await page.route("**/jobs/face", (route) => route.fulfill({ json: rows[0] }));
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  const tab = (name: string) =>
    page.getByRole("button", { name: new RegExp("^" + name + " ") });
  const videos = page.locator(".job-list article");
  await expect(videos).toHaveCount(5);
  await expect(tab("All")).toHaveText(/All\s*5/);
  await expect(tab("Active")).toHaveText(/Active\s*1/);
  await expect(tab("Finished")).toHaveText(/Finished\s*3/);
  await tab("Active").click();
  await expect(videos).toHaveCount(1);
  await expect(videos).toContainText("1 of 3");
  await videos.getByRole("button", { name: /Same filename/ }).click();
  await expect(
    videos.getByRole("link", { name: /Speaker diarization/ }),
  ).toBeVisible();
  for (const width of [320, 768, 1440]) {
    await page.setViewportSize({ width, height: 820 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  await page.screenshot({
    path: "../../.local/screens/recording-jobs.png",
    fullPage: true,
  });
  await videos.getByRole("link", { name: /Face tracking/ }).click();
  await expect(page.getByText("Indexing progress")).toBeVisible();
  // A completed index publishes a new generation while the reviewer reads a stage.
  const published = crypto.randomUUID();
  let changedPolicy = false;
  await page.route("**/api/v1/session", async (route) => {
    const response = await route.fetch();
    const session = await response.json();
    for (const membership of session.memberships) {
      membership.generation = published;
      if (changedPolicy)
        membership.epoch = String(Number(membership.epoch) + 1);
    }
    await route.fulfill({ response, json: session });
  });
  await page.goBack();
  await expect(tab("Active")).toHaveAttribute("aria-pressed", "true");
  await expect(
    videos.getByRole("link", { name: /Face tracking/ }),
  ).toBeVisible();
  let request: { url: string; body: unknown } | undefined;
  await page.route("**/jobs/face/actions", (route) => {
    request = {
      url: route.request().url(),
      body: route.request().postDataJSON(),
    };
    rows[0].state = "paused";
    return route.fulfill({ json: {} });
  });
  await videos.getByRole("button", { name: "Pause Face tracking" }).click();
  await expect
    .poll(() => request?.body)
    .toEqual({ action: "pause", expected_revision: 4 });
  await tab("Paused").click();
  await expect(
    videos.getByRole("button", { name: "Resume Face tracking" }),
  ).toBeVisible();
  await tab("Needs attention").click();
  await expect(videos).toHaveCount(1);
  await expect(videos).toContainText("On-screen text recognition");
  await page.route("**/jobs/error/actions", (route) => {
    request = {
      url: route.request().url(),
      body: route.request().postDataJSON(),
    };
    return route.fulfill({ json: {} });
  });
  await videos.getByRole("button", { name: /Same filename/ }).click();
  await videos
    .getByRole("button", { name: "Resume On-screen text recognition" })
    .click();
  await expect
    .poll(() => request?.body)
    .toEqual({ action: "retry", expected_revision: 4 });
  changedPolicy = true;
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Recordings" })).toBeVisible();
  const updated = page.waitForResponse("**/api/v1/session", { timeout: 8000 });
  await page.goBack();
  expect((await updated).ok()).toBe(true);
  await expect(tab("All")).toHaveAttribute("aria-pressed", "true");
  await expect(videos).toHaveCount(5);
  await expect(page.locator(".queue-stages")).toHaveCount(0);
});

test("older API windows recover sibling stages and keep superseded runs out of current progress", async ({
  page,
}) => {
  await enter(page);
  const rows = Array.from({ length: 21 }, (_, i) => ({
    video_id: i === 20 || i === 19 ? "0" : String(i),
    id: String(i),
    stage: i === 20 ? "face" : "voice",
    title: "Clip " + i,
    state: i === 19 ? "failed" : "committed",
    created_at: "2026-12-19T10:00:00Z",
    attempts: 1,
    revision: 1,
  }));
  await page.route(/\/jobs(\?.*)?$/, (route) => {
    const n = Number(new URL(route.request().url()).searchParams.get("limit"));
    return route.fulfill({
      json: { items: rows.slice(0, n), next_cursor: null },
    });
  });
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  const group = page.locator(".recording-work").filter({ hasText: "Clip 0" });
  await expect(group).toContainText("2 of 2 stages complete");
  await expect(
    page.getByRole("button", { name: /Needs attention 0/ }),
  ).toBeVisible();
  await group.getByRole("button", { name: /Clip 0/ }).click();
  await group.getByText("Previous runs (1)").click();
  await expect(group.getByText("failed", { exact: true })).toBeVisible();
  await expect(
    group.getByRole("link", { name: /Face tracking/ }),
  ).toBeVisible();
});
