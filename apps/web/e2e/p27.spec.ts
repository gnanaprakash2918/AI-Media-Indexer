import { searchResponse } from "./searchResponse";
import { test, expect } from "@playwright/test";
import { enter } from "./studio";

test("clip search keeps verified moments on Back and separates no match from missing coverage", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const recording = page.getByRole("combobox", {
    name: "Recording",
    exact: true,
  });
  const id = await recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first()
    .getAttribute("value");
  await recording.selectOption(id!);
  let searches = 0;
  await page.route("**/search/clips", (route) => {
    searches++;
    expect(route.request().postDataJSON().video_id).toBe(id);
    return route.fulfill({
      json: {
        clip_count: searches === 3 ? 0 : 7,
        checked: searches === 3 ? 0 : 6,
        unindexed_video_count: searches === 3 ? 1 : 0,
        model: "test",
        items:
          searches === 1
            ? [
                {
                  title: "lantern.mp4",
                  video_id: id,
                  start_ms: 2000,
                  clip_start_ms: 2000,
                  end_ms: 6000,
                  score: 0.83,
                },
              ]
            : [],
      },
    });
  });
  await page.getByRole("button", { name: "Video clips", exact: true }).click();
  const field = page.getByLabel("Describe an action");
  await field.fill("turning on a light");
  await field.press("Enter");
  await expect(page.getByText(/6 checked/)).toBeVisible();
  await page.getByRole("link", { name: /Clip score 0.830/ }).click();
  await page
    .getByRole("dialog", { name: "Clip preview" })
    .getByRole("link", { name: "Open recording" })
    .click();
  await expect(page).toHaveURL(/review/);
  await page.goBack();
  await expect(field).toHaveValue("turning on a light");
  await expect(page.getByText(/6 checked/)).toBeVisible();
  expect(searches).toBe(1);
  await field.fill("moving a boat");
  await field.press("Enter");
  await expect(page.getByText(/No checked clip matched/)).toBeVisible();
  await field.fill("green field");
  await field.press("Enter");
  await expect(page.getByText(/No indexed clips/)).toBeVisible();
  await expect(page.getByText(/No checked clip matched/)).toHaveCount(0);
});

test("All media orders by evidence level across result types and breaks ties by relevance", async ({
  page,
}) => {
  await enter(page);
  const recording = await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .getAttribute("href");
  const video_id = recording!.split("/video/")[1].split("/")[0];
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const hit = (
    title: string,
    confidence: number,
    score: number,
    start_ms: number,
  ) => ({
    video_id,
    title,
    id: title,
    start_ms,
    end_ms: start_ms + 600,
    excerpt: title,
    language: "en",
    score,
    rank_score: score,
    explanation: {
      confidence,
      score,
      reason: "terms",
      metric: "fusion",
      signals: [],
      votes: [],
    },
    matches: { transcript: { at: start_ms, score } },
  });
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "complete",
        citations: [],
        items: [hit("Exact phrase", 3, 1, 4000)],
        retrieval: {
          missing: [],
          items: [
            hit("Weak", 0, 0.95, 0),
            hit("Related", 1, 0.8, 1000),
            hit("Second", 2, 0.2, 2000),
            hit("First", 2, 0.6, 3000),
          ],
          visual: {
            frame_count: 120,
            video_count: 1,
            items: [hit("Still", 1, 0.4, 5000)],
          },
        },
      },
    }),
  );
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill("sort these moments");
  await box.press("Enter");
  const badges = page.locator(".search-page .evidence-level");
  await expect(page.locator(".search-page .evidence-level:visible")).toHaveText(
    ["Source checked", "Condition matched", "Condition matched"],
  );
  await page.getByText("Show 3 weaker suggestions").click();
  await expect(badges).toHaveText([
    "Source checked",
    "Condition matched",
    "Condition matched",
    "Suggested",
    "Suggested",
    "Unsupported",
  ]);
  await expect(page.locator(".cards .card h2")).toHaveText([
    "First",
    "Second",
    "Related",
    "Weak",
  ]);
  await expect(page.getByText(/120 frames searched/)).toHaveCount(1);
  await page.locator(".cards .card").first().getByRole("link").first().click();
  await page.getByRole("button", { name: "Close clip" }).click();
  await expect(page.locator(".cards .card h2")).toHaveText([
    "First",
    "Second",
    "Related",
    "Weak",
  ]);
});

test("one scene plays continuously around the actual frame and can continue to the end", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first()
    .getAttribute("value");
  const scene = {
    video_id,
    title: "lantern.mp4",
    start_ms: 4000,
    end_ms: 7300,
    excerpt: "Lantern",
  };
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "complete",
        citations: [],
        items: [{ ...scene, id: "cue", language: "en" }],
        retrieval: {
          missing: [],
          items: [
            {
              ...scene,
              id: "combined",
              cue_id: "cue",
              rank_score: 1,
              matches: {
                frame: { at: 6800, score: 1 },
                keyword: { at: 4000, score: 1 },
              },
            },
          ],
          visual: {
            frame_count: 100,
            video_count: 1,
            items: [6800, 7000].map((start_ms) => ({
              video_id,
              title: scene.title,
              start_ms,
              clip_start_ms: start_ms - 2000,
              end_ms: start_ms + 4000,
              score: 1,
            })),
          },
        },
      },
    }),
  );
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("lantern");
  await query.press("Enter");
  const play = page.getByRole("button", { name: /Play clip/ });
  await expect(play).toHaveCount(1);
  await expect(play).toContainText("00:00:00.000 – 00:00:12.300");
  await expect(page.getByText("Matched frame 00:00:06.800")).toBeVisible();
  await play.click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  const range = dialog.getByRole("slider", { name: "Clip position" });
  await expect(range).toHaveAttribute("max", "12300");
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  await dialog.getByRole("button", { name: "Jump to match" }).click();
  await expect(range).toHaveValue("6800");
  await expect(
    dialog.getByRole("link", { name: "Open recording" }),
  ).toHaveAttribute("href", /review\?at=6800$/);
  await range.press("End");
  await dialog.getByRole("button", { name: "Full recording" }).click();
  await expect(range).toHaveAttribute("max", "14000");
  await expect
    .poll(() =>
      dialog.locator("video").evaluate((m: HTMLVideoElement) => m.currentTime),
    )
    .toBeGreaterThan(12.4);
  await expect(
    dialog.getByRole("button", { name: "Replay clip" }),
  ).toBeVisible();
  await expect(range).toHaveValue("14000");
  await dialog.getByRole("button", { name: "Clip only" }).click();
  await expect(range).toHaveAttribute("max", "12300");
  await page.screenshot({ path: "../../.local/screens/frame-clip.png" });
});

test("Fast search leads with fused results and explains query weights", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  expect(video_id).toBeTruthy();
  const base = {
    video_id,
    start_ms: 100,
    end_ms: 900,
    excerpt: "holding a cup",
  };
  const direct = {
    ...base,
    id: "cue",
    title: "Caption alone",
    language: "en",
    score: 1,
    explanation: {
      confidence: 1,
      score: 1,
      reason: "terms",
      metric: "filter",
      signals: [],
      votes: [],
    },
  };
  const score = 1.35 / 61;
  const fused = {
    ...base,
    id: "fused",
    title: "Frame and caption",
    rank_score: score,
    matches: {
      frame: { at: 200, score: 0.2, rank: 1 },
      keyword: { at: 100, score: 1, rank: 1 },
    },
    explanation: {
      metric: "fusion",
      reason: "terms",
      confidence: 1,
      score,
      signals: [
        { channel: "frame", at: 200, value: 0.2, rank: 1 },
        { channel: "keyword", at: 100, value: 1, rank: 1 },
      ],
      votes: [
        { source: "frame", rank: 1 },
        { source: "keyword", rank: 1, weight: 0.35 },
      ],
      rerank: {
        method: "signals",
        prior: 1,
        score: 0.87,
        coverage: 1,
        contributions: { fusion: 0.3, frame: 0.5, transcript: 0.07 },
      },
    },
  };
  const initial = {
    state: "complete",
    citations: [],
    items: [direct],
    retrieval: { missing: [], preferred_channels: ["frame"], items: [fused] },
  };
  const final = structuredClone(initial);
  Object.assign(final.retrieval, { comparison: "qwen" });
  Object.assign(final.retrieval.items[0].explanation.rerank, {
    vision: 0.82,
    joint: 0.75,
    score: 0.75,
    contributions: { multimodal: 0.75 },
  });
  await page.evaluate(
    ({ initial, final }) => {
      const original = window.fetch.bind(window);
      window.fetch = async (url, options) => {
        if (!String(url).endsWith("/search")) return original(url, options);
        const stream = new ReadableStream({
          start(controller) {
            function emit(event: string, data: unknown) {
              controller.enqueue(
                new TextEncoder().encode(
                  "event: " +
                    event +
                    "\ndata: " +
                    JSON.stringify(data) +
                    "\n\n",
                ),
              );
            }
            emit("ranking", initial);
            window.addEventListener(
              "finish-comparison",
              (event) => {
                if ((event as CustomEvent).detail === "stale")
                  emit("error", { status: 409 });
                else emit("result", final);
                controller.close();
              },
              { once: true },
            );
          },
        });
        return new Response(stream, {
          headers: { "content-type": "text/event-stream" },
        });
      };
    },
    { initial, final },
  );
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("holding a cup");
  await query.press("Enter");
  const comparing = page.getByText(/Qwen3-VL is comparing/);
  await expect(comparing).toBeVisible();
  await expect(
    page.locator(".search-page .card h2, .search-page .match-card h2"),
  ).toHaveText(["Frame and caption", "Caption alone"]);
  const preview = page.locator(".cards .evidence-score").first();
  await preview.getByText("Why this ranked").click();
  await expect(preview.getByText("+0.07000", { exact: true })).toBeVisible();
  await expect(preview.getByText("+0.50000", { exact: true })).toBeVisible();
  await preview.getByText("Why this ranked").click();
  await page.evaluate(() =>
    window.dispatchEvent(new CustomEvent("finish-comparison")),
  );
  await expect(comparing).toHaveCount(0);
  await expect(page.getByText(/more weight to visuals/)).toBeVisible();
  const proof = page.locator(".cards .evidence-score").first();
  await proof.getByText("Why this ranked").click();
  await expect(proof.getByText("Caption terms #1 · weight 0.35")).toBeVisible();
  await expect(proof.getByText("+0.005738", { exact: true })).toBeVisible();
  await expect(proof.getByText("+0.016393", { exact: true })).toBeVisible();
  await expect(proof.getByText("Comparison score 0.750")).toBeVisible();
  await expect(proof.getByText("Rerank score 0.750")).toBeVisible();
  await expect(proof.getByText("Indexed signals only")).toHaveCount(0);
  await expect(proof.getByText("+0.75000", { exact: true })).toHaveCount(0);
  await expect(
    proof.getByText(/Frame 0.820 · With context 0.750/),
  ).toBeVisible();
  await query.fill("lifting a cup");
  await query.press("Enter");
  await expect(comparing).toBeVisible();
  await page.evaluate(() =>
    window.dispatchEvent(
      new CustomEvent("finish-comparison", { detail: "stale" }),
    ),
  );
  await expect(page.getByText(/This version changed/)).toBeVisible();
  await expect(page.getByText("Frame and caption")).toHaveCount(0);
});

test("an action preview starts on the scene and keeps the later face time separate", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first()
    .getAttribute("value");
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "partial",
        items: [],
        citations: [],
        nearby: [
          {
            video_id,
            title: "Station",
            start_ms: 4300,
            frame_ms: 5200,
            end_ms: 8800,
            observations: [{ label: "River Park", at: 7800 }],
          },
        ],
        retrieval: { missing: [], items: [], has_more: false },
      },
    }),
  );
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("River walking out of the station");
  await query.press("Enter");
  const scene = page.getByRole("region", { name: "Nearby scenes to review" });
  await expect(scene).toContainText("Possible scene");
  await expect(scene).not.toContainText("both people");
  const link = scene.getByRole("link");
  await expect(link).toContainText("Play from 00:00:04.300");
  await expect(link).toContainText("00:00:08.800");
  await expect(link).toContainText("00:00:05.200");
  await expect(link).toContainText("River Park at 00:00:07.800");
  await expect(link).toHaveAttribute("href", /review\?at=5200$/);
  await link.click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  const slider = dialog.getByRole("slider", { name: "Clip position" });
  expect(Number(await slider.inputValue())).toBeGreaterThanOrEqual(4300);
  expect(Number(await slider.inputValue())).toBeLessThan(5200);
  await expect(slider).toHaveAttribute("min", "0");
  await dialog.getByRole("button", { name: "Jump to match" }).click();
  await expect(slider).toHaveValue("5200");
});

test("the model-supported interval leads with a separate jump target and label times", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first()
    .getAttribute("value");
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "partial",
        items: [],
        citations: [],
        interpretation: "motion",
        best_scene: {
          video_id,
          title: "Performance",
          start_ms: 3000,
          frame_ms: 5200,
          end_ms: 8100,
          action_supported: true,
          observations: [
            { label: "River", at: 4900 },
            { label: "Sam", at: 5800 },
          ],
        },
        nearby: [
          {
            video_id,
            title: "Another scene",
            start_ms: 100,
            frame_ms: 500,
            end_ms: 1200,
            shared_ms: 800,
          },
        ],
        retrieval: { missing: [], items: [], has_more: false },
      },
    }),
  );
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill("River and Sam unfolding a banner");
  await box.press("Enter");
  const lead = page.getByRole("region", { name: "Best scene match" });
  await expect(lead).toContainText("00:00:03.000");
  await expect(lead).toContainText("00:00:08.100");
  await expect(lead).toContainText("River at 00:00:04.900");
  await expect(lead).toContainText("Sam at 00:00:05.800");
  await expect(lead).toContainText("Check who");
  const link = page.locator(".nearby-scene").first();
  await expect(link).toHaveAttribute("href", /review\?at=5200$/);
  await link.click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  const slider = dialog.getByRole("slider", { name: "Clip position" });
  expect(Number(await slider.inputValue())).toBeGreaterThanOrEqual(3000);
  expect(Number(await slider.inputValue())).toBeLessThan(5200);
  await dialog.getByRole("button", { name: "Jump to match" }).click();
  await expect(slider).toHaveValue("5200");
});

test("two face labels are required and scene similarity stays a suggestion", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  const submitted: { limit: number; rerank: boolean }[] = [];
  await page.route("**/search", (route) => {
    submitted.push(route.request().postDataJSON());
    const found = route.request().postDataJSON().query.includes("Sam");
    const pair = ["River", found ? "Sam" : "Lee"];
    const label = pair.join(" and ");
    return route.fulfill({
      json: {
        state: "complete",
        items: [],
        citations: [],
        nearby: found
          ? [
              {
                video_id,
                title: "Gift exchange",
                start_ms: 8000,
                end_ms: 11500,
                frame_ms: 9400,
                observations: [
                  { label: "Sam", at: 8700 },
                  { label: "River", at: 10000 },
                ],
                score: 0.45,
              },
              {
                video_id,
                title: "Ceremony",
                start_ms: 4000,
                end_ms: 7300,
                frame_ms: 6800,
                shared_ms: 4000,
                score: 0.2,
              },
              ...Array.from({ length: 4 }, (_, i) => ({
                video_id,
                title: "Later scene " + (i + 1),
                start_ms: 13000 + i * 4000,
                end_ms: 15000 + i * 4000,
                frame_ms: 14000 + i * 4000,
                shared_ms: 13500 + i * 4000,
                score: 0.11 - i * 0.01,
              })),
            ]
          : [],
        retrieval: {
          missing: [],
          has_more: found && route.request().postDataJSON().limit === 20,
          person: {
            label,
            pair,
            channels: found ? ["face"] : [],
            required: ["face"],
            topic: "",
            visual: "performing rituals",
          },
          items: found
            ? [
                {
                  video_id,
                  title: "Ceremony",
                  start_ms: 1000,
                  end_ms: 1800,
                  rank_score: 1 / 61,
                  matches: {
                    face: { at: 1200, score: 1, text: label },
                    frame: { at: 1200, score: 0.24, rank: 1 },
                  },
                  explanation: {
                    confidence: 1,
                    reason: "face_scene",
                    metric: "fusion",
                    score: 1 / 61,
                    votes: [{ source: "frame", rank: 1 }],
                    signals: [
                      { channel: "face", value: 1, at: 1200 },
                      { channel: "frame", value: 0.24, at: 1200, rank: 1 },
                    ],
                  },
                },
              ]
            : [],
        },
      },
    });
  });
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  const rank = page.getByRole("switch", { name: "Reranker" });
  await expect(rank).toBeChecked();
  await rank.uncheck();
  await box.fill("River and Sam performing rituals");
  await box.press("Enter");
  const summary = page.getByRole("region", { name: "Reviewed labels" });
  await expect(summary).toContainText(
    "Both face labels were observed in the same frame",
  );
  const card = page.locator(".cards .card");
  await expect(card).toContainText("Face labels · River and Sam");
  await expect(card.locator(".evidence-level")).toHaveText("Scene suggested");
  await expect(card.locator("summary").first()).not.toContainText("Rank score");
  await card.getByText("Why this ranked").click();
  await expect(card).toContainText("Scene similarity ranks these clips");
  await expect(card).not.toContainText("Face track · 1.0000");
  await expect(card).toContainText("Rank score 0.01639");
  const verify = page.getByRole("link", { name: "Verify scene with Ask AI" });
  await expect(verify).toBeVisible();
  const nearby = page.getByRole("region", { name: "Nearby scenes to review" });
  await expect(nearby).toContainText("00:00:06.800");
  await expect(nearby).toContainText("00:00:04.000");
  await expect(nearby.locator(".evidence-level")).toHaveCount(0);
  const best = nearby.getByRole("link").first();
  await expect(best).toHaveAttribute("href", /review\?at=9400$/);
  await expect(best).toContainText("Sam");
  await expect(best).toContainText("00:00:08.700");
  await expect(best).toContainText("River");
  await expect(best).toContainText("00:00:10.000");
  await expect(best).not.toContainText("Both labels");
  await expect(nearby.getByRole("link")).toHaveCount(5);
  await nearby.getByRole("button", { name: /Show 1 more/ }).click();
  await expect(nearby.getByRole("link")).toHaveCount(6);
  await nearby.getByRole("button", { name: "Show fewer scenes" }).click();
  await expect(nearby.getByRole("link")).toHaveCount(5);
  await best.click();
  await expect(
    page.getByRole("dialog", { name: "Clip preview" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Pause clip" }).click();
  await page.getByRole("button", { name: "Jump to match" }).click();
  await expect(page.getByRole("slider", { name: "Clip position" })).toHaveValue(
    "9400",
  );
  await page.getByRole("button", { name: "Close clip" }).click();
  const more = page.getByRole("button", { name: "Show more shared moments" });
  await more.click();
  await expect.poll(() => submitted.length).toBe(2);
  expect(submitted).toMatchObject([
    { limit: 20, rerank: false },
    { limit: 100, rerank: false },
  ]);
  await expect(more).toHaveCount(0);
  await box.fill("River and Lee performing rituals");
  await box.press("Enter");
  await expect(summary).toContainText(
    "No indexed frame has both reviewed face labels",
  );
  await expect(nearby).toHaveCount(0);
  await expect(
    summary.getByRole("link", { name: "Review face labels" }),
  ).toHaveAttribute("href", /\/people$/);
  await expect(card).toHaveCount(0);
  await expect(verify).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: /Transcript matches|Visual matches/ }),
  ).toHaveCount(0);
});

test("an older API rejecting Accurate explains the update and keeps the query", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("combobox", { name: "Mode", exact: true })
    .selectOption("accurate");
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  const words = "River and Sam performing a dance";
  const modes: string[] = [];
  await page.route("**/search", (route) => {
    modes.push(route.request().postDataJSON().mode);
    return route.fulfill({
      status: 422,
      json: { detail: [{ msg: "Invalid request" }] },
    });
  });
  await query.fill(words);
  await query.press("Enter");
  await expect(page.getByRole("alert")).toContainText("Restart the API");
  await expect(query).toHaveValue(words);
  expect(modes).toEqual(["accurate"]);
});

test("Accurate runs inside All media and never broadens a missing face pair", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const mode = page.getByRole("combobox", { name: "Mode", exact: true });
  await mode.selectOption("accurate");
  await expect(page.getByText(/retry once/i)).toBeVisible();
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("River and Sam performing rituals");
  const request = page.waitForRequest("**/search");
  await query.press("Enter");
  expect((await request).postDataJSON().mode).toBe("accurate");
  await expect(
    page.getByText("No supported answer in the evidence checked."),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: /Review unverified/ }),
  ).toHaveCount(0);
  await expect(page.getByRole("link", { name: /Review source/ })).toHaveCount(
    0,
  );
  await expect(
    page.getByRole("heading", { name: "Transcript matches" }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: /Search activity/ }).click();
  await expect(
    page.getByText("Choosing a search method", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Checking the evidence", { exact: true }),
  ).toHaveCount(0);
  await mode.selectOption("fast");
  await expect(page.getByLabel("Answer and sources")).toHaveCount(0);
});

test("incomplete analyses can be rechecked and visual suggestions verified in scope", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const [video] = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .selectOption({ index: 1 });
  const calls: {
    query: string;
    mode: string;
    filters: { video_ids: string[] };
  }[] = [];
  await page.route("**/search", (route) => {
    calls.push(route.request().postDataJSON());
    return route.fulfill({
      json: {
        state: calls.length === 1 ? "partial" : "complete",
        items: [],
        citations: [],
        coverage:
          calls.length === 1
            ? {
                complete_for_indexed_scope: false,
                indexing: ["ocr"],
                needs_attention: ["object"],
              }
            : { complete_for_indexed_scope: true },
        interpretation: "appearance",
        retrieval: {
          missing: [],
          items: [],
          has_more: false,
          visual: {
            items: [
              {
                video_id: video,
                title: "Synthetic",
                clip_start_ms: 2000,
                start_ms: 4000,
                end_ms: 5000,
                score: 0.2,
              },
            ],
            frame_count: 14,
            video_count: 1,
            unindexed_video_count: 0,
          },
        },
      },
    });
  });
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("a blue suitcase");
  await query.press("Enter");
  const status = page.getByRole("region", { name: "Incomplete index" });
  await expect(status).toContainText("screen text");
  await expect(status).toContainText("object detection");
  await expect(
    status.getByRole("link", { name: "Inspect jobs" }),
  ).toHaveAttribute("href", /\/jobs$/);
  await status.getByRole("button", { name: "Refresh matches" }).click();
  await expect(status).toHaveCount(0);
  await page.getByRole("button", { name: "Check scenes in Accurate" }).click();
  await expect.poll(() => calls.length).toBe(3);
  expect(calls.map((c) => c.mode)).toEqual(["fast", "fast", "accurate"]);
  expect(
    calls.every(
      (c) => c.query === "a blue suitcase" && c.filters.video_ids[0] === video,
    ),
  ).toBe(true);
});

test("Accurate separates verified scenes, unchecked suggestions and declined clips", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const [video_id] = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .selectOption({ index: 1 });
  await page
    .getByRole("combobox", { name: "Mode", exact: true })
    .selectOption("accurate");
  const words = "women walking under an umbrella";
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  let verified = false;
  let declinedOnly = false;
  const clips = (times: number[], offset: number, reason: string) =>
    times.map((at, i) => ({
      video_id,
      reference: offset + i + 1,
      title: "lantern.mp4",
      start_ms: at,
      frame_ms: at,
      match_end_ms: at,
      clip_start_ms: Math.max(at - 2000, 0),
      end_ms: Math.min(14000, at + 4000),
      channel: "frame",
      tracks:
        at === 6000
          ? [
              { kind: "face", label: "River", start_ms: 5510, end_ms: 8100 },
              { kind: "voice", label: "Sage", start_ms: 5000, end_ms: 7900 },
              {
                kind: "sound",
                label: "Footsteps",
                start_ms: 5860,
                end_ms: 6200,
              },
            ]
          : undefined,
      explanation: {
        confidence:
          reason === "verified_motion" ? 3 : reason === "declined" ? 0 : 1,
        score: 1 - i / 10,
        metric: "similarity",
        reason,
        votes: [],
        signals: [],
      },
    }));
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "partial",
        items: [],
        citations: [],
        agent: {
          strategy: "visual",
          state: verified ? "grounded" : "insufficient",
          limitations: ["limited"],
          answer: verified
            ? {
                citation: 1,
                kind: "visual",
                text: "Two people are walking under one umbrella.",
              }
            : null,
          steps: [
            {
              tool: "verify",
              result: verified ? "supported" : "insufficient",
              count: verified ? 3 : 1,
            },
          ],
          items: declinedOnly
            ? []
            : verified
              ? clips([12000, 10000], 0, "verified_motion")
              : clips([10000, 0], 0, "similar"),
          alternatives: declinedOnly
            ? clips([6000], 0, "declined")
            : [
                ...(verified ? clips([0], 2, "similar") : []),
                ...clips([6000], verified ? 3 : 2, "declined"),
              ],
        },
      },
    }),
  );
  await query.fill(words);
  await query.press("Enter");
  const panel = page.getByRole("article", { name: "Answer and sources" });
  await expect(panel).toContainText("Unverified clips");
  await expect(panel.locator(".agent-hit:visible time")).toHaveText([
    "00:00:10.000",
    "00:00:00.000",
  ]);
  await panel.getByText("1 clip failed the check", { exact: true }).click();
  const context = panel.getByLabel("Tracks at this moment");
  await expect(context).toHaveCount(1);
  await expect(context).toContainText("Face River");
  await expect(context).toContainText("Voice Sage");
  await expect(context).toContainText("Sound Footsteps");
  await context.locator("summary").click();
  await expect(context).toContainText("00:00:05.860 – 00:00:06.200");
  await expect(context).toContainText("doesn’t identify the speaker");
  const sound = context.getByRole("link", { name: /Footsteps/ });
  await expect(sound).toHaveAttribute("href", /review\?at=5860$/);
  await sound.click();
  const player = page.getByRole("dialog");
  await expect(
    player.getByRole("link", { name: "Open recording" }),
  ).toHaveAttribute("href", /review\?at=5860$/);
  await player.getByRole("button", { name: "Close clip" }).click();
  await expect(
    panel.getByRole("button", { name: /Play clip/ }).last(),
  ).toContainText("00:00:01.000 – 00:00:11.000");
  await expect(
    panel.getByRole("button", { name: "Review unverified clips in Fast" }),
  ).toBeVisible();
  verified = true;
  await query.press("Enter");
  await expect(
    panel.getByRole("heading", { name: "Verified clips" }),
  ).toBeVisible();
  await expect(panel.locator(".agent-hit:visible time")).toHaveText([
    "00:00:12.000",
    "00:00:10.000",
  ]);
  await expect(panel.locator(".agent-hit:visible .evidence-level")).toHaveText([
    "Source checked",
    "Source checked",
  ]);
  await panel.getByText("1 unchecked clip", { exact: true }).click();
  await expect(panel.getByText("Suggested", { exact: true })).toBeVisible();
  await panel.getByText("1 clip failed the check", { exact: true }).click();
  await expect(panel.getByText("Unsupported", { exact: true })).toBeVisible();
  await expect(
    panel.locator(".agent-hit").first().getByLabel("Tracks at this moment"),
  ).toHaveCount(0);
  await expect(
    panel.locator(".agent-hit").last().getByLabel("Tracks at this moment"),
  ).toContainText("Sound Footsteps");
  await expect(
    panel.getByRole("button", { name: "Review all candidates in Fast" }),
  ).toBeVisible();
  verified = false;
  declinedOnly = true;
  await query.press("Enter");
  await expect(
    panel.getByText("No clip passed the check.", { exact: false }),
  ).toBeVisible();
  await expect(panel.getByRole("button", { name: /Play clip/ })).toBeVisible();
  await expect(panel.getByText("Unsupported", { exact: true })).toBeVisible();
});

test("Accurate separates an unverified action from missing people and offers scoped Fast review", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const mode = page.getByRole("combobox", { name: "Mode", exact: true });
  const recording = page.getByRole("combobox", {
    name: "Recording",
    exact: true,
  });
  const [id] = await recording.selectOption({ index: 1 });
  await page.getByLabel("Subtitle language").selectOption("en");
  await mode.selectOption("accurate");
  await page.getByRole("switch", { name: "Reranker" }).uncheck();
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  const words = "River and Sam kissing each other";
  const requests: unknown[] = [];
  await page.route("**/search", (route) => {
    const body = route.request().postDataJSON();
    requests.push(body);
    if (body.mode === "fast") return route.continue();
    return route.fulfill({
      json: {
        state: "complete",
        items: [],
        citations: [],
        agent: {
          strategy: "track",
          state: "insufficient",
          limitations: [],
          steps: [
            { tool: "retrieve", count: 3 },
            { tool: "verify", result: "insufficient", count: 3 },
          ],
          items: [],
          answer: null,
        },
      },
    });
  });
  await query.fill(words);
  await query.press("Enter");
  await expect(
    page.getByRole("article", { name: "Answer and sources" }),
  ).toContainText("Both face labels appeared together");
  await expect(page.getByText(/Qwen3-VL checked 3 clips/)).toBeVisible();
  await expect(page.getByRole("link", { name: /Review source/ })).toHaveCount(
    0,
  );
  expect(requests).toHaveLength(1);
  const fast = page.waitForResponse("**/search");
  await page
    .getByRole("button", { name: "Review unverified clips in Fast" })
    .click();
  expect((await fast).ok()).toBeTruthy();
  await expect(mode).toHaveValue("fast");
  await expect(query).toHaveValue(words);
  expect(requests).toMatchObject(
    ["accurate", "fast"].map((mode) => ({
      mode,
      rerank: false,
      query: words,
      filters: { video_ids: [id], language: "en" },
    })),
  );
});

test("Accurate plays the cited scene directly on Search and saves the preset", async ({
  page,
}) => {
  await enter(page);
  const href = await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .getAttribute("href");
  const video_id = href!.split("/video/")[1].split("/")[0];
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("combobox", { name: "Mode", exact: true })
    .selectOption("accurate");
  await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .selectOption(video_id);
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  const scene = "Find a blue screen";
  await query.fill(scene);
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "complete",
        items: [],
        citations: [],
        agent: {
          strategy: "hybrid",
          state: "grounded",
          limitations: [],
          steps: [
            { tool: "correct", result: "rewrite" },
            { tool: "verify", result: "supported", count: 1 },
          ],
          items: [
            {
              video_id,
              title: "lantern.mp4",
              reference: 1,
              channel: "frame",
              frame_ms: 4000,
              start_ms: 4000,
              end_ms: 5500,
              explanation: {
                confidence: 3,
                score: 0.5,
                metric: "similarity",
                reason: "verified_image",
                signals: [],
                votes: [],
              },
            },
          ],
          answer: { citation: 1, kind: "visual", text: "The screen is blue." },
        },
      },
    }),
  );
  const sent = page.waitForRequest("**/search");
  await query.press("Enter");
  expect((await sent).postDataJSON()).toMatchObject({
    query: scene,
    mode: "accurate",
    filters: { video_ids: [video_id] },
  });
  await expect(page.getByText("The screen is blue.")).toBeVisible();
  await expect(page.getByText("Retried with alternate wording")).toBeVisible();
  await expect(
    page.getByText("No visual results were returned.", { exact: false }),
  ).toHaveCount(0);
  await page.getByRole("link", { name: "Review source 1" }).click();
  await expect(
    page.getByRole("dialog", { name: "Clip preview" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Close clip" }).click();
  const saving = page.waitForResponse("**/saved-searches");
  await page.getByRole("button", { name: "Save search", exact: true }).click();
  expect((await saving).ok()).toBeTruthy();
  await expect(page.getByText(/accurate · All languages/)).toBeVisible();
  await page
    .getByRole("button", { name: "Delete saved search " + scene })
    .first()
    .click();
  await expect(page.getByText("Search removed")).toBeVisible();
});

test("Accurate animates real stage events and stays interruptible", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("combobox", { name: "Mode", exact: true })
    .selectOption("accurate");
  await page.evaluate(() => {
    const original = window.fetch.bind(window);
    window.fetch = async (url, options) => {
      if (!String(url).endsWith("/search")) return original(url, options);
      return new Response(
        new ReadableStream({
          start(controller) {
            const send = (stage: string) =>
              controller.enqueue(
                new TextEncoder().encode(
                  "event: progress\ndata: " +
                    JSON.stringify({ stage, elapsed_ms: 200 }) +
                    "\n\n",
                ),
              );
            ["agent_plan", "agent_retrieve", "fusion", "agent_verify"].forEach(
              send,
            );
            window.addEventListener("correct", () => send("agent_correct"), {
              once: true,
            });
            options?.signal?.addEventListener(
              "abort",
              () => controller.close(),
              { once: true },
            );
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("River and Sam performing a dance");
  await query.press("Enter");
  const activity = page.getByLabel("Search activity", { exact: true });
  await expect(activity.getByText("Checking the evidence")).toBeVisible();
  await expect(activity.locator('[data-phase="verify"]')).toBeVisible();
  await page.screenshot({ path: "../../.local/screens/accurate-search.png" });
  await page.evaluate(() => window.dispatchEvent(new Event("correct")));
  await expect(activity.locator('[data-phase="correct"]')).toBeVisible();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 320, height: 740 });
  expect(
    await activity.evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBeTruthy();
  expect(
    await activity
      .locator(".evidence-flow")
      .evaluate((el) => el.getAnimations({ subtree: true }).length),
  ).toBe(0);
  await page.getByRole("button", { name: "Stop search" }).click();
  await expect(query).toBeFocused();
  await expect(activity).toHaveCount(0);
});

test("pair verification submits the original scope and explains correction", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const select = page.getByRole("combobox", { name: "Recording", exact: true });
  const video = await select.locator("option").nth(1).getAttribute("value");
  await select.selectOption(video!);
  const question = "River and Sam performing a dance";
  await page.route("**/search", (route) =>
    route.fulfill({
      json: {
        state: "complete",
        items: [],
        citations: [],
        retrieval: {
          missing: [],
          items: [],
          person: {
            label: "River and Sam",
            pair: ["River", "Sam"],
            channels: ["face"],
            required: ["face"],
            topic: "",
            visual: "performing a dance",
          },
        },
      },
    }),
  );
  await page.route("**/agent/query", (route) =>
    route.fulfill({
      json: {
        strategy: "track",
        items: [],
        answer: null,
        state: "insufficient",
        limitations: ["shared_samples"],
        steps: [{ tool: "correct", result: "rewrite" }],
      },
    }),
  );
  await page.getByRole("textbox", { name: "Search subtitles" }).fill(question);
  await page.getByRole("button", { name: "Find moments" }).click();
  const sent = page.waitForRequest("**/agent/query");
  await page.getByRole("link", { name: "Verify scene with Ask AI" }).click();
  expect((await sent).postDataJSON()).toEqual({
    question,
    scope: "all",
    video_id: video,
  });
  await expect(page.getByText("Retried with alternate wording")).toBeVisible();
  await expect(
    page.getByText(/three frames with both face labels/),
  ).toBeVisible();
});

test("model ordering survives low scores and voice topics remain suggestions", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  const common = { video_id, rank_score: 0.03, start_ms: 1000, end_ms: 1400 };
  const visual = (
    title: string,
    at: number,
    score: number,
    compared: boolean,
  ) => ({
    ...common,
    title,
    id: title,
    start_ms: at,
    end_ms: at + 300,
    matches: {
      frame: { at, score: 0.4 },
      object: { at, score: 1, text: "box" },
    },
    explanation: {
      metric: "fusion",
      reason: "similar",
      confidence: 1,
      score: 0.03,
      signals: [],
      votes: [],
      rerank: {
        method: "signals",
        prior: 1,
        score,
        ...(compared
          ? { vision: score, contributions: { multimodal: score } }
          : {}),
      },
    },
  });
  await page.route("**/search", (route) => {
    const voice = route.request().postDataJSON().query.includes("station");
    const retrieval = voice
      ? {
          person: {
            label: "Jo",
            channels: ["voice"],
            required: ["voice"],
            topic: "station",
            visual: "",
          },
          items: [
            {
              ...common,
              id: "voice",
              title: "Departure",
              excerpt: "The train platform",
              matches: {
                voice: { at: 1000, text: "Jo", score: 1 },
                transcript: { at: 1000, score: 0.68 },
              },
            },
          ],
        }
      : {
          comparison: "qwen",
          comparison_input: "video",
          items: [
            visual("First", 1000, 0.12, true),
            visual("Second", 3000, 0, true),
            visual("Other", 5000, 0.91, false),
          ],
        };
    return route.fulfill({
      json: {
        state: "complete",
        items: [],
        citations: [],
        retrieval: { missing: [], ...retrieval },
      },
    });
  });
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("opening a box");
  await query.press("Enter");
  await expect(page.locator(".cards .card h2")).toHaveText([
    "First",
    "Second",
    "Other",
  ]);
  await expect(page.getByText(/compared ordered frames/)).toBeVisible();
  const card = page.locator(".cards .card").first();
  await card.getByText("Why this ranked").click();
  await expect(card.getByText(/Visual relevance 0.120/)).toBeVisible();
  await expect(card.getByText(/Indexed signals only/)).toHaveCount(0);
  await query.fill("Jo talking about the station");
  await query.press("Enter");
  await expect(
    page.getByText(/Speaker attribution is unverified/),
  ).toBeVisible();
});

test("named action feedback distinguishes missing face evidence, frames and speech", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.route("**/search", (route) => {
    const { query } = route.request().postDataJSON();
    const both = query.includes("speaking");
    const missing = query.includes("running");
    return route.fulfill({
      json: {
        state: missing ? "partial" : "complete",
        citations: [],
        items: [],
        retrieval: {
          missing: missing ? ["visual"] : [],
          items: [],
          person: {
            label: "Alex Rivera",
            channels: query.includes("jumping") ? [] : ["face", "voice"],
            required: both ? ["face", "voice"] : ["face"],
            topic: "",
            visual: query.split(" ")[2],
          },
        },
      },
    });
  });
  const field = page.getByRole("textbox", { name: "Search subtitles" });
  const summary = page.getByRole("region", { name: "Reviewed labels" });
  async function submit(text: string) {
    await field.fill("Alex Rivera " + text);
    await field.press("Enter");
  }
  await submit("backflipping");
  await expect(summary).toContainText("No indexed frame matched the scene");
  await expect(summary).not.toContainText(/voice|who spoke/i);
  await submit("jumping");
  await expect(summary).toContainText("No reviewed face label");
  await expect(
    summary.getByRole("link", { name: "Review face labels" }),
  ).toBeVisible();
  await submit("running");
  await expect(summary).toContainText("Visual search was unavailable");
  await submit("backflipping while speaking");
  await expect(summary).toContainText(
    "No indexed moment met all the requested conditions",
  );
  await expect(summary).not.toContainText("No matching face and voice overlap");
});

test("All media distinguishes shared labels from a required face and voice overlap", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const video_id = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  const signal = { at: 1000, score: 1, text: "Alex Rivera" };
  await page.route("**/search", (route) => {
    const both = route.request().postDataJSON().query.includes("speaking");
    const hit = {
      video_id,
      title: "Station",
      id: "pair",
      start_ms: 1000,
      end_ms: 1400,
      rank_score: 0.03,
      matches: { face: signal, voice: signal },
    };
    return route.fulfill({
      json: {
        state: "complete",
        citations: [],
        items: [],
        retrieval: {
          missing: [],
          person: {
            label: "Alex Rivera",
            channels: ["face", "voice"],
            required: both ? ["face", "voice"] : [],
            topic: "",
            visual: "",
          },
          items: both
            ? []
            : [
                hit,
                {
                  ...hit,
                  id: "turn",
                  title: "Departure",
                  matches: { voice: signal },
                },
              ],
        },
      },
    });
  });
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("Alex Rivera");
  await query.press("Enter");
  await expect(
    page.getByRole("heading", { name: "Moments with Alex Rivera" }),
  ).toBeVisible();
  const cards = page.locator(".cards .card");
  await expect(cards).toHaveCount(2);
  await expect(cards.first()).toContainText("Face + voice · Alex Rivera");
  await expect(cards.last()).toContainText("Voice label · Alex Rivera");
  await expect(page.getByText("No literal transcript match.")).toHaveCount(0);
  await query.fill("Alex Rivera speaking on screen");
  await query.press("Enter");
  await expect(
    page.getByText(/No matching face and voice overlap/),
  ).toBeVisible();
  await expect(cards).toHaveCount(0);
});

test("Present results, explanations and grounded answers", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("textbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  // The decoder starts on intersection, even with a tall catalog header.
  const poster = page.locator(".match-card").first().locator("canvas");
  await poster.scrollIntoViewIfNeeded();
  await expect(poster).toBeInViewport();
  await expect(poster).toHaveAttribute("data-ready", "true");
  await expect(page.locator(".match-card").first()).toContainText(
    "Source checked",
  );
  await page.getByText("Why this matched").first().click();
  await expect(page.getByText(/SRT sidecar/).first()).toBeVisible();
});

test("answer only questions supported by authorized cues", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill('When do the subtitles mention "Blue Lantern"?');
  await box.press("Enter");
  const answer = page.getByRole("region", { name: "Subtitle evidence" });
  await expect(answer).toContainText("00:00:04.000");
  await page.screenshot({
    path: "../../.local/screens/search.png",
    fullPage: true,
  });
  await answer.getByRole("link").click();
  await page
    .getByRole("dialog", { name: "Clip preview" })
    .getByRole("link", { name: "Open recording" })
    .click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await page.getByRole("link", { name: "Back to search" }).click();
  await expect(answer).toBeVisible();
  await box.fill('Who carried "Blue Lantern"?');
  await box.press("Enter");
  await expect(answer).toHaveCount(0);
  await expect(page.getByText(/cannot establish/)).toBeVisible();
});

test("saved definitions reload and rerun under the current account", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill('"Blue Lantern"');
  const recording = page.getByLabel("Recording", { exact: true });
  await expect(recording).toBeVisible();
  const video = (await recording.locator("option").allTextContents()).findIndex(
    (title) => /lantern/i.test(title),
  );
  expect(video).toBeGreaterThan(0);
  await recording.selectOption({ index: video });
  const previous = await recording.inputValue();
  await page.getByRole("button", { name: "Save search" }).click();
  const rerun = page.getByRole("button", { name: /Run saved search/ }).first();
  await expect(rerun).toBeVisible();
  await page.reload();
  await rerun.click();
  await expect(recording).toHaveValue(previous);
  await expect(box).toHaveValue('"Blue Lantern"');
  await expect(page.getByRole("article").first()).toBeVisible();
  await page
    .getByRole("button", { name: /Delete saved search/ })
    .first()
    .click();
  await expect(page.getByText("Search removed")).toBeVisible();
});

test("preview face boxes and speaker turns toggle independently and clear across gaps", async ({
  page,
}) => {
  await enter(page);
  await page.route("**/timeline?start_ms=*", (route) =>
    route.fulfill({
      json: {
        start_ms: 0,
        end_ms: 15000,
        more: false,
        items: [
          {
            kind: "voice",
            fragment_id: "v",
            label: "Lee",
            start_ms: 3900,
            end_ms: 4600,
          },
          {
            kind: "voice",
            fragment_id: "w",
            label: "Dana",
            start_ms: 4200,
            end_ms: 4700,
          },
          {
            kind: "face",
            fragment_id: "f",
            label: "River",
            start_ms: 4000,
            end_ms: 5200,
          },
        ],
        samples: [
          { fragment_id: "f", at: 4000, box: [0.12, 0.23, 0.32, 0.58] },
          { fragment_id: "f", at: 4200, box: [0.51, 0.25, 0.73, 0.6] },
        ],
      },
    }),
  );
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("textbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  const poster = page.locator(".match-card .preview").first();
  const faces = page.getByRole("switch", { name: "Face boxes" });
  const speakers = page.getByRole("switch", { name: "Speaker labels" });
  await expect(poster).toBeVisible();
  await expect(faces).toHaveAttribute("aria-checked", "false");
  await expect(speakers).toHaveAttribute("aria-checked", "false");
  await expect(poster.getByTestId("track-box")).toHaveCount(0);
  await expect(poster.locator(".preview-speaker")).toHaveCount(0);
  await faces.click();
  // Saved searches can push this lazy poster below the initial viewport.
  await poster.scrollIntoViewIfNeeded();
  await expect(poster.locator("canvas")).toHaveAttribute("data-ready", "true");
  await expect(poster.getByTestId("track-name")).toHaveText("River");
  await expect(poster.locator(".preview-speaker")).toHaveCount(0);
  await speakers.click();
  await expect(poster.locator(".preview-speaker")).toContainText("Lee");
  await expect(poster.locator(".preview-speaker")).toContainText("Voice track");
  await expect(
    page.getByText("Voice labels do not identify which face is speaking."),
  ).toBeVisible();
  await faces.click();
  await expect(poster.getByTestId("track-box")).toHaveCount(0);
  await expect(poster.locator(".preview-speaker")).toBeVisible();
  await page
    .getByRole("link", { name: /Play moment in/ })
    .first()
    .click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  const slider = dialog.getByRole("slider", { name: "Clip position" });
  await slider.fill("4200");
  await expect(dialog.locator(".preview-speaker")).toContainText("Lee");
  await expect(dialog.locator(".preview-speaker")).toContainText("Dana");
  await expect(dialog.locator(".preview-speaker")).toContainText(
    "Overlapping voices",
  );
  await expect(dialog.getByTestId("track-box")).toHaveCount(0);
  await dialog.getByRole("switch", { name: "Face boxes" }).click();
  await expect(dialog.getByTestId("track-name")).toHaveText("River");
  await expect(dialog.getByTestId("track-box")).toHaveAttribute(
    "style",
    /left: 51%/,
  );
  await dialog.screenshot({
    path: "../../.local/screens/search-preview-tracks.png",
  });
  await slider.fill("4460");
  await expect(dialog.getByTestId("track-box")).toHaveCount(0);
  await slider.fill("4700");
  await expect(dialog.locator(".preview-speaker")).toHaveCount(0);
  await dialog.getByRole("switch", { name: "Speaker labels" }).click();
  await slider.fill("4000");
  await expect(dialog.getByTestId("track-box")).toHaveAttribute(
    "style",
    /left: 12%/,
  );
  await expect(dialog.locator(".preview-speaker")).toHaveCount(0);
  await expect(dialog.locator("video")).toHaveJSProperty("paused", true);
  await page.setViewportSize({ width: 320, height: 780 });
  expect(
    await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBeTruthy();
  await dialog.getByRole("button", { name: "Close clip" }).click();
  await expect(poster.locator(".preview-speaker")).toHaveCount(0);
  await expect(faces).toHaveAttribute("aria-checked", "true");
});

test("Play and replay a bounded cue without losing the search", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.addInitScript(() =>
    localStorage.setItem(
      "clip-context-seconds",
      JSON.stringify({ before: 2, after: 2 }),
    ),
  );
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  const result = page.getByRole("link", { name: /Play moment in/ }).first();
  await expect(page.locator(".match-card .clip-trigger").first()).toContainText(
    "00:00:02.000 – 00:00:07.300",
  );
  await result.click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await expect(dialog).toBeVisible();
  const range = dialog.getByRole("slider", { name: "Clip position" });
  await expect(dialog).toHaveCSS("animation-name", "dialog-enter");
  await expect(range).toHaveCSS("animation-name", "none");
  const glyph = dialog.locator(".clip-toggle path").first();
  await expect(glyph).toHaveCSS("transition-property", "d");
  await expect(range).toBeEnabled();
  await expect(range).toHaveAttribute("min", "2000");
  await expect(range).toHaveAttribute("max", "7300");
  await expect(dialog.getByText("00:00:04.000 – 00:00:05.300")).toBeVisible();
  await expect(dialog.getByText("00:00:02.000 – 00:00:07.300")).toBeVisible();
  await page.screenshot({ path: "../../.local/screens/clip-window.png" });
  await expect(dialog.getByRole("button", { name: "Replay clip" })).toBeVisible(
    { timeout: 9000 },
  );
  const movie = dialog.locator("video");
  await expect(movie).toHaveJSProperty("paused", true);
  await expect(movie).toHaveJSProperty("currentTime", 7.3);
  await dialog.getByRole("button", { name: "Replay clip" }).click();
  await expect(movie).toHaveJSProperty("paused", false);
  const replay = await movie.evaluate((v: HTMLVideoElement) => v.currentTime);
  expect(replay).toBeGreaterThanOrEqual(2);
  expect(replay).toBeLessThan(4);
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  await expect(
    dialog.getByRole("button", { name: "Resume clip" }),
  ).toBeVisible();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(glyph).toHaveCSS("transition-property", "none");
  await dialog.getByRole("button", { name: "Jump to match" }).click();
  await expect(movie).toHaveJSProperty("currentTime", 4);
  const repeat = dialog.getByRole("button", { name: "Loop clip" });
  await repeat.click();
  await expect(repeat).toHaveAttribute("aria-pressed", "true");
  await expect(repeat.locator("svg")).toHaveCSS("animation-name", "none");
  await page.keyboard.press("j");
  await expect(movie).toHaveJSProperty("currentTime", 2);
  await page.keyboard.press("l");
  await expect(movie).toHaveJSProperty("currentTime", 7);
  await page.keyboard.press("k");
  await expect
    .poll(() => movie.evaluate((v: HTMLVideoElement) => v.currentTime))
    .toBeLessThan(4);
  await expect(movie).toHaveJSProperty("paused", false);
  await repeat.click();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(result).toBeFocused();
  await result.click();
  await expect(dialog).toBeVisible();
  await page.goBack();
  await expect(dialog).toHaveCount(0);
  await expect(result).toBeVisible();
  await expect(box).toHaveValue('"Blue Lantern"');
});

test("Local model selection checks URLs and requires approval before downloading", async ({
  page,
}) => {
  await enter(page);
  const urls = [
    "https://huggingface.co/google/embeddinggemma-2",
    "https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B",
  ];
  const actions: string[] = [];
  await page.route("**/models", async (route) => {
    if (route.request().method() === "POST") {
      const request = route.request().postDataJSON();
      expect(request.key).toBe("clip/qwen");
      expect(request.source).toBe(urls[1]);
      if (request.action === "download") expect(request.accepted).toBe(true);
      actions.push(request.action);
      return route.fulfill({ status: 202, json: { state: "running" } });
    }
    return route.fulfill({
      json: {
        items: ["gemma", "qwen"].map((key, i) => ({
          key: "clip/" + key,
          task: "Video clips",
          name: key,
          url: urls[i],
          sources: [urls[i]],
          present: !i || !!actions.length,
          active: !i,
          saved: actions.length === 2 ? !!i : !i,
          selectable: !i || !!actions.length,
          downloadable: !!i && !actions.length,
        })),
        operation: actions.length
          ? { key: "clip/qwen", action: actions.at(-1), state: "complete" }
          : null,
      },
    });
  });
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const url = page.getByLabel("Model URL");
  await url.fill("https://example.org/unknown");
  await expect(page.getByText(/Unrecognized model URL/)).toBeVisible();
  await url.fill(urls[1]);
  const download = page.getByRole("button", { name: "Download weights" });
  await expect(download).toBeDisabled();
  await page.getByLabel(/accept the model terms/).check();
  await download.click();
  await page.getByRole("button", { name: "Use this model" }).click();
  await expect(page.getByText(/Restart the API and worker/)).toBeVisible();
  expect(actions).toEqual(["download", "select"]);
});

test("Clip settings persist independent context, clamp to the recording and reset", async ({
  page,
}) => {
  await enter(page);
  const settings = page.getByRole("link", { name: "Settings", exact: true });
  await settings.click();
  const before = page.getByLabel("Seconds before match");
  const after = page.getByLabel("Seconds after match");
  await expect(before).toHaveValue("5");
  await expect(after).toHaveValue("5");
  await before.fill("-1");
  await expect(before).toHaveAttribute("aria-invalid", "true");
  await before.fill("0.75");
  await after.fill("0");
  await page.reload();
  await expect(before).toHaveValue("0.75");
  await expect(after).toHaveValue("0");
  async function preview() {
    await page.getByRole("link", { name: "Search", exact: true }).click();
    const box = page.getByRole("textbox", { name: "Search subtitles" });
    await box.fill('"Blue Lantern"');
    await box.press("Enter");
    await page
      .locator(".match-card")
      .first()
      .getByRole("button", { name: /Play clip/ })
      .click();
    const range = page.getByRole("slider", { name: "Clip position" });
    await expect(range).toBeEnabled();
    return range;
  }
  const range = await preview();
  await expect(range).toHaveAttribute("min", "3250");
  await expect(range).toHaveAttribute("max", "5300");
  await page.getByRole("link", { name: "Clip settings" }).click();
  await before.fill("60");
  await after.fill("60");
  await preview();
  await expect(range).toHaveAttribute("min", "0");
  await expect(range).toHaveAttribute("max", "14000");
  await page.setViewportSize({ width: 390, height: 844 });
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await page.screenshot({ path: "../../.local/screens/clip-narrow.png" });
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 1280, height: 800 });
  await settings.click();
  await page.getByRole("button", { name: "Reset to 5 seconds" }).click();
  await page.reload();
  await expect(before).toHaveValue("5");
  await expect(after).toHaveValue("5");
  await before.scrollIntoViewIfNeeded();
  await page.screenshot({ path: "../../.local/screens/clip-settings.png" });
});

test("rate a clip once without storing a search string in the feedback request", async ({
  page,
}) => {
  await enter(page);
  const library = await page
    .getByLabel("Library", { exact: true })
    .inputValue();
  const base = "/api/v1/libraries/" + library + "/search/feedback";
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  const stats = async () =>
    (await (await page.request.get(base + "/stats")).json()).transcript.useful;
  const before = await stats();
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill('"Blue Lantern"');
  await box.press("Enter");
  await page
    .locator(".match-card")
    .first()
    .getByRole("button", { name: /Play clip/ })
    .click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  const vote = page.waitForRequest((r) => r.url().endsWith(base));
  await dialog.getByRole("button", { name: "Useful match" }).click();
  const request = await vote;
  const data = request.postDataJSON();
  expect(data.at_ms).toBe(4000);
  expect(Object.keys(data).sort()).toEqual([
    "at_ms",
    "channel",
    "outcome",
    "video_id",
  ]);
  await expect(dialog.getByText(/Rating saved/)).toBeVisible();
  expect(await stats()).toBe(before + 1);
  const headers = {
    "X-CSRF": csrf,
    "Idempotency-Key": request.headers()["idempotency-key"],
  };
  expect((await page.request.post(base, { headers, data })).ok()).toBeTruthy();
  expect(await stats()).toBe(before + 1);
  expect(
    (
      await page.request.post(base, {
        headers,
        data: { ...data, outcome: "miss" },
      })
    ).status(),
  ).toBe(409);
  expect(
    (
      await page.request.post(base, {
        headers,
        data: { ...data, at_ms: 999999999 },
      })
    ).status(),
  ).toBe(404);
});

test("Ask checks current sources, scopes follow-ups and shows clip-only recovery", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Ask AI", exact: true }).click();
  const recording = page.getByLabel("Ask about a recording");
  const option = recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await option.waitFor({ state: "attached" });
  const video = await option.getAttribute("value");
  await recording.selectOption(video!);
  const question = page.getByLabel("Question", { exact: true });
  const answer = page.getByRole("article", { name: "Answer and sources" });
  const submit = async (text: string) => {
    await question.fill(text);
    const next = page.waitForResponse((r) => r.url().endsWith("/agent/query"));
    await question.press("Enter");
    const result = await next;
    expect(result.status()).toBe(200);
    return result.json();
  };
  const exact = await submit('"Blue Lantern"');
  expect(exact.state).toBe("grounded");
  expect(exact.items[0].explanation).toMatchObject({
    confidence: 3,
    metric: "filter",
    score: 1,
    reason: "exact",
  });
  const hit = exact.items[0];
  expect(hit).toMatchObject({ start_ms: 4000, video_id: video });
  await expect(answer.locator(".agent-answer")).toContainText("Blue Lantern");
  await expect(
    answer.getByRole("link", { name: "Review source 1", exact: true }),
  ).toContainText("00:00:04.000");
  await page.setViewportSize({ width: 390, height: 844 });
  const basis = answer.locator(".agent-hit .evidence-score").first();
  await expect(basis).toContainText("Source checked");
  await basis.getByText("Why this answer").click();
  await expect(basis.getByText(/contains the exact phrase/)).toBeVisible();
  await expect(
    answer.getByRole("button", { name: /Play clip/ }).first(),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await page.screenshot({
    path: "../../.local/screens/ask-sources.png",
    fullPage: true,
  });
  const api =
    "/api/v1/libraries/" +
    (await page.getByLabel("Library", { exact: true }).inputValue());
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  const stale = await page.request.post(api + "/agent/query", {
    headers: { "X-CSRF": csrf },
    data: {
      question: "What was said next?",
      scope: "transcript",
      video_id: video,
      anchor: {
        video_id: video,
        cue_id: hit.cue_id,
        version: hit.version + 1,
        direction: "next",
      },
    },
  });
  expect(stale.status()).toBe(409);
  await answer.getByRole("button", { name: "Next line" }).first().click();
  await expect(answer).toContainText("No supported answer");
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  const retry = await submit("Blue Lantern gala");
  expect(retry.state).toBe("matches");
  expect(retry.items[0].explanation).toMatchObject({
    reason: "retry",
    confidence: 1,
    metric: "fusion",
    votes: [{ source: "retry", rank: 1 }],
  });
  await answer.getByText("Why this clip").first().click();
  await expect(answer.getByText("Retry #1").first()).toBeVisible();
  await expect(answer).toContainText("Retried with a focused term");
  await expect(answer).toContainText("No verified answer");
  const missing = await submit('"unseen bicycle price"');
  expect(missing.state).toBe("insufficient");
  expect(
    missing.steps.some((step: { tool: string }) => step.tool === "correct"),
  ).toBe(false);
  await expect(answer.locator(".agent-answer")).toHaveCount(0);
});

test("Search hands Ask the submitted scope and a new library clears recent questions", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  const recording = page.getByLabel("Recording", { exact: true });
  const option = recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await option.waitFor({ state: "attached" });
  const video = await option.getAttribute("value");
  await recording.selectOption(video!);
  await page
    .getByRole("textbox", { name: /Search subtitles/ })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  await page
    .getByRole("link", { name: "Review this search with Ask AI" })
    .click();
  await expect(page.getByLabel("Question", { exact: true })).toHaveValue(
    '"Blue Lantern"',
  );
  await expect(page.getByLabel("Ask about a recording")).toHaveValue(video!);
  await expect(
    page.getByRole("button", { name: "Transcript", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.locator(".agent-answer")).toContainText("Blue Lantern");
  await page
    .getByLabel("Library", { exact: true })
    .selectOption({ label: "Workshop" });
  await page.getByRole("link", { name: "Ask AI", exact: true }).click();
  await expect(page.getByLabel("Question", { exact: true })).toHaveValue("");
  await expect(page.getByText("Recent questions")).toHaveCount(0);
  await expect(page.locator(".agent-answer")).toHaveCount(0);
});

test("Measure all indexed intervals before paging and play the evidence", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const recording = page.getByLabel("Recording", { exact: true });
  const item = recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await item.waitFor({ state: "attached" });
  await recording.selectOption((await item.getAttribute("value"))!);
  const box = page.getByRole("textbox", { name: /Search subtitles/ });
  async function run(q: string) {
    await box.fill(q);
    const result = page.waitForResponse(
      (r) => r.url().endsWith("/search") && r.request().method() === "POST",
    );
    await box.press("Enter");
    const response = await result;
    expect(response.status()).toBe(200);
    return (await searchResponse(response)).measure;
  }
  const expected = await run('How many times was "Blue Lantern" said?');
  expect(expected).toMatchObject({
    count: 1,
    total_ms: 1300,
    recordings: 1,
    more: false,
  });
  const panel = page.getByRole("region", { name: "Indexed matches" });
  await expect(page.getByText(/No visual results/)).toHaveCount(0);
  await expect(panel.getByRole("heading")).toHaveText("1 matching interval");
  await expect(panel.getByText("00:00:04.000 – 00:00:05.300")).toBeVisible();
  await panel.getByRole("button", { name: /Play clip/ }).click();
  const position = page.getByRole("slider", { name: "Clip position" });
  await expect(position).toHaveAttribute("min", "0");
  await expect(position).toHaveAttribute("max", "10300");
  await page.keyboard.press("Escape");
  await expect(panel).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: "../../.local/screens/intervals-mobile.png",
    fullPage: true,
  });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await run('last "Blue Lantern"');
  await expect(panel.getByRole("heading")).toHaveText(
    "Last match in each recording",
  );
  await run('duration of "Blue Lantern"');
  await expect(panel.getByRole("heading")).toContainText("00:00:01.300");
  await run('count "not-in-this-recording"');
  await expect(panel.getByRole("heading")).toHaveText("0 matching intervals");
  await run('count voice "Absent"');
  await expect(panel.getByRole("heading")).toHaveText(
    "No searchable index for this selection",
  );
});
