import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { enter } from "./studio";

test("swiping a saved search reveals actions and only confirmed deletion collapses the row", async ({
  page,
}) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  const entries = ["Sea birds", "River walk"].map((query) => ({
    query,
    id: crypto.randomUUID(),
    mode: "fast",
    language: "",
  }));
  let deletes = 0,
    runs = 0;
  let confirm!: () => void;
  const wait = new Promise<void>((resolve) => {
    confirm = resolve;
  });
  await page.route("**/saved-searches", (route) =>
    route.fulfill({ json: { items: entries } }),
  );
  await page.route("**/saved-searches/*", async (route) => {
    if (++deletes === 1) return route.fulfill({ status: 503 });
    await wait;
    return route.fulfill({ status: 204 });
  });
  await page.route("**/api/**/search", (route) => {
    runs++;
    return route.fulfill({ json: { items: [] } });
  });
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const row = page.locator(".saved .row").first();
  const run = page.getByRole("button", { name: "Run saved search Sea birds" });
  const remove = page.getByRole("button", {
    name: "Delete saved search Sea birds",
  });
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await run.hover();
  const start = (await run.boundingBox())!;
  await page.mouse.down();
  await page.mouse.move(start.x + 4, start.y + 18, { steps: 6 });
  await page.mouse.up();
  await expect(row).toHaveAttribute("data-open", "true");
  expect([deletes, runs]).toEqual([0, 0]);
  await expect(field).toHaveValue("");
  await page
    .getByRole("button", { name: "Edit saved search Sea birds" })
    .click();
  await expect(field).toHaveValue("Sea birds");
  expect(runs).toBe(0);
  await remove.click();
  await expect(page.getByText(/Could not update saved searches/)).toBeVisible();
  await expect(run).toBeVisible();
  await page.evaluate(() => {
    document.addEventListener("animationstart", (e) => {
      if (e.animationName === "saved-collapse")
        document.documentElement.dataset.collapse = "yes";
    });
  });
  await remove.press("Enter");
  await expect(remove).toBeDisabled();
  await expect(run).toBeVisible();
  await expect(page.locator("html")).not.toHaveAttribute(
    "data-collapse",
    "yes",
  );
  confirm();
  await expect(run).toHaveCount(0);
  await expect(page.locator("html")).toHaveAttribute("data-collapse", "yes");
  await expect(page.locator(".saved-gap")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Run saved search River walk" }),
  ).toBeFocused();
  expect([deletes, runs]).toEqual([2, 0]);
});

test("saved search hearts reflect the confirmed query, options and removal", async ({
  page,
}) => {
  let saved = false;
  let fail = true;
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  const id = crypto.randomUUID();
  await page.route("**/saved-searches", async (route) => {
    if (route.request().method() === "GET")
      return route.fulfill({ json: { items: [] } });
    if (fail) {
      fail = false;
      return route.fulfill({ status: 503 });
    }
    await wait;
    saved = true;
    return route.fulfill({ json: { ...route.request().postDataJSON(), id } });
  });
  await page.route("**/saved-searches/" + id, (route) => {
    expect(route.request().method()).toBe("DELETE");
    saved = false;
    return route.fulfill({ status: 204 });
  });
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await field.fill("field recording");
  const heart = page.getByRole("button", { name: /^(Save|Unsave) search$/ });
  const fill = heart.locator(".heart-wave");
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await heart.press("Enter");
  await expect(page.getByText(/Could not update saved searches/)).toBeVisible();
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await heart.click();
  await expect(heart).toBeDisabled();
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await field.fill("new draft");
  release();
  await expect(page.getByText("Search saved")).toBeVisible();
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await field.fill("field recording");
  await expect(heart).toHaveAttribute("aria-pressed", "true");
  await expect(fill).toHaveCSS("transform", "none");
  expect(saved).toBe(true);
  await page.setViewportSize({ width: 320, height: 760 });
  await expect(heart).toHaveCSS("height", "44px");
  const rerank = page.getByRole("switch", { name: "Reranker" });
  await rerank.click();
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await expect(heart).toHaveCSS("height", "44px");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await rerank.click();
  await expect(heart).toHaveAttribute("aria-pressed", "true");
  await expect(fill).toHaveCSS("transition-duration", "0s");
  await heart.press("Space");
  await expect(page.getByText("Search removed")).toBeVisible();
  await expect(heart).toHaveAttribute("aria-pressed", "false");
  await expect(fill).not.toHaveCSS("transform", "none");
  expect(saved).toBe(false);
});

test("the search illustration follows the selected type and stops for reduced motion", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const title = page.getByRole("heading", {
    name: "Find moments",
    exact: true,
  });
  const signal = title.locator(".search-signal");
  await expect(signal).toHaveAttribute("aria-hidden", "true");
  await expect(signal.locator("line").first()).toHaveCSS(
    "animation-name",
    "signal-rise",
  );
  const type = (name: string) =>
    page
      .getByRole("group", { name: "Search type" })
      .getByRole("button", { name, exact: true });
  const symbol = () => signal.locator("svg").innerHTML();
  const all = await symbol();
  const transcriptIcon = type("Transcript").locator("svg");
  await expect(transcriptIcon).toHaveAttribute("aria-hidden", "true");
  await expect(transcriptIcon).toHaveCSS("animation-name", "none");
  const freeze = await page.addStyleTag({
    content: ".search-signal > svg { animation-play-state: paused }",
  });
  await type("Transcript").press("Enter");
  const underline = () =>
    type("Transcript").evaluate(
      (el) => getComputedStyle(el, "::after").animationName,
    );
  await expect.poll(underline).toBe("mode-glide");
  await expect(type("Transcript")).toBeFocused();
  await expect(transcriptIcon).toHaveCSS("animation-name", "mode-select");
  const swap = () =>
    signal.locator("svg").evaluate((el) => {
      const effect = el.getAnimations()[0]?.effect as
        KeyframeEffect | undefined;
      return (
        effect
          ?.getKeyframes()
          .some((frame) => String(frame.filter).startsWith("blur(")) ?? false
      );
    });
  await expect.poll(swap).toBe(true);
  await freeze.evaluate((node) => {
    node.parentNode?.removeChild(node);
  });
  await expect(page.locator(".composer")).not.toHaveCSS("box-shadow", "none");
  await expect.poll(() => transcriptIcon.innerHTML()).toBe(await symbol());
  const query = page
    .getByRole("search", { name: "Find moments" })
    .getByRole("textbox", { name: "Search subtitles" });
  await query.focus();
  const focusEffect = () =>
    page
      .locator(".composer")
      .evaluate((form) => getComputedStyle(form, "::before").animationName);
  await expect.poll(focusEffect).toBe("composer-scan");
  expect(
    await page
      .locator(".composer")
      .evaluate((el) => getComputedStyle(el, "::before").backgroundImage),
  ).toContain("in oklch");
  await query.fill("a quiet room");
  await expect(query).toHaveValue("a quiet room");
  await expect.poll(symbol).not.toBe(all);
  await expect(signal.locator("svg")).toHaveCSS(
    "animation-name",
    "signal-lock",
  );
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect.poll(focusEffect).toBe("none");
  expect(await swap()).toBe(false);
  await expect.poll(underline).toBe("none");
  await expect(transcriptIcon).toHaveCSS("animation-name", "none");
  await expect(signal.locator("line").first()).toHaveCSS(
    "animation-name",
    "none",
  );
  await page.setViewportSize({ width: 820, height: 400 });
  await expect(query).toHaveCSS("max-height", "152px");
  await expect(query).toHaveValue("a quiet room");
  await page.setViewportSize({ width: 320, height: 720 });
  await type("All media").press("Enter");
  await expect(query).toHaveValue("a quiet room");
  const scan = await new AxeBuilder({ page })
    .withRules(["aria-allowed-role", "label-content-name-mismatch"])
    .analyze();
  expect(scan.violations.map((v) => v.id)).toEqual([]);
  await expect(signal).toBeVisible();
  expect(await symbol()).toBe(all);
  expect(
    await signal.evaluate((el) => el.getAnimations({ subtree: true }).length),
  ).toBe(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    320,
  );
});

test("the search shortcut is available as soon as the field appears", async ({
  page,
}) => {
  await enter(page);
  await page.evaluate(() => {
    const observer = new MutationObserver(() => {
      const field = document.querySelector('[role="search"] textarea');
      if (!field) return;
      observer.disconnect();
      const shortcut = new KeyboardEvent("keydown", {
        key: "/",
        bubbles: true,
        cancelable: true,
      });
      document.activeElement?.dispatchEvent(shortcut);
    });
    observer.observe(document.body, { childList: true, subtree: true });
  });
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await expect(field).toBeFocused();
});

test("focus and clear the active search without changing filters, composing text or submitting", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await expect(field).toBeVisible();
  const submitted: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/search"))
      submitted.push(r.url());
  });
  await page.keyboard.press("/");
  await expect(field).toBeFocused();
  await field.fill("மீரா العربية");
  await field.press("/");
  await expect(field).toHaveValue("மீரா العربية/");
  await field.dispatchEvent("keydown", { key: "Enter", isComposing: true });
  const language = page.getByLabel("Subtitle language");
  await language.selectOption("ta");
  await page.getByRole("button", { name: "Clear query" }).click();
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("");
  await expect(language).toHaveValue("ta");
  await page.getByRole("button", { name: "Sounds", exact: true }).click();
  await expect(field).toHaveValue("Sounds");
  await expect(field).toBeFocused();
  await page.setViewportSize({ width: 375, height: 667 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.keyboard.press("/");
  await expect(page.getByRole("dialog").locator(":focus")).toHaveCount(1);
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Video frames", exact: true }).click();
  await page.keyboard.press("/");
  await expect(page.getByLabel("Describe a scene")).toBeFocused();
  await page.getByRole("button", { name: "Sequence", exact: true }).click();
  await page.keyboard.press("/");
  await expect(page.getByLabel("First description")).toBeFocused();
  expect(submitted).toEqual([]);
});

test("switch search presets from All media without losing the draft or filters", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const tab = (name: string) => page.getByRole("button", { name, exact: true });
  const mode = page.getByRole("combobox", { name: "Mode", exact: true });
  const recording = page.getByLabel("Recording", { exact: true });
  const language = page.getByLabel("Subtitle language");
  const query = page.getByRole("textbox", { name: /Search subtitles/ });
  const [video] = await recording.selectOption({ label: "lantern.mp4" });
  await language.selectOption("ta");
  await query.fill('"Blue Lantern"');
  await expect(tab("All media")).toHaveAttribute("aria-pressed", "true");
  await expect(mode).toBeEnabled();
  await mode.selectOption("exhaustive");
  await expect(mode).toHaveValue("exhaustive");
  await expect(tab("Transcript")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText(/Fast returns to All media/)).toBeVisible();
  await expect(query).toHaveValue('"Blue Lantern"');
  await expect(recording).toHaveValue(video);
  await expect(language).toHaveValue("ta");
  await language.selectOption("");
  async function search() {
    const sent = page.waitForResponse(
      (r) => r.url().endsWith("/search") && r.request().method() === "POST",
    );
    await query.press("Enter");
    const response = await sent;
    expect(response.ok()).toBeTruthy();
    await expect(page.getByRole("article").first()).toBeVisible();
    return response.request().postDataJSON();
  }
  expect(await search()).toMatchObject({
    mode: "exhaustive",
    filters: { channels: ["subtitle"], video_ids: [video] },
  });
  await mode.selectOption("fast");
  await expect(tab("All media")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("article")).toHaveCount(0);
  expect(await search()).toMatchObject({
    mode: "fast",
    filters: { channels: [], video_ids: [video] },
  });
  await tab("Transcript").click();
  await mode.selectOption("exhaustive");
  await mode.selectOption("fast");
  await expect(tab("Transcript")).toHaveAttribute("aria-pressed", "true");
  await mode.selectOption("exhaustive");
  await tab("All media").click();
  await expect(mode).toHaveValue("fast");
  await tab("Scene + speech").click();
  await expect(mode).toHaveValue("fast");
  await expect(mode.locator("option")).toHaveCount(2);
  await mode.selectOption("accurate");
  await page.getByRole("switch", { name: "Reranker" }).uncheck();
  const scene =
    "Two people carrying a long canoe toward a quiet lake while wearing blue jackets and walking on a wooden pier beside a line of small trees with orange leaves near the old lighthouse";
  await page.getByLabel("Scene description").fill(scene);
  const spoken = page.getByLabel("Spoken words");
  await spoken.fill("Blue Lantern");
  const response = page.waitForResponse("**/search");
  await spoken.press("Enter");
  const reply = await response;
  expect(reply.ok()).toBeTruthy();
  expect(reply.request().postDataJSON()).toMatchObject({
    mode: "accurate",
    rerank: false,
    query: `show "${scene}" during "Blue Lantern"`,
    filters: { channels: [], video_ids: [video] },
  });
  await mode.selectOption("fast");
  await expect(page.getByLabel("Scene description")).toHaveValue(scene);
  await expect(spoken).toHaveValue("Blue Lantern");
});

test("Build a multilingual search composer", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const field = page.getByRole("textbox", { name: "Search subtitles" });
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
  await field.fill("மீரா العربية");
  await field.press("Shift+Enter");
  await expect(field).toHaveValue(/\n/);
  await field.fill('"Blue Lantern"');
  await expect(page.getByText("Exact phrase", { exact: true })).toBeVisible();
  await field.press("Enter");
  await expect(page.getByRole("article").first()).toBeVisible();
});

test("Search and Ask AI accept track IDs without broadening a missing reference", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  const id = crypto.randomUUID();
  for (const name of ["Face ID 1", "Voice ID 1"]) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(box).toHaveValue(name);
  }
  await box.fill("Voice ID incomplete");
  await box.press("Enter");
  await expect(page.getByRole("alert")).toContainText("complete ID");
  await box.fill("Face ID " + id);
  await box.press("Enter");
  await expect(page.getByText(/No matching indexed clips/)).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Face appearances" }),
  ).toBeVisible();
  await page
    .getByRole("link", { name: "Review this search with Ask AI" })
    .click();
  const question = page.getByLabel("Question", { exact: true });
  await expect(question).toHaveValue("Face ID " + id);
  await question.fill(id);
  const request = page.waitForResponse((r) => r.url().endsWith("/agent/query"));
  await question.press("Enter");
  const result = await (await request).json();
  expect(result).toMatchObject({
    strategy: "track",
    items: [],
    state: "insufficient",
  });
  expect(result.steps.some((s: { tool: string }) => s.tool === "correct")).toBe(
    false,
  );
  await expect(page.getByText("Track lookup")).toBeVisible();
  expect(page.url()).not.toContain(id);
});

test("track pages retain the submitted track ID and recording", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const recording = page.getByLabel("Recording", { exact: true });
  const choice = recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first();
  await choice.waitFor({ state: "attached" });
  const video = await choice.getAttribute("value");
  await recording.selectOption(video!);
  const track = crypto.randomUUID();
  const query = "Voice ID " + track;
  const requested: number[] = [];
  await page.route("**/search", async (route) => {
    const r = route.request().postDataJSON();
    expect(r.query).toBe(query);
    expect(r.filters.video_ids).toEqual([video]);
    expect(r.limit).toBe(20);
    requested.push(r.offset);
    const hit = {
      id: track,
      group_id: track,
      fragment_id: crypto.randomUUID(),
      kind: "voice",
      original: "Voice 1",
      video_id: video,
      title: "lantern.mp4",
      label: "Track page " + (r.offset === 0 ? "one" : "two"),
      start_ms: 4000,
      end_ms: 5300,
    };
    await route.fulfill({
      json: {
        items: [],
        citations: [],
        track_kind: "voice",
        tracks: { items: [hit], more: !r.offset },
        state: "complete",
      },
    });
  });
  const box = page.getByRole("textbox", { name: "Search subtitles" });
  await box.fill(query);
  await box.press("Enter");
  const clips = page.locator(".track-result");
  await expect(clips).toContainText("Track page one");
  await page.getByRole("button", { name: "Next clips" }).click();
  await expect(clips).toContainText("Track page two");
  await expect(page.getByRole("button", { name: "Next clips" })).toBeDisabled();
  async function returnToSearch() {
    await page.getByRole("link", { name: "Jobs", exact: true }).click();
    await expect(clips).toHaveCount(0);
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await expect(box).toHaveValue(query);
    await expect(recording).toHaveValue(video!);
  }
  await returnToSearch();
  await expect(clips).toContainText("Track page two");
  await page.getByRole("button", { name: "Previous clips" }).click();
  await expect(clips).toContainText("Track page one");
  await returnToSearch();
  await expect(clips).toContainText("Track page one");
  expect(requested).toEqual([0, 20, 0]);
});

test("opening Search never resubmits Accurate, frame, clip or sequence requests", async ({
  page,
}) => {
  await enter(page);
  const nav = (name: string) =>
    page.getByRole("link", { name, exact: true }).click();
  const queries: string[] = [];
  await page.route(
    /\/api\/v1\/libraries\/[^/]+\/search(\/(frames|clips|sequence))?$/,
    (route) => {
      const request = route.request();
      queries.push(
        request.postDataJSON().mode ?? request.url().split("/").pop(),
      );
      return route.fulfill({
        json: {
          items: [],
          citations: [],
          state: "complete",
          frame_count: 0,
          clip_count: 0,
        },
      });
    },
  );
  await nav("Search");
  for (const tab of ["All media", "Video frames", "Video clips", "Sequence"]) {
    await page.getByRole("button", { name: tab, exact: true }).click();
    if (tab === "All media") {
      await page.getByLabel("Mode", { exact: true }).selectOption("accurate");
      await page
        .getByRole("textbox", { name: /Search subtitles/ })
        .fill("women walking under an umbrella");
      await page.getByRole("button", { name: "Find moments" }).click();
    } else if (tab === "Sequence") {
      await page.getByLabel("First description").fill("rain");
      await page.getByLabel("Then description").fill("umbrella");
      await page.getByRole("button", { name: "Find sequences" }).click();
    } else {
      const field = page.getByLabel(
        tab === "Video frames" ? "Describe a scene" : "Describe an action",
      );
      await field.fill("umbrella");
      await field.press("Enter");
    }
    const activity = page.getByRole("region", { name: "Search activity" });
    await expect(activity).toBeVisible();
    await expect(
      activity.getByRole("button", { name: "Stop search" }),
    ).toHaveCount(0);
    await nav("Jobs");
    await expect(activity).toHaveCount(0);
    await nav("Search");
    await expect(activity).toBeVisible();
  }
  expect(queries).toEqual(["accurate", "frames", "clips", "sequence"]);
});

test("example choices expand in place, reveal secondary queries and return focus", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const examples = page.getByRole("region", { name: "Example searches" });
  const toggle = examples.getByRole("button", { name: "More examples" });
  const sample = examples.getByRole("button", {
    name: "Screen text",
    exact: true,
  });
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await expect(examples.getByRole("button")).toHaveCount(7);
  await expect(sample).toHaveCount(0);
  const group = await examples.elementHandle();
  await toggle.press("Enter");
  const fewer = examples.getByRole("button", { name: "Fewer examples" });
  await expect(fewer).toBeFocused();
  await expect(fewer).toHaveAttribute("aria-expanded", "true");
  await expect(examples.getByRole("button")).toHaveCount(12);
  await expect(sample).toBeVisible();
  await expect(
    examples.getByRole("button", { name: 'When is "Blue Lantern" mentioned?' }),
  ).toHaveCSS("white-space", "nowrap");
  await expect(examples.locator(".extra-examples").first()).toHaveCSS(
    "animation-name",
    "reveal-examples",
  );
  await expect(fewer.locator("svg").first()).toHaveCSS("filter", "blur(3px)");
  expect(await group.evaluate((el) => el.isConnected)).toBe(true);
  await sample.press("Escape");
  await expect(toggle).toBeFocused();
  await expect(sample).toHaveCount(0);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 320, height: 700 });
  await toggle.click();
  await expect(examples.locator(".extra-examples").first()).toHaveCSS(
    "animation-name",
    "none",
  );
  await expect(fewer.locator("svg").first()).toHaveCSS("filter", "none");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await sample.click();
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("Screen text");
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  await expect(examples.getByRole("button")).toHaveCount(3);
});

test("highlight literal text without changing a cited subtitle or its writing direction", async ({
  page,
}) => {
  const id = crypto.randomUUID();
  const excerpt = "انظر إلى C++ [0] ثم c++ [0] <script> ٠١٢";
  const hit = {
    id,
    video_id: crypto.randomUUID(),
    start_ms: 4000,
    end_ms: 6300,
    title: "Sunrise.mp4",
    language: "ar",
    excerpt,
  };
  await page.route("**/api/**/search", (r) =>
    r.fulfill({
      json: {
        items: [hit],
        citations: [{ id, method: "srt" }],
        answer: { claims: [{ citation_ids: [id], text: excerpt }] },
        state: "complete",
      },
    }),
  );
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const field = page.getByRole("textbox", { name: /Search subtitles/ });
  await field.fill('When do the subtitles mention "C++ [0]"?');
  await field.press("Enter");
  const answer = page.getByRole("region", { name: "Subtitle evidence" });
  const quote = answer.getByRole("blockquote");
  const caption = page.locator(".match-card .excerpt").first();
  await expect(quote).toHaveText(excerpt);
  await expect(quote).toHaveCSS("direction", "rtl");
  await expect(quote).toHaveAttribute("lang", "ar");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  const scan = await new AxeBuilder({ page })
    .include(".match-card")
    .include(".source-quote")
    .withRules(["label-content-name-mismatch", "color-contrast"])
    .analyze();
  expect(scan.violations.map((v) => v.id)).toEqual([]);
  expect(
    await quote.evaluate((el) => getComputedStyle(el, "::before").position),
  ).toBe("absolute");
  for (const block of [quote, caption]) {
    await expect(block.locator("mark")).toHaveText(["C++ [0]", "c++ [0]"]);
    await expect(block.locator("script")).toHaveCount(0);
    await expect(block).toHaveText(excerpt);
  }
  await page.setViewportSize({ width: 320, height: 700 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await field.fill('"C++ [1]"');
  await field.press("Enter");
  await expect(quote).toHaveText(excerpt);
  await expect(quote.locator("mark")).toHaveCount(0);
});

test("the activity signal becomes a check and flags a changed ranking only", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const field = page.getByRole("textbox", { name: "Search subtitles" });
  const video = await page
    .getByRole("combobox", { name: "Recording", exact: true })
    .locator("option")
    .nth(1)
    .getAttribute("value");
  await page.evaluate((video_id) => {
    const original = window.fetch.bind(window);
    window.fetch = async (url, options) => {
      if (!String(url).endsWith("/search") || options?.method !== "POST")
        return original(url, options);
      const items = ["Morning", "Noon"].map((title, i) => ({
        video_id,
        title,
        id: "cue-" + i,
        language: "en",
        excerpt: "Blue Lantern",
        score: 1,
        start_ms: 100 + i * 1000,
        end_ms: 900 + i * 1000,
      }));
      const scenes = items.map((cue) => ({
        ...cue,
        id: "scene-" + cue.id,
        cue_id: cue.id,
        rank_score: 0.7,
        matches: {
          frame: { at: cue.start_ms, score: 0.7 },
          keyword: { at: cue.start_ms, score: 1 },
        },
      }));
      const initial = {
        state: "complete",
        items,
        citations: [],
        retrieval: { items: scenes, missing: [] },
      };
      return new Response(
        new ReadableStream({
          start(controller) {
            function send(event: string, data: unknown) {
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
            send("progress", { stage: "subtitles", elapsed_ms: 4 });
            send("progress", { stage: "rerank", elapsed_ms: 20 });
            send("ranking", initial);
            window.addEventListener(
              "finish-ranking",
              (event) => {
                const mode = (event as CustomEvent).detail;
                if (mode === "restart")
                  send("progress", { stage: "restart", elapsed_ms: 45 });
                send("result", {
                  ...initial,
                  retrieval: {
                    ...initial.retrieval,
                    comparison: "qwen",
                    items: mode === "same" ? scenes : scenes.reverse(),
                  },
                });
                controller.close();
              },
              { once: true },
            );
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  }, video);
  const panel = page.getByRole("region", { name: "Search activity" });
  const titles = page.locator(".cards .card h2");
  for (const detail of ["changed", "same", "restart"]) {
    if (detail === "same") {
      await page.setViewportSize({ width: 320, height: 740 });
      await page.emulateMedia({ reducedMotion: "reduce" });
    }
    await field.fill("Blue Lantern " + detail);
    await field.press("Enter");
    await expect(titles).toHaveText(["Morning", "Noon"]);
    const signal = panel.locator(".activity-heading > svg:first-child path");
    const line = await signal.elementHandle();
    const waveform = await line.getAttribute("d");
    const headingOffset = () =>
      panel.evaluate(
        (el) =>
          el.querySelector(".activity-heading")!.getBoundingClientRect().top -
          el.getBoundingClientRect().top,
      );
    const top = await headingOffset();
    await expect(panel.locator(".activity-trail svg")).toHaveCount(2);
    if (detail === "changed")
      await expect(signal).toHaveCSS("transition-property", "d");
    await page.evaluate(
      (detail) =>
        window.dispatchEvent(new CustomEvent("finish-ranking", { detail })),
      detail,
    );
    await expect(panel.locator(".activity-complete")).toBeVisible();
    expect(Math.abs((await headingOffset()) - top)).toBeLessThan(2);
    await expect(titles).toHaveText(
      detail === "same" ? ["Morning", "Noon"] : ["Noon", "Morning"],
    );
    expect(await line.evaluate((el) => el.isConnected)).toBe(true);
    expect(await line.getAttribute("d")).not.toBe(waveform);
    await expect(panel).toContainText("2 transcript cues loaded");
    await expect(panel.getByText("Ranking updated")).toHaveCount(
      detail === "changed" ? 1 : 0,
    );
    if (detail === "same") {
      expect(await signal.evaluate((el) => el.getAnimations().length)).toBe(0);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(320);
    }
  }
});

test("one progressive search returns a final result on the same request", async ({
  page,
}) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  let count = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/search") && request.method() === "POST")
      count++;
  });
  const response = page.waitForResponse(
    (r) => r.url().endsWith("/search") && r.request().method() === "POST",
  );
  await page
    .getByRole("textbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  const result = await response;
  expect(result.headers()["content-type"]).toContain("text/event-stream");
  expect(result.request().headers()["accept"]).toBe("text/event-stream");
  await expect(
    page.getByRole("link", { name: /Play moment in/ }).first(),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Early transcript matches" }),
  ).toHaveCount(0);
  expect(count).toBe(1);
  const activity = page.getByRole("region", { name: "Search activity" });
  await expect(activity.locator(".activity-wave")).toHaveCount(0);
  await expect(activity.locator(".activity-complete")).toBeVisible();
  await expect(page.locator(".match-card .excerpt mark").first()).toHaveText(
    /Blue Lantern/i,
  );
  await expect(activity.locator(".activity-complete")).toHaveCSS(
    "animation-name",
    /confirm-pulse/,
  );
  await expect(page.locator(".matches").first()).toHaveCSS(
    "animation-name",
    "surface-enter",
  );
  await activity.getByRole("button", { name: /Search activity/ }).click();
  const log = activity.getByRole("list");
  await expect(log).toContainText("Searching transcripts");
  await expect(log).not.toContainText("Checking voice labels");
  await expect(
    activity.getByRole("button", { name: "Stop search" }),
  ).toHaveCount(0);
});

test("activity follows streamed work, respects reduced motion and stops without clearing the draft", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const field = page.getByRole("textbox", { name: "Search subtitles" });
  await field.waitFor();
  await page.evaluate(() => {
    const original = window.fetch;
    window.fetch = async (input, init) => {
      if (!String(input).endsWith("/search") || init?.method !== "POST")
        return original(input, init);
      const encoder = new TextEncoder();
      return new Response(
        new ReadableStream({
          start(controller) {
            const send = (kind: string, data: unknown) =>
              controller.enqueue(
                encoder.encode(
                  "event: " + kind + "\ndata: " + JSON.stringify(data) + "\n\n",
                ),
              );
            send("progress", { stage: "subtitles", elapsed_ms: 4 });
            send("progress", { stage: "ocr", elapsed_ms: 58 });
            send("progress", { stage: "visual_query", elapsed_ms: 125 });
            send("progress", { stage: "compare", elapsed_ms: 412 });
            send("progress", { stage: "untrusted-label", elapsed_ms: 432 });
            init?.signal?.addEventListener(
              "abort",
              () => {
                controller.close();
                document.body.dataset.stopped = "yes";
              },
              { once: true },
            );
          },
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await field.fill("blue lantern");
  await field.evaluate((input) => {
    input.addEventListener(
      "keydown",
      () =>
        requestAnimationFrame(() => {
          input.dataset.firstFrame =
            input
              .closest("form")!
              .querySelector(".primary")!
              .getAttribute("aria-busy") ?? "missing";
        }),
      { once: true },
    );
    const page = input.closest(".search-page")!;
    page.addEventListener("animationstart", (event) => {
      if (event.target === page)
        input.dataset.motion = (event as AnimationEvent).animationName;
    });
  });
  await field.press("Enter");
  const panel = page.getByRole("region", { name: "Search activity" });
  const submit = page.getByRole("button", {
    name: "Find moments",
    exact: true,
  });
  await expect(field).toHaveAttribute("data-first-frame", "true");
  await expect(submit).toBeDisabled();
  await expect(submit).toContainText("Searching");
  await expect(panel.locator(".activity-complete")).toHaveCount(0);
  await expect(panel.getByRole("button", { name: "Stop search" })).toHaveCSS(
    "min-height",
    "44px",
  );
  await expect(panel.getByRole("status")).toContainText(
    "Comparing frames and captions",
  );
  await expect(panel).not.toContainText("untrusted-label");
  await expect(field).toHaveAttribute("data-motion", "composer-dock");
  const motion = () =>
    panel
      .locator(".activity-wave")
      .evaluate((node) => getComputedStyle(node, "::after").animationName);
  await expect.poll(motion).toBe("activity-sweep");
  const signal = panel.locator(".activity-wave");
  await expect(signal).toHaveAttribute("aria-hidden", "true");
  await expect(signal.locator("svg")).toHaveCount(1);
  await expect(signal.locator(".signal-light")).toHaveCSS(
    "animation-name",
    "activity-sweep",
  );
  const properties = await signal.evaluate((el) =>
    el
      .getAnimations({ subtree: true })
      .flatMap((animation) =>
        (animation.effect as KeyframeEffect)
          .getKeyframes()
          .flatMap(Object.keys),
      ),
  );
  expect(properties).toContain("transform");
  expect(properties).not.toContain("left");
  expect(properties).not.toContain("width");
  await panel.getByRole("button", { name: /Search activity/ }).click();
  await expect(panel.getByRole("listitem")).toHaveCount(4);
  await expect(panel).toContainText("+412 ms");
  const scope = panel.locator(".activity-scope");
  await expect(scope).toContainText(/indexed frames?\b/);
  await expect(scope).toContainText(/transcript cues?\b/);
  await expect(page.getByText("Latest 100 shown")).toHaveCount(0);
  await page.screenshot({ path: "../../.local/screens/search-activity.png" });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect.poll(motion).toBe("none");
  await expect(signal.locator(".signal-light")).toHaveCSS(
    "animation-name",
    "none",
  );
  await expect(panel.getByRole("status")).toContainText(
    "Comparing frames and captions",
  );
  await page.setViewportSize({ width: 320, height: 800 });
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBeLessThanOrEqual(320);
  await page.screenshot({
    path: "../../.local/screens/search-activity-mobile.png",
    fullPage: true,
  });
  await panel.getByRole("button", { name: "Stop search" }).click();
  await expect(submit).toHaveAttribute("aria-busy", "false");
  await expect(panel).toHaveCount(0);
  await expect(page.locator("body")).toHaveAttribute("data-stopped", "yes");
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("blue lantern");
  await expect(page.getByRole("alert")).toHaveCount(0);

  await page.evaluate(() => delete document.body.dataset.stopped);
  await field.press("Enter");
  await expect(panel).toBeVisible();
  await page.getByLabel("Mode", { exact: true }).selectOption("exhaustive");
  await expect(page.locator("body")).toHaveAttribute("data-stopped", "yes");
  await expect(panel).toHaveCount(0);
  await expect(field).toHaveValue("blue lantern");
  await expect(
    page.getByRole("button", { name: "Find moments", exact: true }),
  ).toBeEnabled();
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBeLessThanOrEqual(page.viewportSize()!.width);
});

test("frame and sequence searches can be stopped without losing the input", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Video frames", exact: true }).click();
  await page.evaluate(() => {
    const original = window.fetch;
    window.fetch = async (input, init) => {
      if (
        !String(input).endsWith("/search/frames") &&
        !String(input).endsWith("/search/sequence")
      )
        return original(input, init);
      return new Promise<Response>((_, reject) =>
        init?.signal?.addEventListener(
          "abort",
          () => reject(init.signal?.reason),
          { once: true },
        ),
      );
    };
  });
  const scene = page.getByLabel("Describe a scene");
  const panel = page.getByRole("region", { name: "Search activity" });
  await scene.fill("a boat at the station");
  await scene.press("Enter");
  await expect(panel.getByRole("status")).toContainText(
    "Comparing video frames",
  );
  await panel.getByRole("button", { name: "Stop search" }).click();
  await expect(scene).toBeEnabled();
  await expect(scene).toHaveValue("a boat at the station");
  await page.getByRole("button", { name: "Sequence", exact: true }).click();
  await page.getByLabel("First description").fill("yellow bus");
  const last = page.getByLabel("Then description");
  await last.fill("train platform");
  await page.getByRole("button", { name: "Find sequences" }).click();
  await expect(panel.getByRole("status")).toContainText("Checking event order");
  await panel.getByRole("button", { name: "Stop search" }).click();
  await expect(last).toHaveValue("train platform");
  await expect(panel).toHaveCount(0);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("reselecting the current recording preserves the search draft and history entry", async ({
  page,
}) => {
  await enter(page);
  const link = page.getByRole("link", { name: /lantern.mp4/ }).first();
  const [base, rest] = (await link.getAttribute("href"))!.split("/video/");
  const video = rest.split("/")[0];
  await page.goto(base + "/search?source=" + video);
  const selector = page.getByLabel("Recording", { exact: true });
  await expect(selector).toHaveValue(video);
  await expect(selector.locator("option:checked")).toContainText(/lantern.mp4/);
  const field = page.getByRole("textbox", { name: "Search subtitles" });
  await field.fill("orbit");
  const before = await page.evaluate(() => history.length);
  await selector.selectOption(video);
  await expect(selector.locator("option:checked")).toContainText(/lantern.mp4/);
  await expect(field).toHaveValue("orbit");
  await expect(
    page.getByRole("button", { name: "Find moments", exact: true }),
  ).toBeEnabled();
  expect(await page.evaluate(() => history.length)).toBe(before);
});
