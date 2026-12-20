import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Present results, explanations and grounded answers", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("searchbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  await expect(
    page.getByRole("article").first().locator("canvas"),
  ).toHaveAttribute("data-ready", "true");
  await expect(page.locator(".match-card").first()).toContainText(
    "Confidence 3/3",
  );
  await page.getByText("Why this matched").first().click();
  await expect(page.getByText(/SRT sidecar/).first()).toBeVisible();
});

test("answer only questions supported by authorized cues", async ({ page }) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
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
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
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

test("Play and replay a bounded cue without losing the search", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
  await box.fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  const result = page.getByRole("link", { name: /Play moment in/ }).first();
  await result.click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await expect(dialog).toBeVisible();
  await expect(
    dialog.getByRole("button", { name: "Replay clip" }),
  ).toBeVisible();
  const movie = dialog.locator("video");
  await expect(movie).toHaveJSProperty("paused", true);
  await expect(movie).toHaveJSProperty("currentTime", 5.3);
  await dialog.getByRole("button", { name: "Replay clip" }).click();
  await expect(movie).toHaveJSProperty("paused", false);
  expect(
    await movie.evaluate((v: HTMLVideoElement) => v.currentTime),
  ).toBeGreaterThanOrEqual(4);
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
  const box = page.getByRole("searchbox", { name: "Search subtitles" });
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
  await expect(basis).toContainText("Confidence 3/3");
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
  await page.getByRole("searchbox").fill('"Blue Lantern"');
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
