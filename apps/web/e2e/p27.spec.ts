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
  await page
    .getByRole("button", { name: /Play clip/ })
    .first()
    .click();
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
