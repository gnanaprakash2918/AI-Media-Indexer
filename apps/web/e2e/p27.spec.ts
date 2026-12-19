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
