import { expect, test } from "@playwright/test";
import { enter } from "./studio";

test.beforeEach(async ({ page }) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media" })
    .click();
});

test("video link intake validates public URLs, cancels and returns to files", async ({
  page,
}) => {
  await page.getByRole("button", { name: "Video link" }).click();
  const url = page.getByRole("textbox", { name: "Video URL" });
  const download = page.getByRole("button", { name: "Download video" });
  await expect(download).toBeDisabled();
  await url.fill("file:///home/private.mp4");
  await download.click();
  await expect(page.getByRole("alert")).toContainText("HTTP");
  await url.fill("https://127.0.0.1/private.mp4");
  await download.click();
  await expect(page.getByRole("alert")).toContainText("public");
  await expect(
    page.getByRole("button", { name: "Approve and index" }),
  ).toHaveCount(0);
  await page.route("**/uploads/link", async (route) => {
    await page.getByRole("button", { name: "Cancel download" }).click();
    await route.abort();
  });
  await url.fill("https://example.org/movie.mp4");
  await url.press("Enter");
  await expect(
    page.getByRole("status").filter({ hasText: "Download cancelled" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Files", exact: true }).click();
  await expect(page.getByLabel("Media file")).toBeAttached();
  await expect(url).toHaveCount(0);
});

test("a YouTube link uses the current library, subtitles and explicit approval", async ({
  page,
}) => {
  const url = "https://youtu.be/abcdefghijk?start=8";
  const video = crypto.randomUUID();
  const subtitle = "1\n00:00:00,100 --> 00:00:00,500\nSignal\n";
  const library = await page
    .getByLabel("Library", { exact: true })
    .inputValue();
  await page.getByRole("button", { name: "Video link" }).click();
  await page.getByRole("textbox", { name: "Video URL" }).fill(url);
  await page.getByLabel("Source language").selectOption("en");
  await page.getByLabel("Subtitle file").setInputFiles({
    name: "test.srt",
    mimeType: "text/plain",
    buffer: Buffer.from(subtitle),
  });
  for (const width of [320, 768, 1366]) {
    await page.setViewportSize({ width, height: 880 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  await page.screenshot({ path: "../../.local/screens/ingest-link.png" });
  const keys: string[] = [];
  await page.route("**/uploads/link", (route) => {
    const request = route.request();
    expect(new URL(request.url()).pathname).toBe(
      "/api/v1/libraries/" + library + "/uploads/link",
    );
    expect(request.postDataJSON()).toEqual({ url, language: "en", subtitle });
    expect(request.headers()["x-csrf"]).toBeTruthy();
    keys.push(request.headers()["idempotency-key"]);
    if (keys.length === 1) return route.fulfill({ status: 504 });
    return route.fulfill({
      json: {
        video_id: video,
        title: "Downloaded clip",
        state: "restricted",
        size_bytes: "12345",
      },
    });
  });
  let approvals = 0;
  await page.route("**/videos/" + video + "/review", (route) => {
    approvals++;
    expect(route.request().postDataJSON()).toMatchObject({
      expected_revision: 0,
      decision: "reviewed_local_nonpersonal",
      adapt_to_streams: true,
    });
    return route.fulfill({ status: 422 });
  });
  const download = page.getByRole("button", { name: "Download video" });
  await download.click();
  await expect(page.getByRole("alert")).toContainText("timed out");
  await download.click();
  await expect(
    page.getByRole("strong").filter({ hasText: "Downloaded clip" }),
  ).toBeVisible();
  expect(keys[0]).toBeTruthy();
  expect(keys[0]).toBe(keys[1]);
  expect(approvals).toBe(0);
  expect(
    await page.evaluate(() => JSON.stringify([sessionStorage, localStorage])),
  ).not.toContain("youtu.be/abcdefghijk");
  await expect(page.getByRole("textbox", { name: "Video URL" })).toHaveCount(0);
  await page.getByRole("button", { name: "Approve and index" }).click();
  await expect.poll(() => approvals).toBe(1);
  await page.getByRole("button", { name: "Start again" }).click();
  await expect(page.getByRole("textbox", { name: "Video URL" })).toHaveValue(
    "",
  );
});
