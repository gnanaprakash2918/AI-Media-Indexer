import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";

test("compare original subtitles with Whisper without interrupting playback", async ({
  page,
}) => {
  await enter(page);
  await page.route("**/videos/*/playback", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      response,
      json: { ...(await response.json()), alternate_language: "ta" },
    });
  });
  let reads = 0;
  await page.route("**/videos/*/source-captions", (route) => {
    reads++;
    return route.fulfill({
      json: {
        preview: false,
        language: "ta",
        prefer_whisper: true,
        has_audio: true,
        items: [
          {
            id: "source-0",
            start_ms: 3000,
            end_ms: 5350,
            language: "ta",
            text: "Original line",
          },
        ],
      },
    });
  });
  await review(page);
  await page.getByRole("button", { name: "Jump to cue 1" }).click();
  const video = page.locator("video");
  await expect(video).toHaveJSProperty("currentTime", 4);
  const picker = page.getByRole("combobox", { name: "Caption track" });
  await expect(picker).toHaveValue("whisper");
  await expect(picker).toContainText("Tamil");
  expect(reads).toBe(0);
  const caption = page.locator(".caption");
  const transcript = page.locator(".transcript");
  await expect(caption).toContainText("Blue Lantern");
  await picker.selectOption("original");
  await expect(caption).toContainText("Original line");
  await expect(transcript).toContainText("Original line");
  await expect(transcript).not.toContainText("Blue Lantern");
  await expect(page.getByLabel("Subtitle to correct")).toHaveCount(0);
  await picker.selectOption("both");
  await expect(caption).toContainText("Original line");
  await expect(caption).toContainText("Blue Lantern");
  await expect(transcript).toContainText("Whisper");
  await expect(transcript).toContainText("Original line");
  await expect(video).toHaveJSProperty("currentTime", 4);
  expect(reads).toBe(1);
  await page.setViewportSize({ width: 320, height: 840 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(320);
  await page.getByRole("button", { name: "Captions", exact: true }).click();
  await expect(caption).toHaveCount(0);
  await expect(transcript).toContainText("Original line");
  await picker.selectOption("whisper");
  await expect(transcript).not.toContainText("Original line");
  await expect(caption).toContainText("Blue Lantern");
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  // Both pages have a caption picker while only tracking has this timeline.
  await expect(page.getByLabel("Tracking position")).toHaveValue("4000");
  await picker.selectOption("both");
  await expect(picker).toHaveValue("both");
  await expect(caption).toContainText("Original line");
  await expect(caption).toContainText("Blue Lantern");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(320);
});

test("Build the review player and source clock", async ({ page }) => {
  await enter(page);
  await review(page);
  const slider = page.getByRole("slider", { name: "Elapsed time" });
  await slider.hover();
  const sheet = page.locator(".seek-preview img");
  await expect(sheet).toBeVisible();
  await expect(sheet).toHaveJSProperty("naturalWidth", 640);
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0);
  await page.getByRole("button", { name: "Next frame" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0.04);
  await page.getByRole("button", { name: "Previous frame" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0);
});

test("Player & transcript centers the video even with a long indexed frame strip", async ({
  page,
}) => {
  await enter(page);
  const reviewLink = await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .getAttribute("href");
  const [library, source] = reviewLink!.split("/video/");
  const id = source.split("/")[0];
  const api = "/api/v1/libraries/" + library.split("/").pop() + "/videos/" + id;
  const playback = await page.request.get(api + "/playback");
  expect(playback.ok()).toBe(true);
  const manifest = await playback.json();
  // The dashboard and the player both request this video's playback metadata.
  await page.route(api + "/playback", (route) =>
    route.fulfill({ json: { ...manifest, frame_count: 14 } }),
  );
  await page.route("**/indexed-frames?*", (route) =>
    route.fulfill({
      json: {
        times_ms: Array.from({ length: 14 }, (_, i) => i * 1000),
        has_next: false,
      },
    }),
  );
  await page.goto(library + "/player?source=" + id);
  const video = page
    .getByRole("region", { name: "Source player" })
    .locator("video");
  await expect(video).toHaveJSProperty("videoWidth", 320);
  await expect(page.locator(".samples .frame-match")).toHaveCount(14);
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await expect(page.locator(".caption")).toBeVisible();
  await expect
    .poll(() =>
      video.evaluate(
        (v: HTMLVideoElement) =>
          !v.seeking &&
          v.readyState >= v.HAVE_CURRENT_DATA &&
          v.currentTime === 4,
      ),
    )
    .toBe(true);
  // A density or theme change must keep the inset stage concentric.
  const monitor = page.locator(".monitor");
  await monitor.evaluate((el) => el.style.setProperty("--r-card", "18px"));
  await expect(monitor.locator(".stage")).toHaveCSS(
    "border-top-left-radius",
    "17px",
  );
  await monitor.evaluate((el) => el.style.removeProperty("--r-card"));
  await expect(monitor.locator(".stage")).toHaveCSS(
    "border-top-left-radius",
    "11px",
  );
  for (const height of [500, 350]) {
    await page.setViewportSize({ width: 820, height });
    await expect(video).toHaveCSS(
      "max-height",
      Math.round(height * 0.54) + "px",
    );
    await expect(page.locator(".player-review .transcript")).toHaveCSS(
      "max-height",
      Math.round(height * 0.7) + "px",
    );
    await expect(video).toHaveCSS("filter", "none");
    await expect(video).toHaveCSS("mix-blend-mode", "normal");
    await expect(page.locator(".caption")).toBeVisible();
  }
  for (const width of [1440, 1024, 390, 320]) {
    await page.setViewportSize({ width, height: 850 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: "../../.local/screens/player-" + width + ".png",
    });
    const bounds = await page.evaluate(() => {
      function center(selector: string) {
        const rect = document.querySelector(selector)!.getBoundingClientRect();
        return rect.left + rect.width / 2;
      }
      const strip = document.querySelector(".samples .frame-strip")!;
      return {
        workspace: center("main"),
        stripScrollable:
          strip.scrollWidth > strip.clientWidth &&
          getComputedStyle(strip).overflowX === "auto",
        video: center(".monitor video"),
        caption: center(".caption"),
        overflow:
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      };
    });
    expect(
      Math.abs(bounds.video - bounds.workspace),
      JSON.stringify(bounds),
    ).toBeLessThan(1);
    expect(Math.abs(bounds.caption - bounds.video)).toBeLessThan(1);
    expect(bounds.overflow).toBe(0);
    expect(bounds.stripScrollable).toBe(true);
  }
});
