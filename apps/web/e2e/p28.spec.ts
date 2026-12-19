import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Build the review player and source clock", async ({ page }) => {
  await enter(page);
  await review(page);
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
