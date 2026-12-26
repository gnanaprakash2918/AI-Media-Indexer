import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";
test("Render timeline, transcript and diaries", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByLabel("Filter transcript").fill("missing");
  await expect(page.getByRole("button", { name: /Blue Lantern/ })).toHaveCount(
    0,
  );
  await page.getByLabel("Filter transcript").fill("");
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
});

test("navigate a timed cue with the source clock", async ({ page }) => {
  await enter(page);
  await review(page);
  await page
    .getByRole("button", { name: "Jump to cue 1" })
    .click({ timeout: 4000 });
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  await page.keyboard.press(".");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4.04);
  await page.keyboard.press(",");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
});

test("rapid step keys use the last measured frame and a manual seek cancels queued steps", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  const movie = page.locator("video");
  await page.getByRole("button", { name: "Jump to cue 1" }).click();
  const calls: string[] = [];
  let release!: () => void;
  let waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(
    (url) => url.pathname.endsWith("/frame"),
    async (route) => {
      const params = new URL(route.request().url()).searchParams;
      calls.push(params.get("direction") + "@" + params.get("at_ms"));
      await waiting;
      await route.continue();
    },
  );
  await page.keyboard.press(".");
  await expect.poll(() => calls.length).toBe(1);
  await page.keyboard.press(",");
  release();
  await expect.poll(() => calls).toEqual(["next@4000", "previous@4040"]);
  await expect(movie).toHaveJSProperty("currentTime", 4);
  waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.keyboard.press(".");
  await expect.poll(() => calls.length).toBe(3);
  await page.keyboard.press(".");
  await page.getByLabel("Elapsed time", { exact: true }).press("Home");
  const response = page.waitForResponse((r) =>
    new URL(r.url()).pathname.endsWith("/frame"),
  );
  release();
  await (await response).finished();
  await expect(movie).toHaveJSProperty("currentTime", 0);
  expect(calls).toEqual(["next@4000", "previous@4040", "next@4000"]);
});
