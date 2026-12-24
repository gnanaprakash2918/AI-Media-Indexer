import { expect, test, type Page } from "@playwright/test";
import { enter, review } from "./studio";

const header = (page: Page) =>
  page.getByRole("switch", { name: "Captions across tabs" });
const button = (page: Page) =>
  page.getByRole("button", { name: "Captions", exact: true });
async function openClip(page: Page) {
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page
    .getByRole("searchbox", { name: "Search subtitles" })
    .fill('"Blue Lantern"');
  await page.getByRole("button", { name: "Find moments" }).click();
  await page
    .getByRole("link", { name: /Play moment in/ })
    .first()
    .click();
  const dialog = page.getByRole("dialog", { name: "Clip preview" });
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  return dialog;
}

test("one caption setting follows review, tracking, a second browser tab and reload", async ({
  page,
  context,
}) => {
  await enter(page);
  await expect(header(page)).toBeChecked();
  await review(page);
  await page.getByRole("button", { name: "Jump to cue 1" }).click();
  const caption = page.locator(".caption");
  await expect(caption).toContainText("Blue Lantern");
  await button(page).click();
  await expect(caption).toHaveCount(0);
  await expect(header(page)).not.toBeChecked();
  const windows: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes("/window?")) windows.push(req.url());
  });
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  await expect(page.getByLabel("Tracking position")).toHaveValue("4000");
  await expect(button(page)).toHaveAttribute("aria-pressed", "false");
  expect(windows).toHaveLength(0);
  await header(page).click();
  await expect(caption).toContainText("Blue Lantern");
  await expect(button(page)).toHaveAttribute("aria-pressed", "true");
  await page.getByLabel("Tracking position").fill("5320");
  await expect(caption).toHaveCount(0);
  await page.getByLabel("Tracking position").fill("4000");
  await expect(caption).toContainText("Blue Lantern");
  expect(windows).toHaveLength(1);
  await page
    .locator(".tracking-monitor")
    .screenshot({ path: "../../.local/screens/cc-tracking.png" });
  const other = await context.newPage();
  await other.goto(page.url().split("/tracking")[0] + "/settings");
  const setting = other.getByRole("checkbox", {
    name: "Show captions by default",
  });
  await expect(setting).toBeChecked();
  await setting.uncheck();
  await expect(caption).toHaveCount(0);
  await expect(button(page)).toHaveAttribute("aria-pressed", "false");
  await button(page).click();
  await expect(setting).toBeChecked();
  await other.close();
  await page.reload();
  await expect(caption).toContainText("Blue Lantern");
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 840 });
    await expect(header(page)).toBeVisible();
    await expect(button(page)).toBeVisible();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
});

test("the clip toggle uses timed cues and works without pausing or clearing search", async ({
  page,
}) => {
  await enter(page);
  const dialog = await openClip(page);
  const slider = dialog.getByRole("slider", { name: "Clip position" });
  const caption = dialog.locator(".caption");
  await slider.fill("4000");
  await expect(caption).toContainText("Blue Lantern");
  await slider.fill("5300");
  await expect(caption).toHaveCount(0);
  await slider.fill("4150");
  await expect(caption).toContainText("Blue Lantern");
  await page.setViewportSize({ width: 360, height: 790 });
  await dialog.screenshot({ path: "../../.local/screens/cc-clip.png" });
  expect(
    await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBeTruthy();
  await dialog.getByRole("button", { name: "Resume clip" }).click();
  await dialog.getByRole("button", { name: "Captions", exact: true }).click();
  await expect(dialog.locator("video")).toHaveJSProperty("paused", false);
  await expect(caption).toHaveCount(0);
  await dialog.getByRole("button", { name: "Close clip" }).click();
  await expect(header(page)).not.toBeChecked();
  await expect(
    page.getByRole("searchbox", { name: "Search subtitles" }),
  ).toHaveValue('"Blue Lantern"');
});

test("clip previews can compare the original track and keep playing if it becomes unavailable", async ({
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
  await page.route("**/videos/*/source-captions", (route) =>
    route.fulfill({ status: 404 }),
  );
  await page.route(
    "**/videos/*/source-captions",
    (route) =>
      route.fulfill({
        json: {
          preview: false,
          language: "ta",
          prefer_whisper: true,
          has_audio: true,
          items: [
            {
              id: "source-0",
              start_ms: 3000,
              end_ms: 5500,
              language: "ta",
              text: "Original clip line",
            },
          ],
        },
      }),
    { times: 1 },
  );
  const dialog = await openClip(page);
  const picker = dialog.getByRole("combobox", { name: "Caption track" });
  await dialog.getByRole("slider", { name: "Clip position" }).fill("4000");
  await picker.selectOption("both");
  const caption = dialog.locator(".caption");
  await expect(caption).toContainText("Original clip line");
  await expect(caption).toContainText("Blue Lantern");
  await page.setViewportSize({ width: 320, height: 840 });
  expect(
    await dialog.evaluate((el) => el.clientWidth >= el.scrollWidth),
  ).toBeTruthy();
  await picker.selectOption("whisper");
  await expect(caption).not.toContainText("Original clip line");
  await picker.selectOption("both");
  await expect(dialog.getByText("Original captions unavailable")).toBeVisible();
  await expect(caption).toContainText("Blue Lantern");
  await expect(caption).not.toContainText("Original clip line");
  await expect(dialog.locator("video")).toHaveJSProperty("currentTime", 4);
});

test("audio previews show overlapping multilingual cues, then clear them when access fails", async ({
  page,
}) => {
  await enter(page);
  await page.route("**/videos/*/playback", async (route) => {
    const r = await route.fetch();
    await route.fulfill({
      response: r,
      json: { ...(await r.json()), mime: "audio/mp4" },
    });
  });
  let permitted = true;
  let end = "10300";
  await page.route("**/videos/*/window?*", async (route) => {
    const params = new URL(route.request().url()).searchParams;
    expect(params.get("start_ms")).toBe("0");
    expect(params.get("end_ms")).toBe(end);
    await route.fulfill(
      permitted
        ? {
            json: {
              items: [
                {
                  id: "a",
                  text: "مرحبا",
                  language: "ar",
                  start_ms: 3000,
                  end_ms: 6000,
                },
                {
                  id: "b",
                  text: "வணக்கம்",
                  language: "ta",
                  start_ms: 3500,
                  end_ms: 5500,
                },
              ],
            },
          }
        : { status: 404 },
    );
  });
  const dialog = await openClip(page);
  await dialog.getByRole("slider", { name: "Clip position" }).fill("4000");
  await expect(dialog.locator(".audio-only .caption span")).toHaveText([
    "مرحبا",
    "வணக்கம்",
  ]);
  await expect(dialog.locator(".caption span").first()).toHaveAttribute(
    "lang",
    "ar",
  );
  end = "14000";
  const expanded = page.waitForResponse("**/window?*end_ms=14000");
  await dialog.getByRole("button", { name: "Full recording" }).click();
  await expanded;
  await dialog.getByRole("button", { name: "Pause clip" }).click();
  await expect(dialog.locator(".caption span")).toHaveCount(2);
  const toggle = dialog.getByRole("button", { name: "Captions", exact: true });
  await toggle.click();
  permitted = false;
  await toggle.click();
  await expect(dialog.getByText("Captions unavailable")).toBeVisible();
  await expect(dialog.getByText("مرحبا")).toHaveCount(0);
  await expect(
    dialog.getByRole("button", { name: "Resume clip" }),
  ).toBeEnabled();
});
