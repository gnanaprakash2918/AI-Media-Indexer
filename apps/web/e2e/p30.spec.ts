import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";

const tinyMask =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFgAI/ScLttAAAAABJRU5ErkJggg==";

test("Refine a measured color change at the playhead", async ({ page }) => {
  await enter(page);
  await review(page);
  await page.getByRole("button", { name: /Blue Lantern/ }).click();
  await page.getByRole("button", { name: "Refine color change" }).click();
  await expect(page.getByText(/3.960.*4.000/)).toBeVisible();
});

test("open the tracking editor at the player position, refine and clear a prompt", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const open = page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true });
  await open.click();
  await expect(
    page.getByRole("heading", { name: "Object tracking" }),
  ).toBeVisible();
  await button("Center box").click();
  await expect(page.locator(".selection-rect")).toBeVisible();
  const tag = page.getByTestId("track-name");
  await page.getByLabel("Track name").fill("Blue bag");
  await expect(tag).toHaveText("Blue bag");
  await button("Exclude").click();
  await page.getByTestId("mask-canvas").click();
  await expect(page.locator(".prompt-dot.no")).toBeVisible();
  await button("Undo last point").click();
  await expect(page.locator(".prompt-dot")).toHaveCount(0);
  await button("Include").click();
  await page.getByText("Enter a point in pixels").click();
  await page.getByLabel("Point X").fill("120");
  await page.getByLabel("Point Y").fill("90");
  await button("Add point").click();
  await expect(page.locator(".prompt-dot.yes")).toBeVisible();
  await page.getByLabel("Direction").selectOption("back");
  await expect(
    page.getByRole("checkbox", { name: /approve local masking/ }),
  ).not.toBeChecked();
  await button("Clear").click();
  await expect(page.locator(".selection-rect")).toHaveCount(0);
  await expect(button("Include")).toBeDisabled();
  await expect(tag).toHaveCount(0);
  await button("Detect scenes").click();
  await expect(button("Scene 2")).toBeVisible({ timeout: 15000 });
  await button("Scene 2").click();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:04.000",
  );
});

for (const reverse of [false, true]) {
  test(`redraw at the first missing ${reverse ? "backward" : "forward"} frame`, async ({
    page,
  }) => {
    await enter(page);
    await review(page);
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    const run = {
      id: "partial",
      state: "committed",
      label: "Moving disk",
      prompt: { reverse, duration_ms: 500 },
      start_ms: 400,
      end_ms: 480,
    };
    await page.route("**/videos/*/masks", (route) =>
      route.fulfill({ json: { items: [run], available: true } }),
    );
    await page.route("**/videos/*/masks/partial", (route) =>
      route.fulfill({
        json: {
          reason: "lost",
          frames: [400, 440].map((at) => ({
            at,
            end: at + 40,
            pts: String(at),
            box: at === 400 ? [0.1, 0.2, 0.5, 0.6] : [0.82, 0, 1, 0.25],
            png: tinyMask,
          })),
        },
      }),
    );
    await page
      .getByRole("main")
      .getByRole("link", { name: "Tracking & masks", exact: true })
      .click();
    await button(run.label).click();
    await expect(page.getByText(/Last reliable mask/)).toContainText(
      reverse ? "00:00:00.400" : "00:00:00.440",
    );
    const tag = page.getByTestId("track-name");
    const target = page.getByTestId("track-box");
    const canvas = page.getByTestId("mask-canvas");
    await expect(tag).toHaveText(run.label);
    await expect(target).toBeVisible();
    await expect(page.getByTestId("tracked-pixels")).toBeVisible();
    const bounds = (await canvas.boundingBox())!;
    expect(
      Math.abs((await target.boundingBox())!.x - bounds.x - bounds.width * 0.1),
    ).toBeLessThan(1);
    const mode = page.getByLabel("Mask style");
    for (const style of ["Blur", "Cover", "Outline", "Off", "Highlight"]) {
      await mode.selectOption(style);
      await expect(tag).toHaveCount(style === "Off" ? 0 : 1);
      await expect(target).toHaveCount(style === "Off" ? 0 : 1);
      await expect(
        page.getByRole("switch", { name: "Box & name" }),
      ).toBeChecked({ checked: style !== "Off" });
      await expect(page.getByTestId("tracked-pixels")).toHaveCount(
        ["Off", "Outline"].includes(style) ? 0 : 1,
      );
    }
    await button("Next frame").click();
    await expect(page.getByTestId("tracked-pixels")).toHaveAttribute(
      "data-pts",
      "440",
    );
    await page.setViewportSize({ width: 390, height: 844 });
    const small = (await canvas.boundingBox())!;
    const edge = (await target.boundingBox())!;
    expect(Math.abs(edge.x - small.x - small.width * 0.82)).toBeLessThan(1);
    const chip = (await tag.boundingBox())!;
    expect(chip.x + chip.width).toBeLessThanOrEqual(
      small.x + small.width + 0.5,
    );
    expect(chip.y).toBeGreaterThanOrEqual(small.y);
    await button("Redraw at first miss").click();
    await expect(page.locator(".track-transport time")).toHaveText(
      reverse ? "00:00:00.360" : "00:00:00.480",
    );
    await expect(page.getByTestId("tracked-pixels")).toHaveCount(0);
    await expect(page.locator(".selection-rect")).toHaveCount(0);
    await expect(tag).toHaveCount(0);
    await expect(page.getByLabel("Track name")).toHaveValue(run.label);
    await expect(page.getByLabel("Direction")).toHaveValue(
      reverse ? "back" : "forward",
    );
    await expect(page.getByLabel("Length")).toHaveValue("500");
    await button("Center box").click();
    await expect(
      page.getByRole("checkbox", { name: /approve local masking/ }),
    ).not.toBeChecked();
    await expect(button("Track & mask")).toBeDisabled();
  });
}

for (const portrait of [false, true]) {
  test.describe(portrait ? "Portrait at double density" : "Landscape", () => {
    test.use(
      portrait
        ? { deviceScaleFactor: 2, viewport: { width: 390, height: 844 } }
        : { deviceScaleFactor: 1 },
    );
    test("a highlighted mask follows the fitted picture and disappears in a gap", async ({
      page,
    }) => {
      if (portrait) {
        const clip = test.info().outputPath("portrait.mp4");
        execFileSync("ffmpeg", [
          "-nostdin",
          "-v",
          "error",
          "-f",
          "lavfi",
          "-i",
          "color=c=navy:s=180x320:r=25:d=2",
          "-an",
          "-c:v",
          "libx264",
          "-bf",
          "0",
          "-movflags",
          "+faststart",
          clip,
        ]);
        // Chromium needs a byte-range response for a seekable video.
        const bytes = readFileSync(clip);
        await page.route("**/media/*", (route) => {
          const from = Number(
            route
              .request()
              .headers()
              .range?.match(/bytes=(\d+)-/)?.[1] ?? 0,
          );
          return route.fulfill({
            status: 206,
            contentType: "video/mp4",
            headers: {
              "Accept-Ranges": "bytes",
              "Content-Range": `bytes ${from}-${bytes.length - 1}/${bytes.length}`,
            },
            body: bytes.subarray(from),
          });
        });
      }
      const label = "Taylor";
      await page.route("**/videos/*/timeline?*", (route) =>
        route.fulfill({
          json: {
            start_ms: 0,
            end_ms: 15000,
            more: false,
            samples: [
              {
                fragment_id: "face",
                detection_id: "sample",
                at: 400,
                box: [0.3, 0.2, 0.5, 0.5],
              },
            ],
            items: [
              {
                kind: "face",
                id: "person",
                fragment_id: "face",
                label,
                start_ms: 400,
                end_ms: 520,
              },
              {
                kind: "mask",
                label,
                id: "camera",
                fragment_id: "clip",
                start_ms: 400,
                end_ms: 520,
              },
            ],
          },
        }),
      );
      await page.route("**/videos/*/masks/camera", (route) =>
        route.fulfill({
          json: {
            reason: "gap",
            frames: [400, 480].map((at) => ({
              at,
              end: at + 40,
              pts: String(at),
              box: [0.25, 0.1, 0.75, 0.9],
              png: tinyMask,
            })),
          },
        }),
      );
      await enter(page);
      await review(page);
      if (portrait) {
        await expect(page.locator(".stage video")).toHaveJSProperty(
          "videoWidth",
          180,
        );
        await expect(page.locator(".stage video")).toHaveJSProperty(
          "videoHeight",
          320,
        );
      }
      const button = (name: string) =>
        page.getByRole("button", { name, exact: true });
      await button("Show tracks").click();
      await page.getByRole("button", { name: /Highlight Taylor/ }).click();
      const tag = page.getByTestId("track-name");
      const target = page.getByTestId("track-box");
      const mask = page.getByTestId("player-mask");
      await expect(tag).toHaveText(label);
      await expect(page.locator(".face-overlay text")).toHaveCount(0);
      await expect(
        page.getByRole("link", { name: "Select face Taylor" }),
      ).toHaveCount(1);
      const toggle = page.getByRole("switch", { name: "Box & name" });
      await toggle.click();
      await expect(target).toHaveCount(0);
      await expect(tag).toHaveCount(0);
      await expect(mask).toBeVisible();
      await expect(page.locator(".face-overlay rect")).toHaveCount(0);
      await toggle.click();
      await expect(tag).toHaveText(label);
      for (const height of [160, 520]) {
        await page.locator(".stage video").evaluate((v, h) => {
          v.style.height = h + "px";
          v.style.maxHeight = "none";
        }, height);
        const picture = (await mask.boundingBox())!;
        const box = (await target.boundingBox())!;
        expect(Math.abs(box.x - picture.x - picture.width * 0.25)).toBeLessThan(
          1,
        );
        expect(Math.abs(box.y - picture.y - picture.height * 0.1)).toBeLessThan(
          1,
        );
        expect(Math.abs(box.width - picture.width * 0.5)).toBeLessThan(1);
        expect(Math.abs(box.height - picture.height * 0.8)).toBeLessThan(1);
      }
      await button("Next frame").click();
      await expect(mask).toHaveCount(0);
      await expect(page.locator(".face-overlay text")).toHaveText(label);
      await expect(tag).toHaveCount(0);
      await expect(target).toHaveCount(0);
      await button("Next frame").click();
      await expect(tag).toHaveText(label);
      await button("Show tracks").click();
      await expect(tag).toHaveCount(0);
      await expect(target).toHaveCount(0);
    });
  });
}

test("hide the box and name during playback without stopping the mask", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  const label = "Yellow suitcase";
  await page.route("**/videos/*/masks", (route) =>
    route.fulfill({
      json: {
        available: true,
        items: [
          {
            id: "moving",
            label,
            state: "committed",
            prompt: { reverse: false },
            start_ms: 0,
            end_ms: 7000,
          },
        ],
      },
    }),
  );
  await page.route("**/videos/*/masks/moving", (route) =>
    route.fulfill({
      json: {
        reason: "limit",
        frames: Array.from({ length: 175 }, (_, i) => ({
          at: i * 40,
          end: (i + 1) * 40,
          pts: String(i),
          png: tinyMask,
          box: [0.1 + i / 400, 0.3, 0.4 + i / 400, 0.8],
        })),
      },
    }),
  );
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  await page.getByRole("button", { name: label, exact: true }).click();
  const toggle = page.getByRole("switch", { name: "Box & name" });
  const tag = page.getByTestId("track-name");
  const target = page.getByTestId("track-box");
  const mask = page.getByTestId("tracked-pixels");
  await expect(tag).toHaveText(label);
  await expect(toggle).toBeChecked();
  const initial = (await target.boundingBox())!.x;
  await page.getByRole("button", { name: "Play video", exact: true }).click();
  await toggle.click();
  await expect(toggle).not.toBeChecked();
  await expect(target).toHaveCount(0);
  await expect(tag).toHaveCount(0);
  const pts = await mask.getAttribute("data-pts");
  await expect(mask).not.toHaveAttribute("data-pts", pts!);
  await expect(mask).toBeVisible();
  await toggle.press("Space");
  await expect(tag).toHaveText(label);
  expect((await target.boundingBox())!.x).toBeGreaterThan(initial);
  await expect(page.getByRole("button", { name: "Pause video" })).toBeVisible();
});
