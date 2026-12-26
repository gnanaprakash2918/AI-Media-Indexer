import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { test, expect, type Page } from "@playwright/test";
import { enter, review } from "./studio";

async function mockClip(page: Page, clip: string) {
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

test("late video metadata preserves the mask selected before the first frame", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  let loadVideo!: () => void;
  let loadMask!: () => void;
  const videoReady = new Promise<void>((resolve) => (loadVideo = resolve));
  const maskReady = new Promise<void>((resolve) => (loadMask = resolve));
  await page.route("**/media/*", async (route) => {
    await videoReady;
    await route.continue();
  });
  await page.route("**/videos/*/masks", (route) =>
    route.fulfill({
      json: {
        available: true,
        items: [
          {
            id: "waiting",
            label: "Delayed mask",
            state: "committed",
            start_ms: 400,
            end_ms: 440,
            prompt: { reverse: true, duration_ms: 500 },
          },
        ],
      },
    }),
  );
  await page.route("**/videos/*/masks/waiting", async (route) => {
    await maskReady;
    await route.fulfill({
      json: {
        reason: "lost",
        frames: [
          {
            at: 400,
            end: 440,
            pts: "400",
            box: [0.1, 0.2, 0.5, 0.6],
            png: tinyMask,
          },
        ],
      },
    });
  });
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  const mask = page.waitForRequest("**/videos/*/masks/waiting");
  await page.getByRole("button", { name: "Delayed mask", exact: true }).click();
  await mask;
  loadVideo();
  const video = page.getByTestId("mask-canvas").locator("video");
  await expect
    .poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState))
    .toBeGreaterThan(0);
  loadMask();
  await expect(page.getByText(/Last reliable mask/)).toBeVisible();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:00.400",
  );
  await expect(page.getByTestId("tracked-pixels")).toHaveAttribute(
    "data-pts",
    "400",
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
    await expect(button("Open navigation")).toBeVisible();
    await canvas.scrollIntoViewIfNeeded();
    // Separate browser calls can straddle a layout or scroll change on resize.
    const { picture, edge, chip } = await canvas.evaluate((element) => {
      function bounds(node: Element) {
        const { left, top, right, bottom, width } =
          node.getBoundingClientRect();
        return { left, top, right, bottom, width };
      }
      return {
        picture: bounds(element),
        edge: bounds(element.querySelector('[data-testid="track-box"]')!),
        chip: bounds(element.querySelector('[data-testid="track-name"]')!),
      };
    });
    expect(
      Math.abs(edge.left - picture.left - picture.width * 0.82),
    ).toBeLessThan(1);
    expect(chip.left).toBeGreaterThanOrEqual(picture.left);
    expect(chip.right).toBeLessThanOrEqual(picture.right + 0.5);
    expect(chip.top).toBeGreaterThanOrEqual(picture.top);
    expect(chip.bottom).toBeLessThanOrEqual(picture.bottom);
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
        await mockClip(page, clip);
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

test("follow a selected face through a gap and a later shot without creating a mask", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const toggle = page.getByRole("switch", { name: "Box & name" });
  await expect(toggle).toBeVisible();
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  await expect(toggle).toBeChecked();
  await expect(page.locator(".tracking-bar").getByRole("switch")).toBeVisible();
  const anchor = {
    at_ms: 1000,
    detection_id: "one",
    label: "Jordan",
    box: [0.1, 0.2, 0.3, 0.5],
  };
  let submitted = false;
  page.on("request", (r) => {
    if (r.url().endsWith("/masks") && r.method() === "POST") submitted = true;
  });
  await page.route("**/face-anchors?*", (r) =>
    r.fulfill({ json: { available: true, items: [anchor] } }),
  );
  await page.route("**/face-follow/one?*", (r) =>
    r.fulfill({
      json: {
        label: anchor.label,
        start_ms: 0,
        end_ms: 6000,
        appearances: 3,
        previous_ms: null,
        next_ms: null,
        samples: [200, 1000, 4000].map((at, i) => ({
          at,
          start: at,
          end: at + 200,
          fragment_id: "f" + i,
          box: i === 2 ? [0.6, 0.3, 0.9, 0.7] : anchor.box,
        })),
      },
    }),
  );
  await button("Select a face").click();
  await button("Select Jordan").click();
  const follow = page.getByRole("region", { name: "Follow face" });
  await expect(follow).toContainText("3 appearances");
  await expect(follow).toContainText("00:00:04.000");
  const tag = page.getByTestId("track-name");
  const box = page.getByTestId("track-box");
  const first = (await box.boundingBox())!;
  await button("Next appearance").click();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:04.000",
  );
  await expect(tag).toHaveText("Jordan");
  expect((await box.boundingBox())!.x).toBeGreaterThan(first.x);
  await expect(button("Next appearance")).toBeDisabled();
  await toggle.click();
  await expect(box).toHaveCount(0);
  await toggle.click();
  await expect(tag).toHaveText("Jordan");
  await button("Previous appearance").click();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:01.000",
  );
  await button("Play from start").click();
  await expect(button("Pause video")).toBeVisible();
  await expect(follow).toContainText("No detection here");
  await expect(box).toHaveCount(0);
  await expect(tag).toHaveText("Jordan", { timeout: 5000 });
  await button("Stop following").click();
  await expect(box).toHaveCount(0);
  await expect(follow).toHaveCount(0);
  expect(submitted).toBeFalsy();
});

test("older API resolves a detection through the timeline but a revoked face stays hidden", async ({
  page,
}) => {
  await enter(page);
  await review(page);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  const video = new URL(page.url()).searchParams.get("source");
  expect(video).toBeTruthy();
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const box = [0.1, 0.2, 0.3, 0.5];
  await page.route("**/face-anchors?*", (r) =>
    r.fulfill({
      json: {
        available: true,
        items: [{ at_ms: 1000, detection_id: "one", label: "Jordan", box }],
      },
    }),
  );
  let registered = false;
  await page.route("**/face-follow/one?*", (r) =>
    r.fulfill({
      status: registered && r.request().method() === "HEAD" ? 405 : 404,
    }),
  );
  const items = [1000, 2500, 4000].map((start_ms, i) => ({
    id: "t" + i,
    fragment_id: "f" + i,
    kind: "face",
    label: "Jordan",
    start_ms,
    end_ms: start_ms + 200,
  }));
  let reads = 0;
  await page.route("**/timeline?*", (r) => {
    reads++;
    return r.fulfill({
      json: {
        start_ms: 0,
        end_ms: 14000,
        more: false,
        items,
        samples: items.map((item, i) => ({
          at: item.start_ms,
          fragment_id: item.fragment_id,
          box,
          detection_id: i ? "other" + i : "one",
        })),
      },
    });
  });
  await page.route("**/tracks/face", (r) =>
    r.fulfill({
      json: {
        items: [
          {
            video_id: video,
            tracks: items.map((item, i) => ({
              ...item,
              state: "estimated",
              count: 1,
              first_ms: item.start_ms,
              group_id: i === 1 ? "other" : "match",
            })),
          },
        ],
      },
    }),
  );
  await button("Select a face").click();
  await button("Select Jordan").click();
  const follow = page.getByRole("region", { name: "Follow face" });
  await expect(follow).toContainText("Using the timeline");
  await expect(follow).toContainText("2 appearances");
  await button("Next appearance").click();
  await expect(page.locator(".track-transport time")).toHaveText(
    "00:00:04.000",
  );
  await expect(page.getByTestId("track-name")).toHaveText("Jordan");
  await button("Stop following").click();
  registered = true;
  const before = reads;
  await button("Select a face").click();
  await button("Select Jordan").click();
  await expect(follow.getByRole("alert")).toContainText("unavailable");
  await expect(page.getByTestId("track-name")).toHaveCount(0);
  expect(reads).toBe(before);
});

test("follow multiple people with independent controls during playback", async ({
  page,
}) => {
  const clip = test.info().outputPath("pair.mp4");
  execFileSync("ffmpeg", [
    "-nostdin",
    "-v",
    "error",
    "-loop",
    "1",
    "-framerate",
    "12",
    "-i",
    "gpu/avatar.png",
    "-filter_complex",
    "[0:v]crop=320:360,split=2[a][b];[b]hflip,hue=h=-18[c];[a][c]hstack",
    "-t",
    "14",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    clip,
  ]);
  await mockClip(page, clip);
  await enter(page);
  await review(page);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  const toggle = (name: string) =>
    page.getByRole("switch", { name, exact: true });
  const faces = [
    {
      at_ms: 0,
      detection_id: "a",
      label: "Alex",
      box: [0.117, 0.2, 0.38, 0.75],
    },
    {
      at_ms: 0,
      detection_id: "b",
      label: "Blair",
      box: [0.62, 0.2, 0.883, 0.75],
    },
    {
      at_ms: 0,
      detection_id: "c",
      label: "Alex again",
      box: [0.117, 0.2, 0.38, 0.75],
    },
  ];
  let repeated = false;
  await page.route("**/face-anchors?*", (r) =>
    r.fulfill({
      json: {
        available: true,
        items: repeated ? faces.slice(1) : faces.slice(0, 2),
      },
    }),
  );
  await page.route("**/face-follow/*?*", (r) => {
    const id = new URL(r.request().url()).pathname.split("/").at(-1);
    const face = faces[id === "b" ? 1 : 0];
    return r.fulfill({
      json: {
        label: face.label,
        group_id: face.detection_id,
        start_ms: 0,
        end_ms: 14000,
        appearances: 1,
        previous_ms: null,
        next_ms: null,
        samples: Array.from({ length: 70 }, (_, i) => ({
          at: i * 200,
          end: i * 200 + 200,
          start: 0,
          fragment_id: face.detection_id,
          box: face.box,
        })),
      },
    });
  });
  const tags = page.getByTestId("track-name");
  await button("Select a face").click();
  await button("Select Alex").click();
  await expect(toggle("Show Alex")).toBeChecked();
  await button("Add a face").click();
  await button("Select Blair").click();
  await expect(tags).toHaveCount(2);
  await expect(toggle("Show Blair")).toBeChecked();
  await expect(page.getByText("Following 2 faces")).toBeVisible();
  const colors = await tags.evaluateAll((tags) =>
    tags.map((t) => getComputedStyle(t).backgroundColor),
  );
  expect(new Set(colors).size).toBe(2);
  await button("Play from start").click();
  await expect(button("Pause video")).toBeVisible();
  await toggle("Show Blair").click();
  await expect(tags).toHaveText(["Alex"]);
  await toggle("Box & name").click();
  await expect(tags).toHaveCount(0);
  await toggle("Box & name").click();
  await expect(tags).toHaveText(["Alex"]);
  await expect(toggle("Show Blair")).not.toBeChecked();
  await toggle("Show Blair").click();
  await expect(tags).toHaveCount(2);
  await expect(button("Pause video")).toBeVisible();
  await page
    .locator(".tracking-desk")
    .screenshot({ path: "../../.local/screens/follow-multiple.png" });
  await button("Navigate Alex appearances").click();
  await expect(
    page.getByText("Jump between appearances of Alex"),
  ).toBeVisible();
  repeated = true;
  await button("Add a face").click();
  await button("Select Alex again").click();
  await expect(toggle("Show Alex")).toHaveCount(1);
  await expect(tags).toHaveCount(2);
  await button("Remove Alex from view").click();
  await expect(tags).toHaveText(["Blair"]);
  await expect(toggle("Show Alex")).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(toggle("Show Blair")).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await button("Stop following").click();
  await expect(tags).toHaveCount(0);
});
