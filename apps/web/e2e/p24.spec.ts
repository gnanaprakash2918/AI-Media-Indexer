import { test, expect } from "@playwright/test";
import path from "node:path";
import { readFileSync } from "node:fs";
import { enter, indexFixture } from "./studio";

test("the catalog hands off to real rows and unrolls the filename filter", async ({
  page,
}) => {
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  const items = [
    { id: crypto.randomUUID(), title: "Sunrise.wav", duration_ms: 4000 },
  ];
  await page.route("**/videos", async (route) => {
    await wait;
    await route.fulfill({ json: { items } });
  });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  const placeholders = page.locator(".catalog-skeleton");
  await expect(placeholders).toBeVisible();
  await expect(placeholders).toHaveAttribute("aria-hidden", "true");
  await expect(page.locator(".recording-entry")).toHaveCount(0);
  await page.getByRole("button", { name: "Grid view" }).click();
  await expect(page.locator(".catalog-skeleton.cards")).toBeVisible();
  release();
  await expect(page.getByRole("link", { name: /Sunrise.wav/ })).toBeVisible();
  await expect(placeholders).toHaveCount(0);
  const field = page.getByLabel("Filter recordings");
  const width = async () => (await field.boundingBox())!.width;
  const closed = await width();
  await field.focus();
  await expect.poll(width).toBeGreaterThan(closed + 10);
  await field.fill("sun");
  await field.press("Tab");
  await expect.poll(width).toBeGreaterThan(closed + 10);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await field.clear();
  await field.press("Tab");
  await expect.poll(width).toBe(closed);
});

test("dashboard lines up its headings, fades the reel as a group and keeps action labels together", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.setViewportSize({ width: 1320, height: 810 });
  await page.route("**/videos", (r) =>
    r.fulfill({
      json: { items: [{ id: crypto.randomUUID(), title: "Sample.mp4" }] },
    }),
  );
  await enter(page);
  await page.locator(".rows .recording").first().waitFor();
  const insets = await page.evaluate(() =>
    [
      ".dash-heading h1",
      ".summary svg",
      ".library-tools h2",
      ".rows .recording .preview",
    ].map(
      (selector) =>
        document.querySelector(selector)!.getBoundingClientRect().left,
    ),
  );
  expect(Math.max(...insets) - Math.min(...insets)).toBeLessThanOrEqual(1);
  await expect(page.locator(".summary svg").first()).toHaveCSS(
    "animation-name",
    "reel-appear",
  );
  for (const width of [580, 375, 320]) {
    await page.setViewportSize({ width, height: 740 });
    const actions = page.locator(".dash-heading a");
    await expect(actions).toHaveCount(2);
    const rects = await actions.evaluateAll((links) =>
      links.map((a) => ({
        top: a.getBoundingClientRect().top,
        space: getComputedStyle(a).whiteSpace,
        overflow: a.scrollWidth - a.clientWidth,
      })),
    );
    expect(rects[0].top).toBe(rects[1].top);
    expect(rects.every((r) => r.space === "nowrap" && r.overflow <= 0)).toBe(
      true,
    );
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
  }
});

test("holding to delete can be abandoned and commits only once on release", async ({
  page,
}) => {
  const item = { id: crypto.randomUUID(), title: "Sample.mp4" };
  let deletes = 0;
  await page.route("**/videos", (r) =>
    r.fulfill({ json: { items: deletes ? [] : [item] } }),
  );
  await page.route("**/videos/" + item.id, (r) => {
    expect(r.request().method()).toBe("DELETE");
    deletes++;
    return r.fulfill({ status: 204 });
  });
  await enter(page);
  const open = page.getByRole("button", { name: "Delete Sample.mp4" });
  await expect(open).toHaveCSS("min-width", "44px");
  await open.click();
  await expect(
    page.getByRole("heading", { name: "Delete recording?" }),
  ).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(
    page.getByRole("button", { name: "Cancel", exact: true }),
  ).toBeFocused();
  const hold = page.getByRole("button", { name: "Hold to delete" });
  await expect(page.getByRole("dialog")).toHaveAccessibleDescription(
    /Sample\.mp4.*cannot be undone.*original file or hosted video stays intact/i,
  );
  await expect(hold).toHaveCSS("white-space", "nowrap");
  const ready = page.getByRole("button", { name: "Release to delete" });
  await hold.click();
  await expect(hold).toBeVisible();
  await page.mouse.down();
  await page.mouse.move(0, 0);
  await page.mouse.up();
  await expect(hold).toHaveText("Hold to delete");
  await hold.hover();
  await page.mouse.down();
  await expect(ready).toBeVisible();
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await expect(open).toBeFocused();
  expect(deletes).toBe(0);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 320, height: 320 });
  await open.click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: "Delete without holding" }).focus();
  await expect(dialog.getByRole("heading")).toBeInViewport({ ratio: 1 });
  expect(
    await dialog.evaluate((el) => el.scrollHeight <= el.clientHeight),
  ).toBe(true);
  await hold.hover();
  await page.mouse.down();
  await expect(ready).toBeVisible();
  expect(deletes).toBe(0);
  await page.mouse.up();
  await expect(page.getByText("No recordings yet")).toBeVisible();
  expect(deletes).toBe(1);
});

test("a long recording name keeps confirmation reachable as the viewport shrinks", async ({
  page,
}) => {
  const item = {
    id: crypto.randomUUID(),
    title: "Long recording ".repeat(30) + ".mp4",
  };
  await page.route("**/videos", (r) => r.fulfill({ json: { items: [item] } }));
  await page.setViewportSize({ width: 375, height: 640 });
  await enter(page);
  await page.getByRole("button", { name: /Delete Long recording/ }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByRole("heading")).toBeInViewport({ ratio: 1 });
  expect(await dialog.evaluate((el) => el.scrollTop)).toBe(0);
  for (const height of [420, 320]) {
    await page.setViewportSize({ width: 375, height });
    await expect(dialog).toHaveCSS("max-height", height - 32 + "px");
    const alternative = dialog.getByRole("button", {
      name: "Delete without holding",
    });
    await alternative.focus();
    await expect(alternative).toBeInViewport({ ratio: 1 });
    expect(
      await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
    ).toBe(true);
  }
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
});

test("the upload button fills only for acknowledged bytes", async ({
  page,
}) => {
  await enter(page);
  await page.goto("/ingest");
  const id = crypto.randomUUID();
  await page.route("**/uploads", (r) =>
    r.fulfill({
      json: {
        id,
        language: "und",
        received_parts: {},
        size_bytes: "8",
        part_bytes: 4,
        state: "open",
      },
    }),
  );
  await page.route("**/uploads/*/parts/0", (r) => r.fulfill({ json: {} }));
  let resume!: () => void;
  const wait = new Promise<void>((resolve) => {
    resume = resolve;
  });
  await page.route("**/uploads/*/parts/1", async (r) => {
    await wait;
    await r.fulfill({ json: {} });
  });
  await page.route("**/uploads/*/complete", (r) =>
    r.fulfill({ json: { video_id: crypto.randomUUID() } }),
  );
  await page.getByLabel("Media file", { exact: true }).setInputFiles({
    name: "upload.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.alloc(8),
  });
  await page.getByRole("button", { name: "Start upload" }).click();
  const uploading = page.getByRole("button", { name: /Uploading/ });
  await expect(uploading).toContainText("50%");
  await expect(uploading).toBeDisabled();
  await expect(
    page.getByRole("progressbar", { name: "Uploaded bytes" }),
  ).toHaveJSProperty("value", 4);
  resume();
  await expect(
    page.getByRole("button", { name: "Approve and index" }),
  ).toBeVisible();
});

test("replaying the dashboard scene keeps filters, counts and recording requests intact", async ({
  page,
}) => {
  let reads = 0;
  await page.route("**/videos", (r) => {
    reads++;
    return r.fulfill({ json: { items: [] } });
  });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  const scene = page.locator(".dash-heading .studio-scene");
  const replay = page.getByRole("button", {
    name: "Replay landscape animation",
  });
  const filter = page.getByLabel("Filter recordings");
  const add = page.getByRole("link", { name: "Add your first recording" });
  await expect(add).toBeVisible();
  await expect(scene).toHaveAttribute("aria-hidden", "true");
  const first = await scene.elementHandle();
  await filter.fill("sunrise");
  await expect(page.getByText("No matching recordings")).toBeVisible();
  await expect(add).toHaveCount(0);
  expect(await first!.evaluate((el) => el.isConnected)).toBe(true);
  await replay.press("Enter");
  await expect(replay).toBeFocused();
  expect(await first!.evaluate((el) => el.isConnected)).toBe(false);
  await expect
    .poll(() =>
      scene.evaluate((el) => el.getAnimations({ subtree: true }).length),
    )
    .toBeGreaterThan(0);
  await expect(filter).toHaveValue("sunrise");
  await expect(page.locator(".summary b")).toHaveText(["0", "00:00:00", "0"]);
  expect(reads).toBe(1);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 320, height: 760 });
  await expect(replay).toBeHidden();
  await expect(scene).toBeVisible();
  expect(
    await scene.evaluate((el) => el.getAnimations({ subtree: true }).length),
  ).toBe(0);
  await page.getByRole("button", { name: "Clear filter" }).click();
  await add.press("Enter");
  await expect(page.getByLabel("Media file", { exact: true })).toBeAttached();
  const files = page.locator(".file-field .media-fan");
  await expect(files).toBeVisible();
  expect(
    await files.evaluate((el) => el.getAnimations({ subtree: true }).length),
  ).toBe(0);
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.getByLabel("Media file", { exact: true }).focus();
  await expect(files.locator("svg").first()).toHaveCSS(
    "transition-property",
    /transform/,
  );
  const drop = page.locator(".file-field").first();
  const dataTransfer = await page.evaluateHandle(() => {
    const data = new DataTransfer();
    data.items.add(new File(["example"], "example.wav", { type: "audio/wav" }));
    return data;
  });
  await drop.dispatchEvent("dragenter", { dataTransfer });
  await expect(drop).not.toHaveCSS("translate", "none");
  await drop.dispatchEvent("dragleave", { dataTransfer });
  await expect(drop).toHaveCSS("translate", "none");
  await drop.dispatchEvent("dragenter", { dataTransfer });
  await drop.dispatchEvent("drop", { dataTransfer });
  await dataTransfer.dispose();
  await expect(drop).toHaveCSS("translate", "none");
  await expect(drop.locator(".check-stroke")).toHaveCSS(
    "animation-name",
    "check-draw",
  );
  await expect(files).toHaveCount(0);
  await expect(page.locator(".file-field.attached")).toContainText(
    "example.wav",
  );
});

test("library graphics settle, preserve totals and respect motion preferences", async ({
  page,
}) => {
  const item = {
    id: crypto.randomUUID(),
    title: "Reel.mp4",
    duration_ms: 23000,
    frame_count: 17,
    cue_count: 0,
    preview_asset_id: null,
  };
  await page.route("**/videos", (r) => r.fulfill({ json: { items: [item] } }));
  await page.addInitScript(() => {
    document.addEventListener("animationstart", (event) => {
      if (
        event.target instanceof Element &&
        event.target.closest(".summary, .recordings")
      )
        document.documentElement.dataset.motion =
          (document.documentElement.dataset.motion ?? "") +
          " " +
          event.animationName;
    });
  });
  const motion = () =>
    page.evaluate(() => document.documentElement.dataset.motion ?? "");
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  const summary = page.getByRole("region", {
    name: "Visible recording summary",
  });
  await expect(summary.locator("b")).toHaveText(["1", "00:00:23", "17"]);
  await expect.poll(motion).toMatch(/reel-fan.*clock-sweep.*frame-scan/);
  await expect.poll(motion).toContain("digit-roll");
  await expect
    .poll(() =>
      summary.evaluate((el) => el.getAnimations({ subtree: true }).length),
    )
    .toBe(0);
  await page.getByRole("button", { name: "Grid view" }).press("Enter");
  await expect.poll(motion).toContain("catalog-grid");
  await page.evaluate(() => delete document.documentElement.dataset.motion);
  await page.getByPlaceholder("Filter by filename").fill("missing");
  await expect(summary.locator("b")).toHaveText(["0", "00:00:00", "0"]);
  await expect.poll(motion).toContain("digit-roll");
  await page.getByRole("button", { name: "Clear filter" }).click();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 375, height: 800 });
  await page.reload();
  await expect(summary.locator("svg").first()).toBeVisible();
  await page.getByRole("button", { name: "List view" }).click();
  await expect(summary.locator("b")).toHaveText(["1", "00:00:23", "17"]);
  expect(await motion()).toBe("");
});

test("sort the catalog, clear active filters and keep evidence visible on a phone", async ({
  page,
}) => {
  const items = ["Interview 12.mp4", "Interview 2.mp4", "Audio.wav"].map(
    (title, i) => ({
      id: crypto.randomUUID(),
      title,
      duration_ms: [11000, 12000, 4000][i],
      frame_count: i ? 0 : 3,
      cue_count: i === 1 ? 0 : 2,
      can_reindex: true,
      preview_asset_id: null,
    }),
  );
  await page.route("**/videos", (r) => r.fulfill({ json: { items } }));
  await enter(page);
  const entries = page.locator(".recording-entry");
  const order = page.getByLabel("Sort recordings");
  await order.selectOption("name");
  await expect(entries.locator("h3")).toHaveText([
    "Audio.wav",
    "Interview 2.mp4",
    "Interview 12.mp4",
  ]);
  await order.selectOption("longest");
  await expect(entries.first()).toContainText("Interview 2.mp4");
  const filter = page.getByLabel("Filter recordings");
  await filter.fill("Interview");
  await page.getByLabel("Available evidence").selectOption("transcript");
  await expect(entries).toHaveCount(1);
  await page.getByRole("button", { name: "Clear filter" }).press("Enter");
  await expect(filter).toBeFocused();
  await expect(entries).toHaveCount(3);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Find moments" })
    .click();
  await expect(
    page.getByRole("textbox", { name: "Search subtitles" }),
  ).toBeVisible();
  await page.goBack();
  await expect(order).toHaveValue("longest");
  await page.setViewportSize({ width: 320, height: 720 });
  const summary = page.getByRole("region", {
    name: "Visible recording summary",
  });
  await expect(summary.getByText("00:00:27")).toBeVisible();
  await expect(entries.first().getByText("00:00:12")).toBeVisible();
  await expect(entries.first().getByText("Playback")).toBeVisible();
  await expect(entries.nth(1).getByText("Visual search")).toBeVisible();
  await expect(
    entries.nth(1).getByText("Transcript", { exact: true }),
  ).toBeVisible();
  for (const layout of ["Grid view", "List view"]) {
    await page.getByRole("button", { name: layout }).click();
    await expect(
      page.getByRole("button", { name: "Delete Audio.wav" }),
    ).toBeVisible();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBe(320);
  }
});

test("identical recording titles stay distinct through filtering, deletion and coverage", async ({
  page,
}) => {
  const items = ["13579bdf", "2468ace0"].map((prefix, i) => ({
    id: prefix + crypto.randomUUID().slice(8),
    title: "Meeting.mp4",
    duration_ms: 5000,
    frame_count: i,
    cue_count: 1,
    preview_asset_id: null,
  }));
  await page.route("**/videos", (r) => r.fulfill({ json: { items } }));
  await page.route("**/videos?view=names", (r) =>
    r.fulfill({ json: { items } }),
  );
  await enter(page);
  const cards = page.locator(".recording-entry");
  await expect(cards.first().getByRole("heading")).toHaveText(
    "Meeting.mp4 · 13579bdf",
  );
  await expect(cards.last()).toContainText("1 frame · 1 cue");
  await page.getByLabel("Available evidence").selectOption("frames");
  await expect(cards).toHaveCount(1);
  await page
    .getByRole("button", { name: "Delete Meeting.mp4 · 2468ace0" })
    .click();
  await expect(page.getByRole("dialog")).toContainText("2468ace0");
  await page.keyboard.press("Escape");
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const options = page.getByLabel("Index coverage source").locator("option");
  await expect(options.nth(1)).toHaveText("Meeting.mp4 · 13579bdf");
  await expect(options.nth(2)).toHaveText("Meeting.mp4 · 2468ace0");
});

test("visible posters move from their actual positions and a new choice interrupts the move", async ({
  page,
}) => {
  const items = Array.from({ length: 5 }, (_, i) => ({
    id: crypto.randomUUID(),
    title: "Lake " + i + ".mp4",
    duration_ms: 4000,
  }));
  await page.route("**/videos", (r) => r.fulfill({ json: { items } }));
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.setViewportSize({ width: 1320, height: 1000 });
  await enter(page);
  const poster = page.locator(".recording .preview").first();
  await poster.waitFor();
  const original = await poster.elementHandle();
  const grid = page.getByRole("button", { name: "Grid view" });
  const list = page.getByRole("button", { name: "List view" });
  const transitions = () =>
    page.evaluate(() =>
      document
        .getAnimations()
        .filter((a) => a.id === "recording-poster")
        .map((a) => a.effect!.getTiming().delay ?? 0),
    );
  await grid.press("Enter");
  const delays = await transitions();
  expect(delays.length).toBeGreaterThan(1);
  expect(delays[1]).toBeGreaterThan(delays[0]);
  const moving = await poster.evaluateHandle((el) =>
    el.getAnimations().find((a) => a.id === "recording-poster")!,
  );
  await list.press("Enter");
  expect(await moving.evaluate((a) => a.playState)).toBe("idle");
  await expect(list).toBeFocused();
  await expect.poll(transitions).toHaveLength(0);
  expect(
    await original.evaluate(
      (el) => el === document.querySelector(".recording .preview"),
    ),
  ).toBe(true);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await grid.press("Enter");
  expect(await transitions()).toEqual([]);
});

test("layout indicator follows selection and preview feedback leaves the poster fixed", async ({
  page,
}) => {
  const id = crypto.randomUUID();
  await page.route("**/videos", (route) =>
    route.fulfill({
      json: {
        items: [
          {
            id,
            title: "Frame study.mp4",
            duration_ms: 14000,
            frame_count: 14,
            cue_count: 1,
            preview_asset_id: null,
          },
        ],
      },
    }),
  );
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  const views = page.getByRole("group", { name: "Recording layout" });
  const indicator = () =>
    views.evaluate((el) => {
      const css = getComputedStyle(el, "::before");
      return [css.transitionProperty, new DOMMatrix(css.transform).m41];
    });
  await expect.poll(indicator).toEqual(["transform", 38]);
  await views.getByRole("button", { name: "Grid view" }).click();
  await expect.poll(indicator).toEqual(["transform", 0]);
  const card = page.getByRole("link", { name: /Frame study/ });
  const poster = card.locator("canvas");
  const preview = card.locator(".preview");
  await expect
    .poll(() => preview.evaluate((el) => el.getAnimations().length))
    .toBe(0);
  const radii = await preview.evaluate((el) => {
    const outer = el.closest(".recording-slot")!;
    const radius = (node: Element) =>
      parseFloat(getComputedStyle(node).borderTopLeftRadius);
    return {
      inset:
        el.getBoundingClientRect().left - outer.getBoundingClientRect().left,
      radiusDifference: radius(outer) - radius(el),
    };
  });
  expect(radii.radiusDifference).toBeCloseTo(radii.inset);
  await expect(preview).toHaveCSS("background-image", /in oklch/);
  await expect(preview).toHaveCSS("isolation", "isolate");
  expect(
    await preview.evaluate(
      (el) => getComputedStyle(el, "::before").mixBlendMode,
    ),
  ).toBe("multiply");
  await expect(poster).toHaveCSS("mix-blend-mode", "normal");
  const bounds = await poster.boundingBox();
  await views.getByRole("button", { name: "List view" }).press("Tab");
  await expect(card).toBeFocused();
  const ring = () =>
    card
      .locator(".preview")
      .evaluate((el) => getComputedStyle(el, "::after").opacity);
  await expect.poll(ring).toBe("1");
  expect(await poster.boundingBox()).toEqual(bounds);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await views.getByRole("button", { name: "List view" }).click();
  expect(await indicator()).toEqual(["none", 38]);
  await expect.poll(ring).toBe("0");
});

test("recording layout follows the controls across refresh and ingest", async ({
  page,
}) => {
  await enter(page);
  const grid = page.getByRole("button", { name: "Grid view" });
  await grid.click();
  await page.reload();
  await expect(grid).toHaveAttribute("aria-pressed", "true");
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media" })
    .click();
  await expect(grid).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "List view" }).click();
  await page.goBack();
  await expect(grid).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await expect(grid).toHaveAttribute("aria-pressed", "false");
});

test("blocked browser preferences keep the library and settings usable", async ({
  page,
}) => {
  const item = {
    id: crypto.randomUUID(),
    title: "Sample.mp4",
    duration_ms: 5000,
    frame_count: 0,
    cue_count: 0,
    preview_asset_id: null,
  };
  let deleted = false;
  await page.route("**/videos", (r) =>
    r.fulfill({ json: { items: deleted ? [] : [item] } }),
  );
  await page.route("**/videos/" + item.id, (r) => {
    expect(r.request().method()).toBe("DELETE");
    deleted = true;
    return r.fulfill({ status: 204 });
  });
  await page.addInitScript(() => {
    Object.defineProperty(window, "localStorage", {
      get() {
        throw new DOMException("Blocked", "SecurityError");
      },
    });
  });
  await enter(page);
  const grid = page.getByRole("button", { name: "Grid view" });
  await grid.click();
  await expect(grid).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Delete Sample.mp4" }).click();
  await page
    .getByRole("button", { name: "Delete without holding" })
    .press("Enter");
  await page.getByRole("button", { name: "Delete recording" }).click();
  await expect(page.getByText("No recordings yet")).toBeVisible();
  await expect(page.getByRole("button", { name: /Can resume/ })).toHaveCount(0);
  const names = page.waitForResponse("**/videos?view=names");
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
  await expect(page.getByLabel("Index coverage source")).toBeVisible();
  expect((await names).ok()).toBe(true);
  await expect(page.getByLabel("Recording layout")).toHaveCount(0);
});

test("an empty read-only player offers no unavailable intake route", async ({
  page,
}) => {
  await page.route(/\/api\/v1\/(local\/)?session$/, async (route) => {
    const response = await route.fetch();
    if (!response.ok()) return route.fulfill({ response });
    const session = await response.json();
    for (const library of session.memberships) {
      library.actions = ["read"];
      library.role = "viewer";
    }
    return route.fulfill({ json: session });
  });
  await page.route("**/videos?view=summary", (r) =>
    r.fulfill({ json: { items: [] } }),
  );
  await enter(page);
  await page.goto(page.url() + "/player");
  await expect(
    page.getByRole("heading", { name: "No recordings yet" }),
  ).toBeVisible();
  await expect(page.getByRole("link", { name: "Ingest media" })).toHaveCount(0);
});

test("a shelf fling snaps to a recording, stops on contact and never opens a clip", async ({
  page,
}) => {
  const items = Array.from({ length: 70 }, (_, i) => ({
    id: crypto.randomUUID(),
    title: "Take " + i + ".mp4",
    duration_ms: 12000,
    frame_count: 0,
    cue_count: 1,
  }));
  await page.route("**/libraries/*/videos?view=summary", (r) =>
    r.fulfill({ json: { items } }),
  );
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  await page.getByRole("link", { name: "Find moments", exact: true }).click();
  const rail = page.locator(".shelf-cards");
  await rail.locator(".shelf-window a").first().waitFor();
  const pick = page.getByRole("combobox", { name: "Recording", exact: true });
  const scroll = () => rail.evaluate((el) => el.scrollLeft);
  async function flick() {
    const b = (await rail.boundingBox())!;
    await page.mouse.move(b.x + b.width * 0.72, b.y + 26);
    await page.mouse.down();
    await page.mouse.move(b.x + b.width * 0.72 - 170, b.y + 26, { steps: 5 });
    await page.mouse.up();
  }
  await flick();
  await expect(rail).toHaveAttribute("data-settling", "");
  await expect(rail).not.toHaveAttribute("data-settling", "");
  expect(await scroll()).toBeGreaterThan(230);
  const aligned = () =>
    rail.evaluate((el) => {
      const track = el.querySelector<HTMLElement>(".shelf-window")!;
      const step = track.getBoundingClientRect().width / 70;
      const n =
        (el.scrollLeft -
          track.offsetLeft +
          parseFloat(getComputedStyle(el).paddingLeft)) /
        step;
      return Math.abs(n - Math.round(n)) * step;
    });
  expect(await aligned()).toBeLessThan(1);
  await flick();
  await expect(rail).toHaveAttribute("data-settling", "");
  await page.mouse.down();
  const stopped = await scroll();
  await expect(rail).not.toHaveAttribute("data-settling", "");
  await page.mouse.up();
  await rail.evaluate(
    () =>
      new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      ),
  );
  expect(await scroll()).toBe(stopped);
  await expect(pick).toHaveValue("");
  await flick();
  await expect(rail).toHaveAttribute("data-settling", "");
  await page.keyboard.press("Tab");
  await expect(rail).not.toHaveAttribute("data-settling", "");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await flick();
  expect(await rail.getAttribute("data-settling")).toBeNull();
  expect(await aligned()).toBeLessThan(1);
  await expect(pick).toHaveValue("");
});

test("the recording shelf stays bounded across scrolling, keyboard selection and resize", async ({
  page,
}) => {
  const items = Array.from({ length: 1000 }, (_, i) => ({
    id: crypto.randomUUID(),
    title: "Interview " + i + ".mp4",
    duration_ms: 30000,
    frame_count: 0,
    cue_count: 0,
    preview_asset_id: null,
  }));
  await page.route("**/libraries/*/videos?view=summary", (r) =>
    r.fulfill({ json: { items } }),
  );
  await page.route("**/events", (r) => r.fulfill({ status: 204 }));
  await page.route("**/stats?video_id=*", (r) => r.fulfill({ json: {} }));
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  const rail = page.locator(".shelf-cards");
  const previews = rail.locator("canvas");
  const selected = rail.locator('a[aria-current="true"]');
  const choose = page.getByRole("combobox", { name: "Recording", exact: true });
  await expect(previews.first()).toBeVisible();
  await expect(
    rail.getByRole("link", { name: /Open recording Interview 0\.mp4/ }),
  ).toHaveAccessibleName(/00:00:30/);
  expect(await previews.count()).toBeLessThan(20);
  const card = rail.getByRole("link", {
    name: /Open recording Interview 0\.mp4/,
  });
  await expect(card).toHaveCSS("animation-name", "shelf-depth");
  const earlier = page.getByRole("button", { name: "Earlier recordings" });
  const later = page.getByRole("button", { name: "Later recordings" });
  for (const button of [earlier, later]) {
    const bounds = await button.boundingBox();
    expect(bounds!.width).toBeGreaterThanOrEqual(44);
    expect(bounds!.height).toBeGreaterThanOrEqual(44);
  }
  const bounce = () =>
    rail.evaluate((el) =>
      el.getAnimations({ subtree: true }).some((a) => a.id === "shelf-edge"),
    );
  await earlier.press("Enter");
  expect(await bounce()).toBe(true);
  await expect.poll(bounce).toBe(false);
  expect(await rail.evaluate((el) => el.scrollLeft)).toBe(0);
  await later.press("Enter");
  await expect
    .poll(() => rail.evaluate((el) => el.scrollLeft))
    .toBeGreaterThan(0);
  await earlier.press("Enter");
  await expect.poll(() => rail.evaluate((el) => el.scrollLeft)).toBe(0);
  await expect(rail).toHaveCSS("mask-image", /linear-gradient/);
  await expect(page.locator(".shelf-track .lucide").first()).toHaveCSS(
    "stroke-width",
    "1.8px",
  );
  await card.hover();
  const start = (await card.boundingBox())!;
  await page.mouse.down();
  await page.mouse.move(start.x + start.width + 70, start.y + 30, { steps: 5 });
  await expect(card).not.toHaveCSS("transform", "none");
  await expect(card).not.toHaveCSS("translate", "none");
  await page.mouse.up();
  await expect(card).toHaveCSS("transform", "none");
  await expect(card).toHaveCSS("translate", "none");
  await expect(choose).toHaveValue("");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(card).toHaveCSS("animation-name", "none");
  await earlier.press("Enter");
  expect(await bounce()).toBe(false);
  await card.hover();
  await page.mouse.down();
  await page.mouse.move(start.x - 20, start.y + 30, { steps: 5 });
  await expect
    .poll(() => rail.evaluate((el) => el.scrollLeft))
    .toBeGreaterThan(40);
  await expect(card).toHaveCSS("transform", "none");
  await page.mouse.up();
  await expect(choose).toHaveValue("");
  await choose.selectOption(items[999].id);
  await expect(selected).toContainText(items[999].title);
  await expect(selected).toBeInViewport();
  await page.setViewportSize({ width: 375, height: 750 });
  await expect(selected).toBeInViewport();
  await selected.press("Shift+Tab");
  await expect(rail.locator("a:focus")).toContainText(items[998].title);
  await page.keyboard.press("Enter");
  await expect(choose).toHaveValue(items[998].id);
  await page.goBack();
  await expect(selected).toContainText(items[999].title);
  await expect(selected).toBeInViewport();
  await rail.evaluate((el) => {
    el.scrollLeft = 0;
  });
  await expect(
    rail.getByRole("link", { name: /Open recording Interview 0\.mp4/ }),
  ).toBeInViewport();
  await rail.evaluate((el) => {
    el.scrollLeft = el.scrollWidth / 2;
  });
  await expect(
    rail.getByRole("link", { name: /Open recording Interview 500\.mp4/ }),
  ).toBeInViewport();
  expect(await previews.count()).toBeLessThan(20);
  await choose.selectOption(items[235].id);
  await expect(selected).toContainText(items[235].title);
  await expect(selected).toBeInViewport();
});

test("large libraries page locally, filter all recordings and skip playback lookups", async ({
  page,
}) => {
  const items = Array.from({ length: 1000 }, (_, i) => ({
    id: crypto.randomUUID(),
    title: "Interview " + i + ".mp4",
    duration_ms: 350000,
    cue_count: i % 2 ? 72 : 0,
    frame_count: i % 3 ? 200 : 0,
    can_reindex: true,
    preview_asset_id: i === 0 ? crypto.randomUUID() : null,
  }));
  let lists = 0;
  const playback: string[] = [];
  const media = new Set<string>();
  await page.route("**/libraries/*/videos", (route) => {
    lists++;
    return route.fulfill({ json: { items } });
  });
  await page.route("**/videos/*/playback", (route) => {
    playback.push(route.request().url());
    return route.abort();
  });
  await page.route("**/media/*", (route) => {
    media.add(route.request().url().split("/").pop()!);
    return route.abort();
  });
  await page.route("**/events", (route) => route.fulfill({ status: 204 }));
  await enter(page);
  const rows = page.locator(".recording-entry");
  await expect(rows).toHaveCount(36);
  await expect.poll(() => [...media]).toEqual([items[0].preview_asset_id]);
  const next = page.getByRole("button", { name: "Next page" }).first();
  await next.press("Enter");
  await expect(rows.first()).toContainText(items[36].title);
  const evidence = page.getByLabel("Available evidence");
  await evidence.selectOption("transcript");
  await expect(rows.first()).toContainText(items[1].title);
  await page.getByLabel("Filter recordings").fill("999.mp4");
  await expect(rows).toHaveCount(1);
  await expect(rows).toContainText(items[999].title);
  await evidence.selectOption("frames");
  await page.getByRole("button", { name: "Clear filter" }).click();
  await expect(rows).toHaveCount(36);
  await next.click();
  await page.getByRole("button", { name: "Grid view" }).click();
  await expect(rows.first()).toContainText(items[36].title);
  expect(lists).toBe(1);
  expect(playback).toEqual([]);
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await page.goBack();
  await expect(rows.first()).toContainText(items[36].title);
  await expect(page.getByRole("button", { name: "Grid view" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  for (const width of [320, 375, 820, 1024, 1340, 1600]) {
    await page.setViewportSize({ width, height: 850 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
});

test("ingest lists the whole library separately from imports and resumes only interrupted stages", async ({
  page,
}) => {
  await page.addInitScript(() => {
    class Stream extends EventTarget {
      changed = () => this.dispatchEvent(new MessageEvent("job.progress"));
      constructor() {
        super();
        window.addEventListener("stage-changed", this.changed);
      }
      close() {
        window.removeEventListener("stage-changed", this.changed);
      }
    }
    Object.defineProperty(window, "EventSource", { value: Stream });
  });
  const records = Array.from({ length: 24 }, (_, index) => ({
    id: crypto.randomUUID(),
    title: index === 0 ? "Hosted video" : "Saved " + index + ".mp4",
    duration_ms: 9000,
    frame_count: 9,
    clip_count: 4,
    cue_count: 0,
    can_reindex: true,
    resumable:
      index === 0
        ? [{ id: "failed", stage: "embeddings", revision: 9, state: "failed" }]
        : index === 23
          ? [
              {
                id: "interrupted",
                stage: "face",
                revision: 11,
                state: "interrupted",
              },
            ]
          : [],
  }));
  const pending = {
    id: crypto.randomUUID(),
    title: "Unpublished.mp4",
    job_id: "paused",
    resumable: [
      { id: "paused", stage: "playback", revision: 5, state: "paused" },
    ],
  };
  await page.route("**/libraries/*/videos", (route) =>
    route.fulfill({ json: { items: records } }),
  );
  await page.route("**/libraries/*/intake", (route) =>
    route.fulfill({ json: { items: [pending] } }),
  );
  await page.route("**/videos/*/playback", (route) => route.abort());
  const calls: unknown[] = [];
  await page.route("**/jobs/*/actions", (route) => {
    calls.push(route.request().postDataJSON());
    return route.fulfill({ json: { state: "ready" } });
  });
  await page.route(/\/jobs\/(failed|paused|interrupted)$/, (route) =>
    route.fulfill({
      json: {
        id: "recovered",
        stage: "embeddings",
        state: "ready",
        revision: 10,
        attempts: 1,
        created_at: "2026-12-19T12:00:00Z",
      },
    }),
  );
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media" })
    .click();
  const saved = page.getByRole("region", { name: "Library recordings" });
  await page.getByRole("button", { name: "View library (24)" }).click();
  await expect(
    saved.getByRole("heading", { name: "Hosted video" }),
  ).toBeInViewport();
  await expect(saved.locator(".info small").first()).not.toContainText(
    "HOSTED VIDEO",
  );
  await expect(saved.locator(".recording-entry")).toHaveCount(24);
  await expect(saved.getByRole("button", { name: /Resume/ })).toHaveCount(2);
  await expect(saved.getByText("Unpublished.mp4")).toHaveCount(0);
  const recoverable = saved.getByRole("button", { name: "Can resume (2)" });
  await recoverable.click();
  await expect(saved.locator(".recording-entry")).toHaveCount(2);
  await saved.getByLabel("Filter recordings").fill("Saved 23.");
  await expect(saved.locator(".recording-entry")).toHaveCount(1);
  await page
    .getByLabel("Media file", { exact: true })
    .setInputFiles(path.resolve("../../.local/fixtures/lantern.mp4"));
  records[23].clip_count = 6;
  await page.evaluate(() => window.dispatchEvent(new Event("stage-changed")));
  await expect(saved.getByText(/6 clips/)).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Start upload" }),
  ).toBeVisible();
  await expect(saved.getByLabel("Filter recordings")).toHaveValue("Saved 23.");
  await saved.getByRole("button", { name: /Resume/ }).click();
  await expect(page).toHaveURL(/\/jobs\/interrupted$/);
  await page.goBack();
  await expect(saved.getByLabel("Filter recordings")).toHaveValue("Saved 23.");
  await saved.getByLabel("Filter recordings").clear();
  await expect(recoverable).toHaveAttribute("aria-pressed", "true");
  await saved
    .getByRole("button", { name: /Resume Rebuild search index/ })
    .click();
  await expect(page).toHaveURL(/\/jobs\/failed$/);
  await page.goBack();
  await page
    .locator(".job-entry")
    .getByRole("button", { name: /Resume/ })
    .click();
  await expect(page).toHaveURL(/\/jobs\/paused$/);
  expect(calls).toEqual([
    { action: "resume", expected_revision: 11 },
    { action: "retry", expected_revision: 9 },
    { action: "resume", expected_revision: 5 },
  ]);
});
test("Complete the library and intake screens", async ({ page }) => {
  await enter(page);
  await page
    .getByRole("main")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  await expect(page.getByText("Permissions", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Choose recording" }),
  ).toBeEnabled();
  await page
    .getByLabel("Media file")
    .setInputFiles(path.resolve("../../.local/fixtures/lantern.mp4"));
  await expect(
    page.getByRole("button", { name: "Start upload" }),
  ).toBeEnabled();
});

test("recording layout, filters and grouped navigation", async ({ page }) => {
  await enter(page);
  const navigation = page.getByRole("navigation");
  await expect(navigation.getByText("Explore")).toBeVisible();
  await page.getByRole("button", { name: "List view" }).click();
  await expect(page.getByRole("button", { name: "List view" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByLabel("Filter recordings").fill("nothing like this");
  await page.getByRole("button", { name: "Clear filter" }).click();
  await page.getByRole("button", { name: "Grid view" }).click();
  await page.screenshot({ path: "../../.local/screens/library.png" });
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});

test("ingest opens from a deep link in a fresh browser session", async ({
  page,
  context,
}) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Ingest media" }),
  ).toBeVisible();
  const url = page.url();
  await context.clearCookies();
  await page.goto(url);
  await expect(page.getByLabel("Media file")).toBeAttached();
  for (const width of [320, 768, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
  }
});
test("recover and delete an owner recording, including evidence and media", async ({
  page,
}) => {
  await enter(page);
  const id = crypto.randomUUID();
  const name = id + ".mp4";
  const root =
    "/api/v1/libraries/" +
    (await page.getByLabel("Library", { exact: true }).inputValue());
  const session = await (await page.request.get("/api/v1/session")).json();
  const headers = { "X-CSRF": session.csrf };
  const other =
    "/api/v1/libraries/" +
    session.memberships.find((m: { id: string }) => !root.endsWith(m.id)).id;
  await page.goto("/ingest");
  await page.getByLabel("Media file").setInputFiles({
    name,
    mimeType: "video/mp4",
    buffer: readFileSync(path.resolve("../../.local/fixtures/lantern.mp4")),
  });
  await page.getByLabel("Subtitle file").setInputFiles({
    name: "index.srt",
    mimeType: "text/plain",
    buffer: Buffer.from("1\n00:00:01,000 --> 00:00:03,000\n" + id + "\n"),
  });
  await page.getByRole("button", { name: "Start upload" }).click();
  await expect(
    page.getByRole("button", { name: "Approve and index" }),
  ).toBeEnabled();
  await page.reload();
  await page
    .locator(".job-entry")
    .filter({ hasText: name })
    .getByRole("button", { name: "Review upload" })
    .click();
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve and index" }).click();
  const { video_id: video, job_id: parent } = await (await reviewed).json();
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 30000,
  });
  const children = (
    await (await page.request.get(root + "/jobs/" + parent)).json()
  ).analyses;
  expect(children.length).toBeGreaterThan(0);
  // A one-recording page must include every selected stage, even if the
  // most recent entry is a child that ran independently of the core.
  const grouped = await page.request.get(root + "/jobs?by_video=true&limit=1");
  expect(grouped.ok()).toBeTruthy();
  const { items } = await grouped.json();
  expect(items.map((row: { id: string }) => row.id).sort()).toEqual(
    [parent, ...children.map((child: { id: string }) => child.id)].sort(),
  );
  const detail = await (
    await page.request.get(root + "/jobs/" + children[0].id)
  ).json();
  expect(detail.other_stages.map((row: { id: string }) => row.id)).toContain(
    parent,
  );
  const url = "/videos/" + video;
  const playback = root + url + "/playback";
  const asset =
    root +
    "/media/" +
    (await (await page.request.get(playback)).json()).asset_id;
  const hits = async () =>
    (
      await (
        await page.request.post(root + "/search", {
          headers,
          data: { query: '"' + id + '"' },
        })
      ).json()
    ).items;
  const graph = async () =>
    JSON.stringify(
      await (await page.request.get(root + "/graph/evidence")).json(),
    );
  expect(await hits()).toHaveLength(1);
  expect(await graph()).toContain(id);
  expect((await page.request.delete(other + url, { headers })).status()).toBe(
    404,
  );
  expect((await page.request.delete(root + url)).status()).toBe(403);
  await page.getByRole("link", { name: "Dashboard" }).click();
  const remove = page.getByRole("button", { name: "Delete " + name });
  await remove.click();
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  expect((await page.request.get(asset)).ok()).toBeTruthy();
  await page.getByRole("button", { name: "Grid view" }).click();
  await remove.click();
  await page.getByRole("button", { name: "Delete without holding" }).click();
  // Range reads may finish before deletion or lose authorization afterwards.
  // Capture every response, including requests that outlive the mounted video.
  const [responses] = await Promise.all([
    Promise.all(
      Array.from({ length: 12 }, () =>
        page.request.get(asset, { headers: { Range: "bytes=0-15" } }),
      ),
    ),
    page.getByRole("button", { name: "Delete recording", exact: true }).click(),
  ]);
  for (const response of responses)
    expect([206, 404]).toContain(response.status());
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Recordings" })).toBeVisible();
  await expect(remove).toHaveCount(0);
  for (const path of [asset, playback, root + url + "/window"])
    expect((await page.request.get(path)).status()).toBe(404);
  for (const { id } of children)
    expect((await page.request.get(root + "/jobs/" + id)).status()).toBe(404);
  expect(await hits()).toHaveLength(0);
  expect(await graph()).not.toContain(id);
});

test("dashboard defers heavy tools until opened", async ({ page }) => {
  const loaded: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (
      /\/(ReviewPage|TrackingPage|Explorer|SearchPage|Tracks)\.tsx$/.test(path)
    )
      loaded.push(path);
  });
  await enter(page);
  expect(loaded).toEqual([]);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  await expect(
    page.getByRole("textbox", { name: "Search subtitles" }),
  ).toBeVisible();
  expect(loaded).toContain("/src/features/search/SearchPage.tsx");
  expect(loaded).not.toContain("/src/features/graph/Explorer.tsx");
});

test("a selected recording follows its clips across tools and Back", async ({
  page,
}) => {
  await enter(page);
  const videos = [
    {
      id: crypto.randomUUID(),
      title: "Lake morning.mp4",
      duration_ms: 23000,
      frame_count: 23,
      cue_count: 6,
    },
    {
      id: crypto.randomUUID(),
      title: "Alpine walk.mp4",
      duration_ms: 61000,
      frame_count: 61,
      cue_count: 12,
    },
  ];
  const [a, b] = videos;
  await page.route("**/videos?view=summary", (r) =>
    r.fulfill({ json: { items: videos } }),
  );
  await page.route("**/stats?video_id=*", (r) =>
    r.fulfill({
      json: { recordings: 1, scene: r.request().url().endsWith(a.id) ? 4 : 9 },
    }),
  );
  await page.route("**/search", (r) => {
    const { query, filters, offset } = r.request().postDataJSON();
    const [kind] = filters.channels;
    const [id] = filters.video_ids;
    const video = videos.find((v) => v.id === id)!;
    const terms: Record<string, string> = {
      scene: "scenes",
      object: "detected objects",
      ocr: "screen text",
      sound: "sounds",
    };
    if (filters.video_ids.length !== 1 || terms[kind] !== query)
      return r.fulfill({ status: 422 });
    return r.fulfill({
      json: {
        tracks: {
          more: offset === 0,
          items: [
            {
              id: crypto.randomUUID(),
              fragment_id: crypto.randomUUID(),
              video_id: id,
              title: video.title,
              kind,
              label: kind + " · " + video.title + " · " + offset,
              start_ms: 1100,
              end_ms: 2000,
              state: "estimated",
              overlap: false,
            },
          ],
        },
      },
    });
  });
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  const shelf = page.getByRole("region", { name: "Browse recordings" });
  const link = (name: RegExp) => shelf.getByRole("link", { name });
  await link(/Open recording Lake/).click();
  await expect(
    page.getByRole("combobox", { name: "Recording", exact: true }),
  ).toHaveValue(a.id);
  await link(/Scenes.*4/).click();
  const clips = page.locator(".track-result");
  await expect(clips).toContainText("scene · Lake morning.mp4 · 0");
  await page.getByRole("button", { name: "Next clips" }).click();
  await expect(clips).toContainText("Lake morning.mp4 · 12");
  await link(/Open recording Alpine/).click();
  await expect(clips).toContainText("Alpine walk.mp4 · 0");
  await expect(clips).not.toContainText("Lake");
  await expect(link(/Scenes.*9/)).toBeVisible();
  await page.goBack();
  await expect(clips).toContainText("Lake morning.mp4 · 12");
  for (const [title, channel] of [
    ["Objects", "object"],
    ["Sounds", "sound"],
    ["Screen text", "ocr"],
  ]) {
    await link(new RegExp(title)).click();
    await expect(clips).toContainText(channel + " · Lake morning.mp4");
  }
  await page.screenshot({
    path: "../../.local/screens/recording-artifacts.png",
  });
  for (const w of [320, 800, 1440]) {
    await page.setViewportSize({ width: w, height: 900 });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBeTruthy();
  }
  await link(/Ask about video/).click();
  await expect(page.getByLabel("Ask about a recording")).toHaveValue(a.id);
  await link(/Open recording Alpine/).click();
  await expect(page.getByLabel("Ask about a recording")).toHaveValue(b.id);
  const graph = page.waitForRequest((r) =>
    r.url().includes("/graph/evidence?video_id=" + b.id),
  );
  await link(/Connections/).click();
  await graph;
  await expect(page.getByLabel("Graph recording")).toHaveValue(b.id);
  await expect(link(/Voice clips/)).toHaveAttribute(
    "href",
    new RegExp("people\\?source=" + b.id + "&kind=voice"),
  );
  await expect(link(/Masks/)).toHaveAttribute(
    "href",
    new RegExp("tracking\\?source=" + b.id),
  );
  const jobs = page.waitForRequest(
    (r) => r.url().includes("/jobs?") && r.url().includes("video_id=" + b.id),
  );
  await link(/Indexing/).click();
  await jobs;
  await link(/Find moments/).click();
  await expect(
    page.getByRole("combobox", { name: "Recording", exact: true }),
  ).toHaveValue(b.id);
  await link(/Browse all recordings/).click();
  await expect(
    page.getByRole("combobox", { name: "Recording", exact: true }),
  ).toHaveValue("");
  await expect(
    page.getByRole("group", { name: "Recording artifacts" }),
  ).toHaveCount(0);
});

test("dashboard opens a recording with working, scoped artifact links", async ({
  page,
}) => {
  test.setTimeout(120000);
  const library = page.waitForResponse((r) => r.url().endsWith("/videos"));
  await enter(page);
  // The P24 gate can run on its own, before the P07 upload journey.
  const { items } = await (await library).json();
  if (!items.some((item: { title: string }) => item.title === "lantern.mp4")) {
    indexFixture();
    await page.reload();
  }
  const link = page.getByRole("link", { name: /lantern.mp4/ }).first();
  await link.scrollIntoViewIfNeeded();
  const loaded = link.locator(".preview");
  await expect(loaded.locator("canvas")).toHaveAttribute("data-ready", "true");
  expect(
    await loaded.evaluate((el) => getComputedStyle(el, "::before").content),
  ).toBe("none");
  await expect(loaded).toHaveCSS("background-image", "none");
  await link.click();
  const id = page.url().split("/video/")[1].split("/")[0];
  const artifacts = page.getByRole("group", { name: "Recording artifacts" });
  await expect(artifacts).toBeVisible();
  await expect(
    page
      .getByRole("navigation")
      .getByRole("link", { name: "Graph", exact: true }),
  ).toHaveAttribute("href", new RegExp("graph\\?source=" + id));
  await expect(page.locator(".shelf-cards a[aria-current=true]")).toContainText(
    "lantern.mp4",
  );
  await expect(page.locator("video")).toBeVisible();
  await expect(
    page.locator(".shelf-cards a[aria-current=true] canvas"),
  ).toHaveAttribute("data-ready", "true");
  await page.screenshot({ path: "../../.local/screens/recording-review.png" });
  for (const name of ["Scenes", "Objects", "Screen text", "Sounds"]) {
    const result = page.waitForResponse(
      (r) => r.url().endsWith("/search") && r.request().method() === "POST",
    );
    await artifacts.getByRole("link", { name: new RegExp(name) }).click();
    const response = await result;
    expect(response.status()).toBe(200);
    expect(response.request().postDataJSON().filters.video_ids).toEqual([id]);
    expect((await response.json()).tracks.items).toBeInstanceOf(Array);
  }
});
