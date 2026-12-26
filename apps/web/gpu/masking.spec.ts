import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("segment video, draw on a moving object and follow real SAM masks across frames", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "indexer-mask-"));
  try {
    execFileSync(
      "ffmpeg",
      [
        "-nostdin",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        "6",
        "-i",
        path.resolve("gpu/avatar.png"),
        "-vf",
        "crop=390:350:x='max(0,60-10*n)':y=4,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,1,1.9)'",
        "-t",
        "8",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "moving.mp4",
      ],
      { cwd: dir },
    );
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    await page.goto("/ingest");
    await expect(button("Choose recording")).toBeEnabled();
    await page
      .getByLabel("Media file")
      .setInputFiles(path.join(dir, "moving.mp4"));
    await button("Start upload").click();
    const approved = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await button("Core only").click();
    await button("Approve and index").click();
    const response = await approved;
    const api = response.url().split("/videos/")[0],
      video = (await response.json()).video_id;
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    let failMasks = true;
    await page.route("**/videos/" + video + "/masks", (route) =>
      failMasks ? route.fulfill({ status: 503 }) : route.continue(),
    );
    await page
      .getByRole("link", { name: "Tracking & masks", exact: true })
      .click();
    await expect(page.getByLabel("Source recording")).toHaveValue(video);
    await expect(
      page.getByRole("alert").filter({ hasText: "HTTP 503" }),
    ).toBeVisible({ timeout: 12000 });
    failMasks = false;
    await button("Retry masks").click();
    await expect(page.getByText(/Tracked objects will appear/)).toBeVisible();
    await expect(page.getByText(/HTTP 503/)).toHaveCount(0);
    await button("Detect scenes").click();
    await expect(button("Scene 2")).toBeVisible({ timeout: 15000 });
    await expect(page.locator(".shot-row").nth(1)).toContainText(
      "00:00:01.000",
    );
    const canvas = page.getByTestId("mask-canvas");
    await expect(button("Center box")).toBeEnabled();
    await canvas.evaluate((node) =>
      node.scrollIntoView({ block: "center", behavior: "instant" }),
    );
    const box = (await canvas.boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.19, box.y + box.height * 0.12);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.74, box.y + box.height * 0.85, {
      steps: 6,
    });
    await page.mouse.up();
    await expect(page.locator(".selection-rect")).toBeVisible();
    await button("Include").click();
    await canvas.click({
      position: { x: box.width * 0.47, y: box.height * 0.42 },
    });
    await expect(page.locator(".prompt-dot.yes")).toBeVisible();
    await page.getByLabel("Track name").fill("Moving avatar");
    await page.getByLabel("Length").selectOption("500");
    await page.getByRole("checkbox", { name: /approve local masking/ }).check();
    const generated = page.waitForResponse(
      (r) => r.url().endsWith("/masks") && r.request().method() === "POST",
    );
    await button("Track & mask").click();
    const job = (await (await generated).json()).job_id;
    await expect(button("Cancel tracking")).toBeVisible();
    const pixels = page.getByTestId("tracked-pixels");
    await expect(pixels).toBeVisible({ timeout: 160000 });
    const masks = await (
      await page.request.get(api + "/videos/" + video + "/masks/" + job)
    ).json();
    expect(masks.frames).toHaveLength(3);
    expect(masks.frames[2].box[0]).toBeGreaterThan(
      masks.frames[0].box[0] + 0.015,
    );
    await expect(pixels).toHaveAttribute("data-pts", masks.frames[0].pts);
    const target = page.getByTestId("track-box");
    const tag = page.getByTestId("track-name");
    await expect(tag).toHaveText("Moving avatar");
    const firstBox = (await target.boundingBox())!;
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: "../../.local/screens/sam-tracking.png",
      fullPage: true,
    });
    await button("Play track").click();
    await expect(pixels).toHaveAttribute("data-pts", masks.frames[2].pts);
    await expect(tag).toHaveText("Moving avatar");
    expect((await target.boundingBox())!.x).toBeGreaterThan(firstBox.x);
    await expect(
      page.getByRole("button", { name: "Play video" }),
    ).toBeVisible();
    await button("Go to mask").click();
    await expect(pixels).toHaveAttribute("data-pts", masks.frames[0].pts);
    await button("Next frame").click();
    await expect(pixels).toHaveAttribute("data-pts", masks.frames[1].pts);
    await page.getByLabel("Mask style").selectOption("Blur");
    await expect(pixels).toHaveClass(/blur/);
    await button("Scene 2").click();
    await expect(pixels).toHaveCount(0);
    await expect(tag).toHaveCount(0);
    await expect(target).toHaveCount(0);
    await button("Go to mask").click();
    await expect(pixels).toBeVisible();
    await button("Extend forward").click();
    await expect(page.locator(".selection-rect")).toBeVisible();
    await expect(page.getByLabel("Track name")).toHaveValue("Moving avatar");
    await expect(button("Track & mask")).toBeDisabled();
    await button("Moving avatar").click();
    await expect(pixels).toBeVisible();
    await button("Rename").click();
    await page.getByLabel("Mask name").fill("Blue avatar");
    await button("Save mask name").click();
    await expect(button("Blue avatar")).toBeVisible();
    await expect(tag).toHaveText("Blue avatar");
    await expect(pixels).toBeVisible();
    await button("Edit as new").click();
    await expect(page.getByLabel("Track name")).toHaveValue("Blue avatar");
    await expect(page.locator(".selection-rect")).toBeVisible();
    await expect(pixels).toHaveCount(0);
    await page.setViewportSize({ width: 390, height: 844 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await page
      .getByRole("searchbox", { name: "Search subtitles" })
      .fill("object named AVATAR");
    await button("Find moments").click();
    let release!: () => void;
    const waiting = new Promise<void>((resolve) => {
      release = resolve;
    });
    const requested = page.waitForRequest("**/masks/" + job);
    await page.route(
      "**/masks/" + job,
      async (route) => {
        const response = await route.fetch();
        await waiting;
        await route.fulfill({ response });
      },
      { times: 1 },
    );
    await page
      .locator('a[href*="track=' + job + '"]')
      .first()
      .click();
    await requested;
    await button("Scene 2").click();
    release();
    await expect(button("Go to mask")).toBeVisible();
    await expect(page.locator(".track-transport time")).toHaveText(
      "00:00:01.000",
    );
    await expect(pixels).toHaveCount(0);
    await expect(tag).toHaveCount(0);
    await expect(target).toHaveCount(0);
    await button("Go to mask").click();
    await expect(pixels).toBeVisible();
    // A cancelled run must never publish even if the model is already busy.
    await button("Center box").click();
    await page.getByLabel("Track name").fill("Interrupted");
    await page.getByRole("checkbox", { name: /approve local masking/ }).check();
    const next = page.waitForResponse(
      (r) => r.url().endsWith("/masks") && r.request().method() === "POST",
    );
    await button("Track & mask").click();
    const interrupted = (await (await next).json()).job_id;
    await expect(
      page.getByRole("link", { name: /Tracking .*running/ }),
    ).toBeVisible({ timeout: 20000 });
    await button("Cancel tracking").click();
    await expect(
      page.locator(".saved-mask").filter({ hasText: "Interrupted" }),
    ).toContainText("cancelled");
    expect(
      (
        await page.request.get(
          api + "/videos/" + video + "/masks/" + interrupted,
        )
      ).status(),
    ).toBe(404);
    await expect(pixels).toHaveCount(0);
    await page.reload();
    await expect(page.locator(".saved-mask")).toHaveCount(2);
    await button("Blue avatar").click();
    await expect(pixels).toBeVisible();
    await button("Remove Blue avatar").click();
    await button("Delete mask").click();
    await expect(pixels).toHaveCount(0);
    expect(
      (
        await page.request.get(api + "/videos/" + video + "/masks/" + job)
      ).status(),
    ).toBe(404);
    await button("Scene 3").click();
    await expect(page.locator(".track-transport time")).toHaveText(
      "00:00:02.000",
    );
    await button("Center box").click();
    await page.getByLabel("Track name").fill("Long shot");
    await page.getByLabel("Length").selectOption("0");
    await page.getByRole("checkbox", { name: /approve local masking/ }).check();
    await button("Track & mask").click();
    await expect(page.getByText(/2 windows/)).toBeVisible({ timeout: 200000 });
    await button("Play track").click();
    await expect(page.locator(".track-transport time")).toHaveText(
      "00:00:07.833",
      { timeout: 12000 },
    );
    await expect(pixels).toBeVisible();
    await button("Remove Long shot").click();
    await button("Delete mask").click();
    await expect(button("Long shot")).toHaveCount(0);
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    expect(
      (
        await page.request.delete(api + "/videos/" + video, {
          headers: { "X-CSRF": csrf },
        })
      ).status(),
    ).toBe(204);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
