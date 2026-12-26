import { searchResponse } from "../e2e/searchResponse";
import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("full ingest finds a clock and a tone together without a transcript match", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "joint-index-"));
  const root = path.resolve("../..");
  const file = path.join(dir, "clock.mp4");
  try {
    execFileSync(
      path.join(root, ".local/people/Scripts/python.exe"),
      ["-m", "tools.fixture_clock", path.join(dir, "a.png")],
      { cwd: root },
    );
    execFileSync("ffmpeg", [
      "-nostdin",
      "-v",
      "error",
      "-loop",
      "1",
      "-i",
      path.join(dir, "a.png"),
      "-f",
      "lavfi",
      "-i",
      "sine=frequency=750:duration=7",
      "-t",
      "7",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-ar",
      "16000",
      "-ac",
      "1",
      "-c:a",
      "aac",
      file,
    ]);
    const words = path.join(dir, "clock.srt");
    writeFileSync(
      words,
      "1\n00:00:01,000 --> 00:00:04,000\nUnrelated caption\n\n",
    );
    await page.goto("/ingest");
    await page.getByLabel("Media file").setInputFiles(file);
    await page.getByLabel("Subtitle file").setInputFiles(words);
    await page.getByRole("button", { name: "Start upload" }).click();
    await expect(page.getByText("6 of 6 selected")).toBeVisible();
    await page.setViewportSize({ width: 390, height: 844 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(390);
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.screenshot({
      path: "../../.local/screens/full-ingest.png",
      fullPage: true,
    });
    const reviewed = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Approve and index" }).click();
    const response = await reviewed;
    const api = response.url().split("/videos/")[0];
    const { video_id: video, analyses, missing_stream } = await response.json();
    expect(analyses.sort()).toEqual([
      "face",
      "object",
      "ocr",
      "scene",
      "sound",
      "voice",
    ]);
    expect(missing_stream).toEqual([]);
    await expect(page.getByText(/After the core index is ready/)).toBeVisible({
      timeout: 30000,
    });
    await expect(page.locator(".work-stage.running").first()).toBeVisible({
      timeout: 120000,
    });
    await expect(page.locator(".work-stage")).toHaveCount(6);
    await page.screenshot({
      path: "../../.local/screens/parallel-indexing.png",
      fullPage: true,
    });
    await expect(page.getByText(/6 of 6 analyses complete/)).toBeVisible({
      timeout: 180000,
    });
    await page.screenshot({
      path: "../../.local/screens/full-jobs.png",
      fullPage: true,
    });
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    const counts = await (
      await page.request.get(api + "/stats?video_id=" + video)
    ).json();
    for (const key of ["sound", "object", "scene", "frames", "cues"])
      expect(counts[key], key).toBeGreaterThan(0);
    const graph = await (
      await page.request.get(api + "/graph/evidence?video_id=" + video)
    ).json();
    const timeline = await (
      await page.request.get(api + "/videos/" + video + "/timeline")
    ).json();
    for (const k of ["object", "sound"]) {
      expect(
        graph.items.some((row: { channel?: string }) => row.channel === k),
      ).toBeTruthy();
      expect(
        timeline.items.some((row: { kind: string }) => row.kind === k),
      ).toBeTruthy();
    }
    const lookup = async (query: string) => {
      const r = await page.request.post(api + "/search", {
        data: { query, filters: { video_ids: [video] } },
        headers: { "X-CSRF": csrf },
        timeout: 90000,
      });
      expect(r.status()).toBe(200);
      return r.json();
    };
    expect((await lookup("sounds with sine wave")).tracks.items[0].kind).toBe(
      "sound",
    );
    const intervals = (await lookup('count sound "Sine wave"')).measure;
    expect(intervals.count).toBeGreaterThan(0);
    expect(intervals.total_ms).toBeGreaterThan(0);
    expect(intervals.clips[0].video_id).toBe(video);
    const clocks = (await lookup("detected objects with clock")).tracks.items;
    expect(clocks[0].kind).toBe("object");
    expect(clocks[0].box.xyxy).toHaveLength(4);
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await page.getByLabel("Recording", { exact: true }).selectOption(video);
    const search = page.getByRole("searchbox", { name: "Search subtitles" });
    await search.fill("clock sine wave");
    const results = page.waitForResponse((r) => r.url().endsWith("/search"), {
      timeout: 90000,
    });
    await search.press("Enter");
    const result = await searchResponse(await results);
    const activity = page.getByRole("region", { name: "Search activity" });
    const toggle = activity.getByRole("button", { name: /Search activity/ });
    await expect(toggle).toContainText("frames compared");
    await toggle.click();
    const history = activity.getByRole("list");
    for (const name of [
      "Checking sounds",
      "Checking objects",
      "Preparing visual search",
      "Combining evidence",
      "Reranking matches",
    ]) {
      await expect(history).toContainText(name);
    }
    await toggle.click();
    expect(result.items).toHaveLength(0);
    const best = result.retrieval.items[0];
    expect(best.matches).toMatchObject({
      object: { text: "clock" },
      sound: { text: "Sine wave" },
      frame: { rank: expect.any(Number) },
    });
    expect(best.explanation.reason).toBe("event_alignment");
    const match = page.locator(".signal-labels").first();
    await expect(match).toContainText("Detected object · clock");
    await expect(match).toContainText("Sound · Sine wave");
    await match.scrollIntoViewIfNeeded();
    const first = page.locator("section.card:has(.signal-labels)").first();
    await expect(first.locator("canvas")).toHaveAttribute(
      "data-ready",
      "true",
      { timeout: 15000 },
    );
    await first.getByText("Why this ranked").click();
    await expect(first).toContainText("YOLOX object");
    await expect(first).toContainText("Zipformer sound");
    await first.getByRole("button", { name: /Play clip/ }).click();
    const player = page
      .getByRole("dialog", { name: "Clip preview" })
      .locator("video");
    await expect(player).toHaveJSProperty("paused", false);
    await page.getByRole("button", { name: "Close clip" }).click();
    await page.screenshot({
      path: "../../.local/screens/full-fusion.png",
      fullPage: true,
    });
    const removed = await page.request.delete(api + "/videos/" + video, {
      headers: { "X-CSRF": csrf },
    });
    expect(removed.ok()).toBeTruthy();
    expect((await lookup("sounds")).tracks.items).toHaveLength(0);
    expect((await lookup("detected objects")).tracks.items).toHaveLength(0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
