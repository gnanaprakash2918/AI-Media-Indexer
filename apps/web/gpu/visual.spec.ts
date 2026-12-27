import { searchResponse } from "../e2e/searchResponse";
import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("silent upload retrieves blue at four seconds without text or audio", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "silent-index-"));
  try {
    const file = path.join(dir, "observation.mp4");
    execFileSync("ffmpeg", [
      "-v",
      "error",
      "-f",
      "lavfi",
      "-i",
      "color=red:s=320x180:d=4:r=25",
      "-f",
      "lavfi",
      "-i",
      "color=blue:s=320x180:d=4:r=25",
      "-filter_complex",
      "[0:v][1:v]concat=n=2:v=1:a=0",
      "-an",
      "-c:v",
      "libx264",
      file,
    ]);
    await page.goto("/ingest");
    await page.getByLabel("Media file").setInputFiles(file);
    await page.getByRole("button", { name: "Start upload" }).click();
    const approved = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Approve and index" }).click();
    const {
      video_id: id,
      analyses,
      missing_stream,
    } = await (await approved).json();
    expect(analyses.sort()).toEqual(["face", "object", "ocr", "scene"]);
    expect(missing_stream.sort()).toEqual(["sound", "voice"]);
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    const api =
      "/api/v1/libraries/" +
      (await page.getByLabel("Library", { exact: true }).inputValue());
    const info = await (
      await page.request.get(api + "/videos/" + id + "/playback")
    ).json();
    expect(info).toMatchObject({
      cue_count: 0,
      embedded_cues: 0,
      frame_count: 8,
    });
    const outline = await (
      await page.request.get(api + "/videos/" + id + "/hierarchy")
    ).json();
    expect(
      outline.events.flatMap((item: { keyframes: number[] }) => item.keyframes),
    ).toContain(4000);
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    // A silent source has zero matching subtitle intervals in any language.
    for (const query of ["a solid blue screen", '"a solid blue screen"']) {
      const filtered = await page.request.post(api + "/search", {
        headers: { "X-CSRF": csrf },
        data: { query, filters: { language: "ta", video_ids: [id] } },
        timeout: 90000,
      });
      expect(filtered.status()).toBe(200);
      expect(await filtered.json()).toMatchObject({
        items: [],
        citations: [],
        retrieval: {
          visual: {
            frame_count: 8,
            video_count: 1,
            unindexed_video_count: 0,
            items: expect.arrayContaining([
              expect.objectContaining({
                video_id: id,
                start_ms: 4000,
                match_end_ms: 4000,
              }),
            ]),
          },
        },
      });
    }
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await expect(page.locator(".index-summary")).toContainText(
      "indexed video frames",
    );
    await page
      .getByRole("textbox", { name: /Search subtitles/ })
      .fill("a solid blue screen");
    const combined = page.waitForResponse((r) => r.url().endsWith("/search"), {
      timeout: 90000,
    });
    await page.getByRole("button", { name: "Find moments" }).click();
    const result = await searchResponse(await combined);
    expect(
      result.items.some((hit: { video_id: string }) => hit.video_id === id),
    ).toBe(false);
    expect(
      result.retrieval.items.find(
        (hit: { video_id: string }) => hit.video_id === id,
      ).matches.frame.at,
    ).toBe(4000);
    expect(
      result.retrieval.visual.items.find(
        (v: { video_id: string }) => v.video_id === id,
      ).start_ms,
    ).toBe(4000);
    const clip = page
      .getByRole("region", { name: "Visual matches" })
      .locator('a[href*="' + id + '"]')
      .first();
    await expect(clip).toContainText("00:00:04.000");
    await clip.scrollIntoViewIfNeeded();
    await expect(clip.locator("canvas")).toHaveAttribute("data-ready", "true", {
      timeout: 12000,
    });
    const pixel = await clip
      .locator("canvas")
      .evaluate((c: HTMLCanvasElement) =>
        Array.from(c.getContext("2d")!.getImageData(180, 100, 1, 1).data),
      );
    expect(pixel[2]).toBeGreaterThan(230);
    expect(pixel[0]).toBeLessThan(20);
    await expect(
      page.locator(".frame-strip canvas[data-ready=true]").nth(1),
    ).toBeVisible();
    await page.screenshot({
      path: "../../.local/screens/silent-frame-search.png",
    });
    await page.getByRole("button", { name: "Sequence", exact: true }).click();
    await page.getByLabel("Recording", { exact: true }).selectOption(id);
    const first = page.getByLabel("First description"),
      then = page.getByLabel("Then description");
    await first.fill("a solid red screen");
    await then.fill("a solid blue screen");
    const find = page.getByRole("button", { name: "Find sequences" });
    await find.click();
    const pairs = page.getByRole("region", { name: "Sequence matches" });
    await expect(pairs).toContainText("00:00:04.000", { timeout: 60000 });
    await pairs
      .getByRole("button", { name: /Play clip/ })
      .first()
      .click();
    const preview = page.getByRole("dialog", { name: "Clip preview" });
    const slider = preview.getByRole("slider", { name: "Clip position" });
    // A frame used in a sequence occupies a single millisecond of the index.
    await expect(slider).toHaveAttribute("max", "6001");
    await preview.getByRole("button", { name: "Close clip" }).click();
    await first.fill("a solid blue screen");
    await then.fill("a solid red screen");
    await find.click();
    await expect(pairs).toContainText("No ordered matches", { timeout: 60000 });
    await page
      .getByRole("button", { name: "Video frames", exact: true })
      .click();
    await page.getByRole("button", { name: "Search frames" }).click();
    const target = page
      .locator(
        `article a[aria-haspopup="dialog"][href*="/video/${id}/review?at="]`,
      )
      .first();
    await expect(target).toContainText("00:00:04.000", { timeout: 60000 });
    await target.click();
    await expect(slider).toHaveAttribute("min", "2000");
    await expect(slider).toHaveAttribute("max", "6000");
    await expect(preview.getByText("Matched frame")).toBeVisible();
    await page
      .getByRole("dialog", { name: "Clip preview" })
      .getByRole("link", { name: "Open recording" })
      .click();
    await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
    await page
      .getByRole("button", { name: "Seek to indexed frame 00:00:01.000" })
      .click();
    await expect(page.locator("video")).toHaveJSProperty("currentTime", 1);
    const toggle = page.getByRole("button", { name: "Chapters and events" });
    await toggle.click();
    await page
      .getByRole("button", {
        name: "Seek to representative frame 00:00:04.000",
      })
      .click();
    await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
    await toggle.click();

    const reindex = page.waitForRequest(
      (r) => r.url().endsWith("/reindex") && r.method() === "POST",
    );
    await page.getByRole("button", { name: "Rebuild video frames" }).click();
    expect((await reindex).postDataJSON()).toMatchObject({
      frames_only: true,
      embeddings_only: false,
    });
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    await expect(
      page.getByText("Video index · 8 frames", { exact: false }),
    ).toBeVisible();
    expect(
      await (
        await page.request.get(api + "/videos/" + id + "/playback")
      ).json(),
    ).toMatchObject({ frame_count: 8, cue_count: 0 });
    const ask = async (question: string) => {
      const response = await page.request.post(api + "/agent/query", {
        headers: { "X-CSRF": csrf },
        data: { question, scope: "visual", video_id: id },
        timeout: 175000,
      });
      expect(response.status()).toBe(200);
      return response.json();
    };
    const blue = await ask("Find the blue screen");
    expect(blue).toMatchObject({
      state: "grounded",
      answer: { kind: "visual", text: expect.stringMatching(/blue/i) },
    });
    expect(blue.items[blue.answer.citation - 1]).toMatchObject({
      video_id: id,
      channel: "frame",
      frame_ms: 4000,
    });
    const absent = await ask("Find a green bicycle");
    expect(absent.answer).toBeNull();
    expect(absent.items.length).toBeGreaterThan(0);
    for (const item of absent.items) {
      expect(item.explanation).toMatchObject({
        reason: "declined",
        confidence: 0,
        metric: "fusion",
      });
    }
    expect(absent.limitations).not.toContain("verifier");
    expect(
      absent.steps.filter((s: { tool: string }) => s.tool === "correct"),
    ).toHaveLength(1);
    expect(
      absent.items.every((h: { channel: string }) => h.channel === "frame"),
    ).toBe(true);
    expect(
      (
        await page.request.delete(api + "/videos/" + id, {
          headers: { "X-CSRF": csrf },
        })
      ).status(),
    ).toBe(204);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
