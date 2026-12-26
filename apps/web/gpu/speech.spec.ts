import { searchResponse } from "../e2e/searchResponse";
import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("upload video alone, transcribe speech on CUDA, search and play audio", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "indexer-speech-"));
  try {
    execFileSync(
      "powershell.exe",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `
 Add-Type -AssemblyName System.Speech
 $voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
 $voice.SetOutputToWaveFile((Join-Path $PWD 'sample.wav'))
 $voice.Speak('The blue lantern is on the table. The train leaves at noon.')
 $voice.Dispose()`,
      ],
      { cwd: dir },
    );
    execFileSync(
      "ffmpeg",
      [
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=green:size=640x360:rate=25:duration=6",
        "-i",
        "sample.wav",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "spoken.mp4",
      ],
      { cwd: dir },
    );
    await page.goto("/ingest");
    await expect(
      page.getByRole("button", { name: "Choose recording" }),
    ).toBeEnabled();
    await page
      .getByLabel("Media file")
      .setInputFiles(path.join(dir, "spoken.mp4"));
    await page.getByRole("button", { name: "Start upload" }).click();
    const done = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await page.getByRole("button", { name: "Approve and index" }).click();
    const approved = await done;
    expect(approved.status()).toBe(202);
    const video = (await approved.json()).video_id;
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await page
      .getByRole("searchbox", { name: "Search subtitles" })
      .fill("train");
    const semantic = page.waitForResponse((r) => r.url().endsWith("/search"), {
      timeout: 90000,
    });
    await page.getByRole("button", { name: "Find moments" }).click();
    const related = await semantic;
    expect(related.status()).toBe(200);
    const scenes = (await searchResponse(related)).retrieval;
    expect(scenes.missing).toEqual([]);
    const scene = scenes.items.find(
      (item: { video_id: string }) => item.video_id === video,
    );
    expect(scene.matches.frame).toBeTruthy();
    expect(scene.matches.keyword).toBeTruthy();
    expect(scene.matches.transcript).toBeTruthy();
    expect(scene.explanation.rerank).toMatchObject({
      method: "minilm",
      logit: expect.any(Number),
    });
    const ranking = page
      .locator("details.evidence-score")
      .filter({ hasText: "Why this ranked" })
      .first();
    await ranking.locator("summary").click();
    await expect(ranking.getByText(/Second pass · candidate/)).toBeVisible();
    await page.getByRole("button", { name: "Scene + speech" }).click();
    await page.getByLabel("Recording", { exact: true }).selectOption(video);
    await page.getByLabel("Scene description").fill("a green screen");
    await page.getByLabel("Spoken words").fill("train");
    const combined = page.waitForResponse((r) => r.url().endsWith("/search"));
    await page.getByRole("button", { name: "Find moments" }).click();
    const joined = await searchResponse(await combined);
    expect(joined.retrieval.constrained).toBe(true);
    expect(joined.items.length).toBeGreaterThan(0);
    for (const row of joined.retrieval.items) {
      expect(row.video_id).toBe(video);
      expect(row.matches.frame.at).toBeGreaterThanOrEqual(row.start_ms);
      expect(row.matches.frame.at).toBeLessThan(row.end_ms);
      expect(row.excerpt.toLowerCase()).toContain("train");
    }
    await expect(page.getByText("Frame inside caption").first()).toBeVisible();
    await page.getByText("Why this ranked").first().click();
    await expect(page.getByText(/SigLIP 2 · .*#/).first()).toBeVisible();
    // The recording shelf also links to the untimed review page.
    const timedResult = page.locator(
      `a[aria-haspopup="dialog"][href*="/video/${video}/review?at="]`,
    );
    await timedResult.first().click();
    await page
      .getByRole("dialog", { name: "Clip preview" })
      .getByRole("link", { name: "Open recording" })
      .click();
    await expect(page.locator("video")).toHaveJSProperty("videoWidth", 640);
    await page.locator("video").evaluate(async (v: HTMLVideoElement) => {
      v.muted = true;
      await v.play();
    });
    await expect
      .poll(() =>
        page
          .locator("video")
          .evaluate((v) =>
            Number(Reflect.get(v, "webkitAudioDecodedByteCount")),
          ),
      )
      .toBeGreaterThan(0);
    await expect(page.getByText(/SigLIP 2 · 6 indexed frames/)).toBeVisible();
    await expect(
      page.getByText(/BGE-M3 · [1-9]\d* of [1-9]\d* transcript cues indexed/),
    ).toBeVisible();
    await page.getByRole("button", { name: "Rebuild search index" }).click();
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    await expect(page.getByText("Rebuild search index").first()).toBeVisible();
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await page.getByRole("button", { name: "Video frames" }).click();
    await page.getByLabel("Describe a scene").fill("a plain green screen");
    await page.getByRole("button", { name: "Search frames" }).click();
    await expect(timedResult.first()).toBeVisible({ timeout: 60000 });
    const api =
      "/api/v1/libraries/" +
      (await page.getByLabel("Library", { exact: true }).inputValue());
    const session = await (await page.request.get("/api/v1/session")).json();
    const headers = { "X-CSRF": session.csrf };
    const query = { headers, data: { query: "a green screen" } };
    const compare = await page.request.post(
      api + "/videos/" + video + "/similar",
      { headers, data: { ...query.data, channel: "image" } },
    );
    expect((await compare.json()).indexed).toBe(true);
    expect(
      (
        await page.request.delete(api + "/videos/" + video, { headers })
      ).status(),
    ).toBe(204);
    const result = await page.request.post(api + "/search/frames", query);
    expect(JSON.stringify(await result.json())).not.toContain(video);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
