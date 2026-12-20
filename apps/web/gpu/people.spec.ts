import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("locate separate face appearances and returning voices, play clips, remove recording", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "indexer-people-"));
  try {
    execFileSync(
      "powershell.exe",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `
      Add-Type -AssemblyName System.Speech
      foreach ($i in 1,2,3) {
        $voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voice.SelectVoice(@("Microsoft Hazel Desktop","Microsoft Zira Desktop")[$i%2])
        $voice.SetOutputToWaveFile((Join-Path $PWD "$i.wav"))
        $voice.Speak(@("Can you meet me at the railway station at noon tomorrow?","Yes I can meet you at the station tomorrow. I will bring your luggage.","Thank you for your help. I really appreciate it.")[$i-1])
        $voice.Dispose()
      }`,
      ],
      { cwd: dir },
    );
    execFileSync(
      "ffmpeg",
      [
        "-nostdin",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        "24",
        "-i",
        path.resolve("gpu/avatar.png"),
        "-i",
        "1.wav",
        "-i",
        "2.wav",
        "-i",
        "3.wav",
        "-filter_complex",
        "[1]apad=pad_dur=1[a];[2]apad=pad_dur=1[b];[a][b][3:a]concat=n=3:v=0:a=1",
        "-vf",
        "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,2,3.99)+gte(t,6)'",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-t",
        "16",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "station.mp4",
      ],
      { cwd: dir },
    );
    writeFileSync(
      path.join(dir, "words.srt"),
      "1\n00:00:00,000 --> 00:00:02,000\nrailway\n\n",
    );
    await page.goto("/ingest");
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    await expect(button("Choose recording")).toBeEnabled();
    await page
      .getByLabel("Media file")
      .setInputFiles(path.join(dir, "station.mp4"));
    await page
      .getByLabel("Subtitle file")
      .setInputFiles(path.join(dir, "words.srt"));
    await button("Start upload").click();
    const approved = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await button("Approve and index").click();
    const response = await approved;
    const api = response.url().split("/videos/")[0];
    const video = (await response.json()).video_id;
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 100000,
    });
    await expect(page.getByText(/6 of 6 analyses complete/)).toBeVisible({
      timeout: 150000,
    });
    await page
      .getByRole("link", { name: "Faces & voices", exact: true })
      .click();
    const clips = page.locator(".track-result");
    await expect(clips).toHaveCount(2, { timeout: 45000 });
    await expect(clips.nth(1)).toContainText("00:00:04.000");
    await clips.first().scrollIntoViewIfNeeded();
    await expect(clips.first().locator("canvas")).toHaveAttribute(
      "data-ready",
      "true",
    );
    await clips.last().scrollIntoViewIfNeeded();
    await expect(clips.last().locator("canvas")).toHaveAttribute(
      "data-ready",
      "true",
    );
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: "../../.local/screens/face-clips.png",
      fullPage: true,
    });
    await button("Voices").click();
    await expect(clips).toHaveCount(5, { timeout: 45000 });
    await expect(page.getByRole("button", { name: /Voice 2/ })).toBeVisible();
    await page.getByRole("button", { name: /Voice 1/ }).click();
    await expect(clips).toHaveCount(3);
    await expect(clips.last()).toContainText("00:00:13.");
    await clips.last().scrollIntoViewIfNeeded();
    await expect(clips.last().locator("canvas")).toHaveAttribute(
      "data-ready",
      "true",
    );
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: "../../.local/screens/voice-clips.png",
      fullPage: true,
    });
    await page.getByLabel("Filter clips by caption").fill("railway");
    await button("Filter").click();
    await expect(clips).toHaveCount(1);
    await clips
      .first()
      .getByRole("button", { name: /Play clip/ })
      .click();
    const dialog = page.getByRole("dialog", { name: "Clip preview" });
    await expect(dialog.locator("video")).toHaveJSProperty("paused", false);
    await button("Close clip").click();
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(clips.first()).toBeVisible();
    const identity = clips.first().locator(".track-identity");
    await identity.locator("summary").click();
    await expect(identity).toContainText("Voice ID 1");
    const voiceID = await identity.locator("code").first().innerText();
    await page.evaluate(() =>
      Object.defineProperty(navigator, "clipboard", {
        configurable: true,
        value: {
          writeText: async (value: string) => {
            document.body.dataset.copied = value;
          },
        },
      }),
    );
    await identity.getByRole("button", { name: "Copy ID" }).click();
    expect(await page.evaluate(() => document.body.dataset.copied)).toBe(
      voiceID,
    );
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
    await page.setViewportSize({ width: 1280, height: 720 });
    await identity
      .getByRole("button", { name: "Find clips", exact: true })
      .click();
    const box = page.getByRole("searchbox", { name: "Search subtitles" });
    await expect(box).toHaveValue("Voice ID " + voiceID);
    await expect(page.getByLabel("Recording", { exact: true })).toHaveValue(
      video,
    );
    await expect(clips).toHaveCount(3);
    expect(page.url()).not.toContain(voiceID);
    await box.fill("Speaker 2");
    await button("Find moments").click();
    await expect(clips).toHaveCount(2);
    await expect(clips.first()).toContainText("Voice 2");
    await box.fill('"railway"');
    const compared = page.waitForResponse(
      (r) => r.url().endsWith("/search") && r.request().method() === "POST",
      { timeout: 90000 },
    );
    await button("Find moments").click();
    const matches = await (await compared).json();
    expect(matches.retrieval.visual.frame_count).toBeGreaterThan(0);
    expect(
      matches.items.some((h: { video_id: string }) => h.video_id === video),
    ).toBe(true);
    const nearby = page.getByRole("region", { name: "Overlapping tracks" });
    await expect(nearby.locator(".track-result")).toHaveCount(2);
    await expect(nearby).toContainText("Voice 1");
    await expect(nearby).toContainText("Face 1");
    await expect(nearby).not.toContainText("Voice 2");
    await button("Transcript").click();
    await button("Find moments").click();
    await expect(page.locator(".match-card").first()).toBeVisible();
    await expect(nearby).toHaveCount(0);
    await page.setViewportSize({ width: 1280, height: 830 });
    await page.getByRole("link", { name: "Graph", exact: true }).click();
    await page.getByLabel("Graph recording").selectOption(video);
    const network = page.getByRole("group", { name: "Context network" });
    await expect(
      network.getByRole("button", { name: /Face track Face 1/ }),
    ).toBeVisible();
    await expect(
      network.getByRole("button", { name: /Voice track Voice 1/ }),
    ).toBeVisible();
    await expect(
      network.getByRole("button", { name: /Frame First indexed frame/ }),
    ).toBeVisible();
    await expect(network.locator(".wire.overlaps").first()).toBeAttached();
    await network
      .getByRole("button", { name: /Voice track Voice 1/ })
      .press("Enter");
    await expect(
      page
        .getByLabel("Selected context")
        .getByRole("heading", { name: "Voice 1" }),
    ).toBeVisible();
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    await page
      .getByRole("link", { name: "Faces & voices", exact: true })
      .click();
    await expect(clips).toHaveCount(2);
    const groupName = page.getByLabel("Group name", { exact: true });
    await clips
      .first()
      .getByRole("button", { name: "Find similar faces" })
      .click();
    const suggestions = page.getByRole("region", { name: "Similar tracks" });
    await suggestions
      .getByRole("checkbox", { name: "Face 2" })
      .check({ timeout: 18000 });
    await button("Close suggestions").click();
    await button("Suggest face groups").click();
    await expect(suggestions).toContainText("Group 1 of 1", { timeout: 18000 });
    await suggestions.getByRole("checkbox", { name: "Face 2" }).check();
    await button("Group selected tracks").click();
    await groupName.fill("Atlas");
    await button("Group & save").click();
    await expect(clips.locator("b")).toHaveText(["Atlas", "Atlas"]);
    await button("Close suggestions").click();
    const lookup = async (query: string) =>
      await (
        await page.request.post(api + "/search", {
          headers: { "X-CSRF": csrf },
          data: { query, filters: { video_ids: [video] } },
        })
      ).json();
    const atlas = (await lookup("face named atlas")).tracks.items;
    expect(atlas).toHaveLength(2);
    expect(atlas[0].group_id).toEqual(atlas[1].group_id);
    expect((await lookup("Face 2")).tracks.items).toHaveLength(1);
    const faceID = atlas.find(
      (item: { original: string }) => item.original === "Face 1",
    ).id;
    const face = (await lookup("face ID " + faceID)).tracks.items;
    expect(face).toHaveLength(1);
    expect(face[0]).toMatchObject({
      id: faceID,
      original: "Face 1",
      label: "Atlas",
    });
    expect((await lookup(faceID)).tracks.items).toHaveLength(1);
    expect((await lookup("Voice ID " + faceID)).tracks.items).toEqual([]);
    expect(
      (await lookup("Face group ID " + atlas[0].group_id)).tracks.items,
    ).toHaveLength(2);
    const wrongVideo = await page.request.post(api + "/search", {
      headers: { "X-CSRF": csrf },
      data: { query: faceID, filters: { video_ids: [crypto.randomUUID()] } },
    });
    expect((await wrongVideo.json()).tracks.items).toEqual([]);
    const ask = async (question: string) => {
      const response = await page.request.post(api + "/agent/query", {
        headers: { "X-CSRF": csrf },
        data: { question, video_id: video },
      });
      expect(response.status()).toBe(200);
      return response.json();
    };
    const answer = await ask(faceID);
    expect(answer.strategy).toBe("track");
    expect(answer.items).toHaveLength(1);
    expect(answer.items[0]).toMatchObject({
      channel: "face",
      track_id: faceID,
      original: "Face 1",
      label: "Atlas",
      explanation: { reason: "track_id" },
    });
    expect(
      (await ask("face group ID " + atlas[0].group_id)).items,
    ).toHaveLength(2);
    await clips.first().getByRole("button", { name: "Edit group" }).click();
    await page.getByText("Review original tracks").click();
    await button("Detach Face 2").click();
    await expect(clips.locator("b")).toHaveText(["Atlas", "Face 2"]);
    await button("Voices").click();
    await page.getByRole("button", { name: /Voice 1/ }).click();
    await clips.first().getByRole("button", { name: "Name voice" }).click();
    await groupName.fill("River");
    await button("Save name").click();
    await expect(clips.locator("b")).toHaveText(["River", "River", "River"]);
    const comparison = page.waitForResponse((r) =>
      r.url().endsWith("/voice/similar"),
    );
    await clips
      .first()
      .getByRole("button", { name: "Find similar voices" })
      .click();
    expect((await comparison).status()).toBe(200);
    await button("Close suggestions").click();
    const groupedVoices = page.waitForResponse((r) =>
      r.url().endsWith("/voice/similar"),
    );
    await button("Suggest voice groups").click();
    expect((await groupedVoices).status()).toBe(200);
    await button("Close suggestions").click();
    const river = await lookup("voice named River");
    expect(river.tracks.items).toHaveLength(3);
    expect((await lookup(voiceID)).tracks.items).toHaveLength(3);
    expect((await ask("voice ID " + voiceID)).items).toHaveLength(3);
    expect(
      (await lookup("voice id " + voiceID + " with railway")).tracks.items,
    ).toHaveLength(1);
    const joint =
      "fetch me the segment where River is speaking about railway and Atlas wearing a blue shirt appears in a cartoon";
    const combined = await lookup(joint);
    expect(combined.retrieval.joint).toMatchObject({
      voice: "River",
      face: "Atlas",
      topic: "railway",
    });
    expect(combined.retrieval.items).toHaveLength(1);
    expect(combined.retrieval.items[0]).toMatchObject({
      video_id: video,
      excerpt: "railway",
      matches: { voice: { text: "River" }, face: { text: "Atlas" } },
      explanation: { reason: "compound", confidence: 1 },
    });
    expect(combined.retrieval.items[0].frame_ms).toBeLessThan(2000);
    expect(
      (await lookup(joint.replace("River", "Atlas"))).retrieval.items,
    ).toEqual([]);
    expect(
      (await lookup(joint.replace("railway", "football"))).retrieval.items,
    ).toEqual([]);
    expect(
      (await lookup(joint.replace("Atlas", "Face 2"))).retrieval.items,
    ).toEqual([]);
    const jointIds = joint
      .replace("River", "voice ID " + voiceID)
      .replace("Atlas", "face ID " + faceID);
    expect((await lookup(jointIds)).retrieval.items[0].id).toBe(
      combined.retrieval.items[0].id,
    );
    const checked = await ask(joint);
    expect(checked.strategy).toBe("compound");
    expect(checked.items[0].frame_ms).toBe(
      combined.retrieval.items[0].frame_ms,
    );
    expect(checked.answer).toBeNull();
    // The avatar is stationary. Even a strong blue-shirt match cannot verify a jump.
    const moving = await ask(joint.replace("appears", "jumps"));
    expect(moving.strategy).toBe("compound");
    expect(moving.answer).toBeNull();
    expect(moving.limitations).not.toContain("verifier");
    expect(moving.steps).toContainEqual({
      tool: "verify",
      result: "insufficient",
      count: 1,
    });
    expect(moving.items[0].explanation).toMatchObject({
      reason: "declined",
      confidence: 0,
    });
    const orderedIds = await page.request.post(api + "/search/sequence", {
      headers: { "X-CSRF": csrf },
      data: {
        video_id: video,
        first: { channel: "face", query: faceID },
        then: { channel: "voice", query: "Voice ID " + voiceID },
      },
    });
    expect((await orderedIds.json()).items[0]).toMatchObject({
      first: { label: "Atlas" },
      then: { label: "River" },
    });
    const ordered = await page.request.post(api + "/search/sequence", {
      headers: { "X-CSRF": csrf },
      data: {
        video_id: video,
        first: { channel: "face", query: "Atlas" },
        then: { channel: "voice", query: "River" },
      },
    });
    expect(ordered.status()).toBe(200);
    expect((await ordered.json()).items[0]).toMatchObject({
      first: { label: "Atlas" },
      then: { label: "River" },
    });
    expect((await lookup("face named face")).tracks.items).toHaveLength(0);
    const edit = api + "/videos/" + video + "/tracks/voice/labels";
    const headers = { "X-CSRF": csrf, "Idempotency-Key": crypto.randomUUID() };
    const data = {
      members: [{ id: river.tracks.items[0].id, revision: 0 }],
      label: "Stale",
    };
    expect((await page.request.post(edit, { headers, data })).status()).toBe(
      409,
    );
    data.members[0].revision = 1;
    expect((await page.request.post(edit, { headers, data })).status()).toBe(
      200,
    );
    expect((await page.request.post(edit, { headers, data })).status()).toBe(
      200,
    );
    expect(
      (
        await page.request.post(edit, {
          headers,
          data: { ...data, label: "Change" },
        })
      ).status(),
    ).toBe(409);
    data.members[0].id = atlas[0].id;
    expect((await page.request.post(edit, { headers, data })).status()).toBe(
      404,
    );
    await page.getByRole("link", { name: "Search", exact: true }).click();
    await button("All media").click();
    // River was renamed above. A cached alias must no longer return the clip.
    expect((await lookup(joint)).retrieval.items).toEqual([]);
    await page.getByLabel("Recording", { exact: true }).selectOption(video);
    await box.fill(joint.replace("River", "Stale"));
    await button("Find moments").click();
    await expect(
      page.getByRole("region", { name: "Shared moment" }),
    ).toContainText("Face · Atlas", { timeout: 30000 });
    await expect(
      page.getByRole("heading", { name: "Shared moments" }),
    ).toBeVisible({ timeout: 30000 });
    await box.fill("Atlas");
    await button("Find moments").click();
    await expect(
      page
        .getByRole("region", { name: "Named tracks" })
        .locator(".track-result"),
    ).toHaveCount(1, { timeout: 45000 });
    await page
      .getByRole("region", { name: "Named tracks" })
      .getByRole("link", { name: "Track this face" })
      .click();
    await expect(page.getByLabel("Track name")).toHaveValue("Atlas");
    await expect(page.locator(".selection-rect")).toBeVisible();
    await expect(button("Track & mask")).toBeDisabled();
    await button("Clear").click();
    await button("Select a face").click();
    await button("Select Atlas").click();
    await expect(page.locator(".selection-rect")).toBeVisible();
    await page.getByLabel("Length").selectOption("250");
    await page.getByRole("checkbox", { name: /approve local masking/ }).check();
    const start = page.waitForResponse(
      (r) => r.url().endsWith("/masks") && r.request().method() === "POST",
    );
    await button("Track & mask").click();
    const maskResponse = await start;
    expect(maskResponse.status()).toBe(202);
    const prompt = maskResponse.request().postDataJSON();
    expect(prompt.detection_id).toBeTruthy();
    expect(prompt.box).toEqual(atlas[0].box.xyxy);
    expect(
      (
        await page.request.post(api + "/videos/" + video + "/masks", {
          headers: { "X-CSRF": csrf, "Idempotency-Key": crypto.randomUUID() },
          data: { ...prompt, at_ms: prompt.at_ms + 1 },
        })
      ).status(),
    ).toBe(409);
    await expect(page.getByTestId("tracked-pixels")).toBeVisible({
      timeout: 150000,
    });
    expect((await lookup("object named Atlas")).tracks.items).toHaveLength(1);
    const root = page.url().split("/tracking")[0];
    await page.goto(root + "/video/" + video + "/review?at=0");
    await button("Show tracks").click();
    const visible = page.getByRole("region", { name: "Recording tracks" });
    await expect(
      visible.getByRole("link", { name: "Mask · Atlas" }),
    ).toBeVisible();
    await expect(page.locator(".face-overlay rect")).toHaveCount(1);
    await expect(page.locator(".cue-voices").first()).toContainText("Stale");
    await visible.getByRole("button", { name: /Highlight Atlas/ }).click();
    await expect(page.getByTestId("player-mask")).toBeVisible();
    await expect(page.getByTestId("player-mask")).toHaveAttribute(
      "href",
      /^data:image\/png;base64,/,
    );
    await button("Next frame").click();
    await expect(page.getByTestId("player-mask")).toBeVisible();
    await button("Previous frame").click();
    await expect(
      visible.getByRole("link", { name: "Track Atlas" }),
    ).toBeVisible();
    await page.locator(".face-overlay rect").click();
    await expect(page.getByLabel("Track name")).toHaveValue("Atlas");
    await expect(page.locator(".selection-rect")).toBeVisible();
    const stats = api + "/stats?video_id=" + video;
    const counts = await (await page.request.get(stats)).json();
    for (const key of ["mask", "face", "detections", "voice"])
      expect(counts[key]).toBeGreaterThan(0);
    await page.goto(root + "/people?source=" + video);
    await clips
      .filter({ hasText: "Atlas" })
      .first()
      .getByRole("button", { name: "Edit group" })
      .click();
    await button("Remove indexed group").click();
    await button("Keep group").click();
    expect((await lookup("face named Atlas")).tracks.items).toHaveLength(1);
    await button("Remove indexed group").click();
    const removing = page.waitForResponse((r) =>
      r.url().endsWith("/face/remove"),
    );
    await button("Confirm removal").click();
    expect((await removing).status()).toBe(204);
    await expect(clips.locator("b")).toHaveText(["Face 2"]);
    expect((await lookup("face named Atlas")).tracks.items).toHaveLength(0);
    expect((await lookup(faceID)).tracks.items).toEqual([]);
    expect((await ask(faceID)).items).toEqual([]);
    expect((await lookup("object named Atlas")).tracks.items).toHaveLength(1);
    expect((await lookup("voice named Stale")).tracks.items).toHaveLength(3);
    await button("Voices").click();
    await clips
      .filter({ hasText: "Stale" })
      .first()
      .getByRole("button", { name: "Edit group" })
      .click();
    await button("Remove indexed group").click();
    const removedVoice = page.waitForResponse((r) =>
      r.url().endsWith("/voice/remove"),
    );
    await button("Confirm removal").click();
    expect((await removedVoice).status()).toBe(204);
    expect((await lookup("voice named Stale")).tracks.items).toHaveLength(0);
    expect((await lookup(voiceID)).tracks.items).toEqual([]);
    expect((await ask(voiceID)).items).toEqual([]);
    expect(
      (
        await page.request.delete(api + "/videos/" + video, {
          headers: { "X-CSRF": csrf },
        })
      ).status(),
    ).toBe(204);
    expect((await page.request.get(stats)).status()).toBe(404);
    const after = await page.request.post(api + "/search", {
      data: { query: "voices", filters: { video_ids: [video] } },
      headers: { "X-CSRF": csrf },
    });
    expect((await after.json()).tracks.items).toEqual([]);
    expect(
      (
        await (
          await page.request.get(api + "/graph/evidence?video_id=" + video)
        ).json()
      ).items,
    ).toEqual([]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
