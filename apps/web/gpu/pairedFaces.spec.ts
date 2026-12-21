import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import path from "node:path";
import type { Track } from "../src/features/search/TrackGroups";

test("two simultaneous face tracks survive a 250 ms sample boundary with both player APIs", async ({
  page,
}) => {
  const clip = test.info().outputPath("together.mp4");
  execFileSync("ffmpeg", [
    "-nostdin",
    "-v",
    "error",
    "-loop",
    "1",
    "-framerate",
    "12",
    "-i",
    path.resolve("gpu/avatar.png"),
    "-filter_complex",
    "[0:v]crop=320:360,split=2[a][b];[b]hflip,hue=h=-18[c];[a][c]hstack",
    "-t",
    "10",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    clip,
  ]);
  await page.goto("/ingest");
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await page.getByLabel("Media file").setInputFiles(clip);
  await button("Start upload").click();
  await button("Core only").click();
  await page.getByRole("checkbox", { name: "Track face appearances" }).check();
  const review = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await button("Approve and index").click();
  const response = await review;
  const api = response.url().split("/videos/")[0];
  const video = (await response.json()).video_id;
  expect(video).toBeTruthy();
  const catalog = async () => {
    const body = await (await page.request.get(api + "/tracks/face")).json();
    return body.items.find(
      (s: { video_id: string }) => s.video_id === video,
    ) as { job?: { state: string }; tracks: Track[] } | undefined;
  };
  await expect
    .poll(async () => (await catalog())?.job?.state, { timeout: 110000 })
    .toBe("committed");
  const faces = (await catalog())?.tracks ?? [];
  expect(faces).toHaveLength(2);
  expect(new Set(faces.map((t) => t.group_id)).size).toBe(2);
  await page.goto(page.url().split("/jobs")[0] + "/tracking?source=" + video);
  const tags = page.getByTestId("track-name");
  for (const old of [true, false]) {
    // Only the missing endpoint is simulated. All face boxes and group
    // memberships come from the indexed clip for both paths.
    if (old)
      await page.route("**/face-follow/**", (r) => r.fulfill({ status: 404 }));
    await page.getByLabel("Tracking position").fill("0");
    await button("Select a face").click();
    await page.locator(".face-target").first().click();
    await button("Add a face").click();
    await page.locator(".face-target").nth(1).click();
    await expect(page.getByText("Following 2 faces")).toBeVisible();
    await expect(tags).toHaveCount(2);
    await expect(page.getByText(/Using the timeline/)).toHaveCount(old ? 1 : 0);
    for (const ms of ["500", "625", "660", "667"]) {
      await page.getByLabel("Tracking position").fill(ms);
      await expect(page.locator(".track-transport time")).toHaveText(
        "00:00:00." + ms,
      );
      await expect(tags).toHaveCount(2);
    }
    await button("Play from start").click();
    await expect(button("Pause video")).toBeVisible();
    const toggles = page.locator(".watched-face [role=switch]");
    await toggles.first().click();
    await expect(tags).toHaveCount(1);
    await toggles.first().click();
    await expect(tags).toHaveCount(2);
    await button("Pause video").click();
    await button("Stop following").click();
    if (old) await page.unroute("**/face-follow/**");
  }
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  expect(
    (
      await page.request.delete(api + "/videos/" + video, {
        headers: { "X-CSRF": csrf },
      })
    ).status(),
  ).toBe(204);
});
