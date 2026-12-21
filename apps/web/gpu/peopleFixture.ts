import { type Page, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import path from "node:path";

export async function peopleFixture(page: Page, dir: string) {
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
  return { api, video, button };
}

export async function reviewAutomaticFaces(page: Page) {
  const gallery = page.getByRole("region", { name: "Face groups" });
  await expect(gallery.locator("article")).toHaveCount(1);
  const automatic = gallery.getByRole("button", {
    name: /Face 1.*2 clips.*Auto/,
  });
  await expect(automatic).toBeVisible();
  await expect(automatic.locator("canvas")).toHaveAttribute(
    "data-ready",
    "true",
    { timeout: 15000 },
  );
  await expect(automatic.locator("canvas")).toBeVisible();
  expect(await automatic.locator("canvas").boundingBox()).toEqual(
    await automatic.locator(".group-portrait").boundingBox(),
  );
  await page.screenshot({
    path: "../../.local/screens/automatic-faces.png",
    fullPage: true,
  });
  await automatic.click();
  await page.getByRole("button", { name: "Name group", exact: true }).click();
  await page.getByRole("button", { name: "Ungroup all", exact: true }).click();
  await expect(gallery.locator("article")).toHaveCount(2);
  await expect(gallery.getByText("Auto", { exact: true })).toHaveCount(0);
}
