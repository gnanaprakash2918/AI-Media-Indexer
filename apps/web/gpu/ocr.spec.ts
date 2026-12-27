import { searchResponse } from "../e2e/searchResponse";
import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

test("read lettering in silent footage and delete the search evidence", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "indexer-sign-"));
  try {
    const file = path.join(dir, "sign.mp4");
    execFileSync("ffmpeg", [
      "-nostdin",
      "-v",
      "error",
      "-f",
      "lavfi",
      "-i",
      "color=c=white:size=640x360:rate=25:duration=3,drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='ORBIT 73':fontsize=74:fontcolor=black:x=(w-tw)/2:y=(h-th)/2",
      "-c:v",
      "libx264",
      "-threads",
      "2",
      file,
    ]);
    await page.goto("/ingest");
    const button = (name: string) =>
      page.getByRole("button", { name, exact: true });
    await page.getByLabel("Media file").setInputFiles(file);
    await button("Start upload").click();
    const approved = page.waitForResponse(
      (r) => r.url().endsWith("/review") && r.request().method() === "POST",
    );
    await button("Core only").click();
    await button("Approve and index").click();
    const video = (await (await approved).json()).video_id;
    await expect(page.getByText("committed", { exact: true })).toBeVisible({
      timeout: 90000,
    });
    const api =
      "/api/v1/libraries/" +
      (await page.getByLabel("Library", { exact: true }).inputValue());
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    const headers = { "X-CSRF": csrf };
    const lookup = async () =>
      await (
        await page.request.post(api + "/search", {
          headers,
          data: {
            query: "screen text with ORBIT",
            filters: { video_ids: [video] },
          },
        })
      ).json();
    try {
      expect((await lookup()).tracks.items).toHaveLength(0);
      await page
        .getByRole("link", { name: "Tracking & masks", exact: true })
        .click();
      await page.getByLabel("Source recording").selectOption(video);
      await button("Index screen text").click();
      await expect(button("ORBIT 73")).toBeVisible({ timeout: 45000 });
      const observed = (await lookup()).tracks.items;
      expect(observed).toHaveLength(1);
      expect(observed[0]).toMatchObject({
        start_ms: 0,
        label: "ORBIT 73",
        kind: "ocr",
        excerpt: null,
      });
      expect(observed[0].box.source_polygon).toHaveLength(4);
      await page.getByRole("link", { name: "Search", exact: true }).click();
      await page.getByLabel("Recording", { exact: true }).selectOption(video);
      const field = page.getByRole("textbox", { name: /Search subtitles/ });
      await field.fill("orbit");
      await expect(field).toHaveValue("orbit");
      await expect(button("Find moments")).toBeEnabled();
      const [found] = await Promise.all([
        page.waitForResponse((r) => r.url().endsWith("/search"), {
          timeout: 90000,
        }),
        button("Find moments").click(),
      ]);
      const result = await searchResponse(found);
      expect(result.items).toHaveLength(0);
      expect(result.citations).toHaveLength(0);
      expect(result.retrieval.items[0].matches.ocr.text).toBe("ORBIT 73");
      await expect(page.getByText("Frame + on-screen text")).toBeVisible();
      const card = page
        .locator("section.card")
        .filter({ hasText: "Frame + on-screen text" })
        .first();
      const lookupBox = card.locator(".object-lookup");
      await page.evaluate(() => {
        window.open = (...args) => {
          Reflect.set(window, "publicSearchRequest", args);
          return null;
        };
      });
      await lookupBox.locator("summary").click();
      const searchWeb = lookupBox.getByRole("button", {
        name: "Search the web",
      });
      await expect(searchWeb).toBeDisabled();
      await lookupBox.getByRole("button", { name: "ORBIT 73" }).click();
      const terms = lookupBox.getByLabel("Public search terms");
      await expect(terms).toHaveValue("ORBIT 73");
      await terms.fill("camera ORBIT 73");
      const request = () =>
        page.evaluate(() => Reflect.get(window, "publicSearchRequest"));
      expect(await request()).toBeUndefined();
      await searchWeb.click();
      expect(await request()).toEqual([
        "https://duckduckgo.com/?q=camera+ORBIT+73",
        "_blank",
        "noopener,noreferrer",
      ]);
    } finally {
      expect(
        (
          await page.request.delete(api + "/videos/" + video, { headers })
        ).status(),
      ).toBe(204);
    }
    expect((await lookup()).tracks.items).toHaveLength(0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
