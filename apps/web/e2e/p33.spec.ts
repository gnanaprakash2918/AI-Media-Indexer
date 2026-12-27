import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("Finish privacy controls, exports and administration", async ({
  page,
}) => {
  await enter(page);
  await page.getByRole("link", { name: "Privacy" }).click();
  await expect(page.getByText("Personal search unavailable")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Withdraw participation" }),
  ).toHaveCount(0);
});

import path from "node:path";
import { readFile } from "node:fs/promises";
test("approve one corrected transcript, reject stale grants and replay, view audit", async ({
  page,
}) => {
  // The configured local GPU profile also indexes visual samples and overlapping
  // clips before publication. A cold start can exceed the text-only timeout.
  test.setTimeout(210000);
  let duplicateKeys = 0;
  page.on("console", (message) => {
    if (message.text().includes("two children with the same key"))
      duplicateKeys++;
  });
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
  const fixture = path.resolve("../../.local/fixtures");
  await page
    .getByLabel("Media file")
    .setInputFiles(path.join(fixture, "lantern.mp4"));
  await page
    .getByLabel("Subtitle file")
    .setInputFiles(path.join(fixture, "lantern.srt"));
  await page.getByRole("button", { name: "Start upload" }).click();
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve and index" }).click();
  const id = (await (await reviewed).json()).video_id;
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 165000,
  });
  const library = await page
    .getByLabel("Library", { exact: true })
    .inputValue();
  const api = "/api/v1/libraries/" + library + "/videos/" + id;
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  const headers = { "X-CSRF": csrf };
  const stale = await page.request.post(api + "/exports", {
    headers,
    data: { format: "json" },
  });
  expect(stale.status()).toBe(201);
  const priorReport = await page.request.post(api + "/exports", {
    headers,
    data: { format: "insights" },
  });
  expect(priorReport.status()).toBe(201);
  const approve = (url: string) =>
    page.request.post(url, {
      headers,
      data: { decision: "reviewed_local_nonpersonal" },
    });
  await page.goto("/l/" + library + "/video/" + id + "/review?at=4000");
  await page.getByLabel("Correct subtitle").fill("Reviewed Blue Lantern");
  await page.getByRole("button", { name: "Save correction" }).click();
  await expect(
    page.getByRole("button", { name: /Reviewed Blue Lantern/ }),
  ).toBeVisible();
  expect(
    (
      await approve(api + "/exports/" + (await stale.json()).id + "/download")
    ).status(),
  ).toBe(409);
  await page.getByText("Export transcript", { exact: true }).click();
  await page.getByRole("button", { name: "Preview export" }).click();
  const downloaded = page.waitForEvent("download");
  const used = page.waitForResponse((r) => r.url().endsWith("/download"));
  await page.getByRole("button", { name: "Approve and download" }).click();
  const download = await downloaded;
  expect(download.suggestedFilename()).toBe("transcript.srt");
  expect(await readFile(await download.path(), "utf8")).toContain(
    "Reviewed Blue Lantern",
  );
  expect((await approve((await used).url())).status()).toBe(404);
  expect(
    (
      await approve(
        api + "/exports/" + (await priorReport.json()).id + "/download",
      )
    ).status(),
  ).toBe(409);
  // The optional scene job can publish additional observations alongside the cue.
  const fetched = page.waitForResponse((r) => r.url().endsWith("/insights"));
  await page.getByRole("button", { name: "Video insights" }).click();
  const displayed = await (await fetched).json();
  const count = displayed.observations.length;
  const panel = page.getByRole("region", { name: "Video insights" });
  await panel.getByRole("button", { name: "Preview insights export" }).click();
  await expect(
    panel.getByText(
      count + (count === 1 ? " observation ·" : " observations ·"),
    ),
  ).toBeVisible();
  const saving = page.waitForEvent("download");
  const issued = page.waitForResponse((r) => r.url().endsWith("/download"));
  await panel.getByRole("button", { name: "Approve and download" }).click();
  const report = await saving;
  expect(report.suggestedFilename()).toBe("video-insights.json");
  const content = JSON.parse(await readFile(await report.path(), "utf8"));
  expect(content).toEqual(displayed);
  const cue = content.observations.findIndex(
    (o: { kind: string }) => o.kind === "subtitle",
  );
  expect(content.observations[cue]).toMatchObject({
    text: "Reviewed Blue Lantern",
    start_ms: 4000,
    end_ms: 5300,
  });
  expect(
    content.groups.find((g: { label: string }) => g.label === "Reviewed")
      .instances,
  ).toEqual([cue]);
  expect((await approve((await issued).url())).status()).toBe(404);
  await page.getByText("Edit a silent clip").click();
  await page.getByLabel("Fill method").selectOption("blur");
  await page.getByRole("button", { name: "Render preview" }).click();
  await expect(page.getByLabel("Silent edit preview")).toHaveJSProperty(
    "videoWidth",
    320,
  );
  const save = page.getByRole("button", { name: "Download silent clip" });
  await expect(save).toBeDisabled();
  await page.getByLabel(/I reviewed the entire clip/).check();
  const clip = page.waitForEvent("download");
  const delivery = page.waitForResponse(
    (r) => r.url().includes("/regions/") && r.url().endsWith("/download"),
  );
  await save.click();
  expect((await delivery).status()).toBe(200);
  expect((await clip).suggestedFilename()).toBe("blur-silent.mp4");
  const sent = (await delivery).request();
  const pending = await page.request.post(api + "/regions", {
    headers,
    data: sent.postDataJSON().region,
  });
  expect(pending.status()).toBe(201);
  const pendingId = (await pending.json()).id;
  expect(
    (
      await page.request.post(sent.url(), {
        headers,
        data: sent.postDataJSON(),
      })
    ).status(),
  ).toBe(404);
  await page.getByRole("link", { name: "Privacy" }).click();
  await page.getByRole("button", { name: "View export history" }).click();
  await expect(
    page.getByText(/Video insights · Download approved/).first(),
  ).toBeVisible();
  await expect(page.getByText(/Download approved/).first()).toBeVisible();
  expect((await page.request.delete(api, { headers })).ok()).toBeTruthy();
  const removed = await page.request.post(
    api + "/regions/" + pendingId + "/download",
    { headers, data: sent.postDataJSON() },
  );
  expect(removed.status()).toBe(404);
  expect(duplicateKeys).toBe(0);
});
