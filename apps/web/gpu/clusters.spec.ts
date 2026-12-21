import { test, expect } from "@playwright/test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { peopleFixture, reviewAutomaticFaces } from "./peopleFixture";

test("merge face clusters, separate a member and correct a single diarized turn", async ({
  page,
}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "indexer-clusters-"));
  try {
    const { api, video, button } = await peopleFixture(page, dir);
    const { csrf } = await (await page.request.get("/api/v1/session")).json();
    const headers = { "X-CSRF": csrf };
    const lookup = async (query: string) => {
      const response = await page.request.post(api + "/search", {
        headers,
        data: { query, filters: { video_ids: [video] } },
      });
      expect(response.ok()).toBeTruthy();
      return (await response.json()).tracks.items;
    };
    const editor = page.getByRole("region", { name: "Cluster editor" });
    const clips = page.locator(".track-result");
    const move = async (name: string, kind: string) => {
      const pending = page.waitForResponse((r) =>
        r.url().endsWith("/" + kind + "/clusters"),
      );
      await button(name).click();
      const response = await pending;
      expect(response.status()).toBe(200);
      await expect(editor).toHaveCount(0);
      return response;
    };
    await page
      .getByRole("link", { name: "Faces & voices", exact: true })
      .click();
    await button("Clip details").click();
    await expect(clips).toHaveCount(2);
    {
      const pick = clips
        .getByRole("button", { name: "Use as group photo" })
        .first();
      await pick.click();
      const reset = clips.getByRole("button", { name: "Reset group preview" });
      await expect(reset).toHaveCount(1);
      await reset.click();
      await expect(reset).toHaveCount(0);
      await expect(pick).toBeVisible();
    }

    const auto = await lookup("faces");
    expect(auto[0].id).not.toBe(auto[1].id);
    expect(auto[0].group_id).toEqual(auto[1].group_id);
    expect(await lookup("face group ID " + auto[0].group_id)).toHaveLength(2);
    await page.reload();
    const recheck = page.waitForResponse((r) =>
      r.url().endsWith("/face/auto-group"),
    );
    await button("Group similar").click();
    const comparison = await (await recheck).json();
    expect(comparison).toMatchObject({
      groups: 0,
      members: 0,
      separated: 0,
      compared: 2,
    });
    if (process.env.FACE_GROUPING === "query-decompose") {
      expect(comparison.model).toBe("ArcFace + HDBSCAN");
    } else {
      expect([
        "SFace + DBSCAN + EdgeFace Base",
        "SFace + DBSCAN",
        "ArcFace + HDBSCAN",
      ]).toContain(comparison.model);
    }
    expect(comparison.primary).toBe(1);
    await expect(page.getByText(/DBSCAN found 1 initial group/)).toBeVisible();
    await expect(
      page.getByText(comparison.model + " compared 2 tracks.", {
        exact: false,
      }),
    ).toBeVisible();
    expect((await lookup("faces"))[0].group_id).toBe(auto[0].group_id);
    await reviewAutomaticFaces(page);
    const backfill = await page.request.post(
      api + "/videos/" + video + "/tracks/face/auto-group",
      {
        headers,
        data: { decision: "reviewed_local_nonpersonal" },
      },
    );
    expect(backfill.status()).toBe(200);
    expect(await backfill.json()).toEqual({ groups: 0, members: 0 });
    const original = await lookup("faces");
    expect(original[0].group_id).not.toBe(original[1].group_id);
    expect(original.map((row: { id: string }) => row.id)).toEqual(
      auto.map((row: { id: string }) => row.id),
    );
    await button("Manage clusters").click();
    await button("Select all").click();
    await expect(editor.getByLabel("Select cluster Face 1")).toBeChecked();
    await expect(editor.getByLabel("Select cluster Face 2")).toBeChecked();
    await button("Move or merge").click();
    await page
      .getByLabel("Destination cluster")
      .selectOption(original[1].group_id);
    await expect(editor.locator("canvas[data-ready=true]")).toHaveCount(2, {
      timeout: 15000,
    });
    await page.setViewportSize({ width: 390, height: 844 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(390);
    await page.screenshot({
      path: "../../.local/screens/cluster-editor-mobile.png",
      fullPage: true,
    });
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.screenshot({
      path: "../../.local/screens/cluster-editor.png",
      fullPage: true,
    });
    const merged = await move("Merge into cluster", "face");
    const mergedData = await merged.json();
    expect(mergedData.group_id).toBe(original[1].group_id);
    await expect(clips.locator("b")).toHaveText([
      "Face cluster 1",
      "Face cluster 1",
    ]);
    const body = merged.request().postDataJSON();
    const previousKey = merged.request().headers()["idempotency-key"];
    const replay = await page.request.post(merged.url(), {
      headers: { ...headers, "Idempotency-Key": previousKey },
      data: body,
    });
    expect(await replay.json()).toEqual(mergedData);
    const stale = await page.request.post(merged.url(), {
      headers: { ...headers, "Idempotency-Key": crypto.randomUUID() },
      data: body,
    });
    expect(stale.status()).toBe(409);
    await button("Manage clusters").click();
    await editor.getByText("2 tracks", { exact: true }).click();
    await editor.getByLabel("Select track Face 2").check();
    await button("Separate").click();
    await move("Remove from cluster", "face");
    await expect(clips.locator("b")).toHaveText(["Face cluster 1", "Face 2"]);
    expect(await lookup("face group ID " + mergedData.group_id)).toHaveLength(
      1,
    );
    expect(await lookup("face named Face cluster 1")).toHaveLength(1);
    await button("Manage clusters").click();
    const names = editor.locator("input.cluster-alias");
    await names.first().fill("Atlas");
    await names.first().press("Enter");
    await expect(names.nth(1)).toBeFocused();
    await names.nth(1).fill("Lake");
    await button("Save names (2)").click();
    await expect(editor.getByLabel("Select cluster Lake")).toBeVisible();
    expect(await lookup("face named Atlas")).toHaveLength(1);
    expect(await lookup("face named Lake")).toHaveLength(1);
    await button("Voices").click();
    await expect(clips).toHaveCount(5);
    {
      const pick = clips
        .getByRole("button", { name: "Use as voice preview" })
        .first();
      await pick.click();
      const reset = clips.getByRole("button", { name: "Reset group preview" });
      await expect(reset).toHaveCount(1);
      await reset.click();
      await expect(reset).toHaveCount(0);
      await expect(pick).toBeVisible();
    }

    const gallery = page.getByRole("region", { name: "Voice groups" });
    await expect(
      gallery.getByRole("button", { name: /Voice 1.*3 clips.*Auto/ }),
    ).toBeVisible();
    await expect(
      gallery.getByRole("button", { name: /Play clip/ }).first(),
    ).toBeVisible();
    await page.screenshot({
      path: "../../.local/screens/automatic-voices.png",
      fullPage: true,
    });
    const background = page.waitForResponse((r) =>
      r.url().endsWith("/voice/auto-group"),
    );
    await button("Group similar").click();
    expect((await background).status()).toBe(200);
    await expect(
      page.getByText("No additional matches were strong enough to group."),
    ).toBeVisible();
    await clips.first().getByRole("button", { name: "Name voice" }).click();
    await page.getByLabel("Group name", { exact: true }).fill("River");
    await button("Save name").click();
    await expect(clips.locator("b")).toHaveText(["River", "River", "River"]);
    const before = await lookup("voice named River");
    await button("Manage clusters").click();
    await editor.getByLabel("Select cluster River").check();
    const selectedClips = clips.locator(".clip-choice input");
    await selectedClips.nth(1).uncheck();
    await expect(editor).toContainText("2 clips selected");
    await selectedClips.nth(2).uncheck();
    await expect(selectedClips.first()).toBeChecked();
    await expect(editor).toContainText("1 clip selected");
    await expect(
      editor.getByRole("button", { name: /Play clip/ }).first(),
    ).toBeVisible();
    await page.screenshot({
      path: "../../.local/screens/voice-cluster-editor.png",
      fullPage: true,
    });
    await button("New cluster").click();
    await page.getByLabel("New cluster name").fill("Brook");
    await move("Create cluster", "voice");
    await expect(clips.locator("b")).toHaveText(["Brook"]);
    expect(await lookup("voice named River")).toHaveLength(2);
    const split = await lookup("voice named Brook");
    expect(split).toHaveLength(1);
    expect(split[0].fragment_id).toBe(before[0].fragment_id);
    expect(split[0].id).not.toBe(before[0].id);
    await clips
      .first()
      .getByRole("button", { name: /Play clip/ })
      .click();
    await expect(page.getByRole("dialog").locator("video")).toHaveJSProperty(
      "paused",
      false,
    );
    await button("Close clip").click();
    await button("Manage clusters").click();
    await editor.getByLabel("Select cluster Brook").check();
    await button("Move or merge").click();
    await page
      .getByLabel("Destination cluster")
      .selectOption(before[0].group_id);
    await move("Merge into cluster", "voice");
    await expect(clips.locator("b")).toHaveText(["River", "River", "River"]);
    await page.reload();
    await expect(clips).toHaveCount(5);
    const after = await lookup("voice group ID " + before[0].group_id);
    expect(after.map((h: { fragment_id: string }) => h.fragment_id)).toEqual(
      before.map((h: { fragment_id: string }) => h.fragment_id),
    );
    await clips.first().getByRole("button", { name: "Move clip" }).click();
    await button("Separate").click();
    await move("Remove from cluster", "voice");
    await expect(clips).toHaveCount(5);
    expect(await lookup("voice group ID " + before[0].group_id)).toHaveLength(
      2,
    );
    expect(await lookup("voices")).toHaveLength(5);
    await gallery.getByRole("button", { name: /River/ }).click();
    await button("Add clips").click();
    await expect(page.getByLabel("Destination cluster")).toHaveValue(
      before[0].group_id,
    );
    await expect(clips).toHaveCount(5);
    await clips.first().locator(".clip-choice input").check();
    await move("Merge into cluster", "voice");
    await expect(clips.locator("b")).toHaveText(["River", "River", "River"]);
    await clips.first().getByRole("button", { name: "Separate clip" }).click();
    await move("Remove from cluster", "voice");
    await expect(clips).toHaveCount(5);
    expect(await lookup("voice named River")).toHaveLength(2);
    expect(
      (
        await page.request.delete(api + "/videos/" + video, { headers })
      ).status(),
    ).toBe(204);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
