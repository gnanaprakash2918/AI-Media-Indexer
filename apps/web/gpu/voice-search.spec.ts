import { expect, test } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { peopleFixture } from "./peopleFixture";

test("a saved speaker survives a fresh search and returns only their clips", async ({
  page,
}, info) => {
  const dir = info.outputPath("generated");
  mkdirSync(dir, { recursive: true });
  const { api, video, button } = await peopleFixture(page, dir);
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  try {
    const root = page.url().split("/jobs")[0];
    const open = async () => {
      await page.goto(root + "/search?source=" + video);
      await button("Voices").click();
    };
    await open();
    const field = page.getByRole("searchbox", { name: "Search voices" });
    await field.fill("Voice ID 1");
    const speaker = page
      .locator(".voice-option")
      .filter({ hasText: "Voice 1" });
    await speaker.getByRole("button", { name: "Name voice" }).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText("3 clips");
    await dialog.getByLabel("Speaker Name").fill("River");
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    await expect(
      page.locator(".voice-option").filter({ hasText: "River" }),
    ).toHaveCount(1);
    await expect(field).toHaveValue("");
    await open();
    await field.fill("river");
    await expect(page.locator(".voice-option")).toHaveCount(1);
    await page.screenshot({
      path: "../../.local/screens/voice-search.png",
      fullPage: true,
    });
    await field.press("Enter");
    const clips = page.locator(".track-result");
    await expect(clips.locator("b")).toHaveText(["River", "River", "River"]);
    const words = page.getByRole("searchbox", { name: "Transcript words" });
    await words.fill("railway");
    await words.press("Enter");
    await expect(clips).toHaveCount(1);
    await expect(clips).toContainText("railway");
    await clips.getByRole("button", { name: /Play clip/ }).click();
    await expect(
      page.getByRole("dialog", { name: "Clip preview" }),
    ).toBeVisible();
    await button("Close clip").click();
    await words.clear();
    await expect(clips).toHaveCount(3);
    await button("Rename voice").click();
    await dialog.getByLabel("Speaker Name").fill("River North");
    await dialog.getByRole("button", { name: "Save", exact: true }).click();
    await expect(clips.locator("b")).toHaveText([
      "River North",
      "River North",
      "River North",
    ]);
    expect(page.url()).not.toContain("River");
  } finally {
    expect(
      (
        await page.request.delete(api + "/videos/" + video, {
          headers: { "X-CSRF": csrf },
        })
      ).status(),
    ).toBe(204);
  }
});
