import { test, expect } from "@playwright/test";
import { enter } from "./studio";
test("the local model catalog fits the screen and selects the encoder by URL without writes", async ({
  page,
}) => {
  await enter(page);
  const changes: string[] = [];
  page.on("request", (request) => {
    if (request.url().endsWith("/models") && request.method() !== "GET")
      changes.push(request.method());
  });
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const chooser = page.getByLabel("Model and task");
  await expect(chooser).toBeVisible();
  await chooser.selectOption("face/query-decompose");
  const editor = page.getByRole("region", { name: "Manage local models" });
  await expect(editor).toContainText("Face grouping");
  await editor.locator("summary").click();
  for (const width of [390, 1280, 320]) {
    await page.setViewportSize({ width, height: 850 });
    await editor.scrollIntoViewIfNeeded();
    const result = await editor.evaluate((node) => ({
      scroll: document.documentElement.scrollWidth,
      box: node.clientWidth,
      content: node.scrollWidth,
    }));
    expect(result.scroll).toBeLessThanOrEqual(width + 1);
    expect(result.content).toBeLessThanOrEqual(result.box + 1);
  }
  const url = page.getByLabel("Model URL");
  await url.fill("https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B");
  await expect(chooser).toHaveValue("clip/qwen");
  await expect(editor).toContainText("Video clips");
  expect(changes).toEqual([]);
});
