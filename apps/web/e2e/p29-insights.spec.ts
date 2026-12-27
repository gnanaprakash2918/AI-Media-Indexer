import { test, expect } from "@playwright/test";
import { enter, review } from "./studio";

test("open recording insights on demand and seek by topic, keyword or raw text", async ({
  page,
}) => {
  let requests = 0;
  page.on("request", (r) => {
    if (new URL(r.url()).pathname.endsWith("/insights")) requests++;
  });
  await enter(page);
  await review(page);
  expect(requests).toBe(0);
  const toggle = page.getByRole("button", { name: "Video insights" });
  await toggle.click({ timeout: 4000 });
  const panel = page.getByRole("region", { name: "Video insights" });
  const kind = panel.getByLabel("Insight type");
  await expect(kind).toHaveValue("topic");
  await expect(
    panel.getByText("Blue Lantern", { exact: true }).first(),
  ).toBeVisible();
  await kind.selectOption("keyword");
  await panel.getByRole("button", { name: /^Lantern 1/ }).click();
  await panel.getByRole("button", { name: /00:00:04.000/ }).press("Enter");
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 4);
  const search = panel.getByLabel("Find in insights");
  await search.fill("does not exist");
  await expect(panel.getByText(/No matches/)).toBeVisible();
  await search.fill("BLUE LANTERN");
  await expect(
    panel.getByRole("button", { name: /00:00:04.000/ }),
  ).toBeVisible();
  await search.clear();
  await expect(kind).toHaveValue("keyword");
  expect(requests).toBe(1);
  await toggle.click();
  await expect(panel).toHaveCount(0);
});

test("a dense recording offers a shorter window and every return is reachable on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await enter(page);
  await review(page);
  await page.route(
    (url) => url.pathname.endsWith("/insights"),
    async (route) => {
      const q = new URL(route.request().url()).searchParams;
      if (!q.has("end_ms")) return route.fulfill({ status: 413 });
      const instances = Array.from({ length: 9 }, (_, i) => i);
      const observations = instances.map((i) => ({
        id: String(i),
        start_ms: 100 * i,
        end_ms: 100 * i + 50,
        text: "Door",
        kind: "object",
      }));
      return route.fulfill({
        json: {
          start_ms: 0,
          end_ms: Number(q.get("end_ms")),
          observations,
          sections: [],
          groups: [
            { kind: "object", label: "Door", instances, covered_ms: 450 },
          ],
          limited_suggestions: false,
        },
      });
    },
  );
  await page
    .getByRole("button", { name: "Video insights" })
    .click({ timeout: 4000 });
  const panel = page.getByRole("region", { name: "Video insights" });
  await panel.getByRole("button", { name: "Shorter range" }).click();
  await expect(panel.getByLabel("Insight type")).toHaveValue("object");
  await panel.getByRole("button", { name: "Next occurrences" }).click();
  await panel.getByRole("button", { name: /00:00:00.800/ }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0.8);
  await panel.getByRole("button", { name: "Previous moment" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0.7);
  await panel.getByRole("button", { name: "Next moment" }).click();
  await expect(page.locator("video")).toHaveJSProperty("currentTime", 0.8);
  expect(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
});
