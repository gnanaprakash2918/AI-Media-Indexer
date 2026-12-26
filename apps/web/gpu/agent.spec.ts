import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import path from "node:path";

test("Ask grounds a train departure, checks its scene, and withholds an unknown price", async ({
  page,
}) => {
  await page.goto("/ingest");
  await page.getByLabel("Media file").setInputFiles({
    name: "departure.mp4",
    mimeType: "video/mp4",
    buffer: readFileSync(path.resolve("../../.local/fixtures/lantern.mp4")),
  });
  await page.getByLabel("Subtitle file").setInputFiles({
    name: "departure.srt",
    mimeType: "text/plain",
    buffer: Buffer.from(
      "1\n00:00:01,000 --> 00:00:02,000\nThe cafe opens at nine.\n\n2\n00:00:04,000 --> 00:00:05,300\nThe train leaves at noon.\n",
    ),
  });
  await page.getByRole("button", { name: "Start upload" }).click();
  const approved = page.waitForResponse(
    (r) => r.url().endsWith("/review") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Approve and index" }).click();
  const { video_id } = await (await approved).json();
  await expect(page.getByText("committed", { exact: true })).toBeVisible({
    timeout: 100000,
  });
  const api =
    "/api/v1/libraries/" +
    (await page.getByLabel("Library", { exact: true }).inputValue());
  const { csrf } = await (await page.request.get("/api/v1/session")).json();
  const headers = { "X-CSRF": csrf };
  try {
    await page.getByRole("link", { name: "Ask AI", exact: true }).click();
    await page.getByLabel("Ask about a recording").selectOption(video_id);
    await page.getByRole("button", { name: "Transcript", exact: true }).click();
    const q = page.getByLabel("Question", { exact: true });
    await q.fill("What time does the train leave?");
    await q.press("Enter");
    const answer = page.locator(".agent-answer");
    await expect(answer).toContainText("The train leaves at noon.", {
      timeout: 168000,
    });
    await expect(answer).toContainText("00:00:04.000");
    await expect(answer).toContainText("Confidence 3/3");
    await page.getByText("Why this answer").click();
    await expect(page.getByText("Rank contributions").first()).toBeVisible();
    await expect(page.locator(".agent-hit").first()).toContainText("BGE-M3");
    await page.screenshot({
      path: "../../.local/screens/ask-inference.png",
      fullPage: true,
    });
    await page
      .locator(".agent-hit")
      .filter({ hasText: "leaves at noon" })
      .getByRole("button", { name: "Previous line" })
      .click();
    await expect(answer).toContainText("The cafe opens at nine.");
    const ask = async (question: string, scope = "all") => {
      const response = await page.request.post(api + "/agent/query", {
        headers,
        data: { question, scope, video_id },
        timeout: 170000,
      });
      expect(response.status()).toBe(200);
      return response.json();
    };
    const scene = await ask('show "a blue screen" during "train leaves"');
    expect(scene.answer).toMatchObject({
      kind: "visual",
      text: expect.stringMatching(/blue/i),
    });
    expect(scene.items[scene.answer.citation - 1]).toMatchObject({
      channel: "paired",
      explanation: {
        confidence: 3,
        reason: "verified_image",
        votes: [{ source: "frame", rank: 1 }],
      },
      frame_ms: 4000,
      excerpt: "The train leaves at noon.",
    });
    const unknown = await ask(
      "How much does a train ticket cost?",
      "transcript",
    );
    expect(unknown.answer).toBeNull();
    expect(
      unknown.steps.some((s: { tool: string }) => s.tool === "correct"),
    ).toBe(true);
    expect(unknown.limitations).not.toContain("verifier");
  } finally {
    expect(
      (
        await page.request.delete(api + "/videos/" + video_id, { headers })
      ).status(),
    ).toBe(204);
  }
});
