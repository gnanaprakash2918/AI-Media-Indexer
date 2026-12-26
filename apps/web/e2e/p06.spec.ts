import { test, expect, type Page } from "@playwright/test";
import path from "node:path";
import { enter } from "./studio";

const sample = path.resolve("../../.local/fixtures/lantern.mp4");
const record = {
  name: "resume.mp4",
  mimeType: "video/mp4",
  buffer: Buffer.alloc(4 * 1024 * 1024 + 90, 7),
};
const pick = (page: Page) => page.getByLabel("Media file", { exact: true });
const action = (page: Page, name: string) =>
  page.getByRole("button", { name, exact: true });

test.beforeEach(async ({ page }) => {
  await enter(page);
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Ingest media", exact: true })
    .click();
});

test("replay lost replies at creation, transfer and confirmation without a second recording", async ({
  page,
}) => {
  await pick(page).setInputFiles(sample);
  const replies = new Map<
    string,
    { id: string; key?: string; count: number }
  >();
  await page.route(
    /\/uploads(?:$|\/[^/]+\/(?:parts\/0|complete)$)/,
    async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname;
      const key = req.headers()["idempotency-key"];
      const result = await route.fetch();
      expect(result.ok()).toBeTruthy();
      const data = await result.json();
      const id = data.video_id ?? data.id ?? data.digest;
      const earlier = replies.get(path);
      if (!earlier) {
        replies.set(path, { id, key, count: 1 });
        await route.abort("failed");
      } else {
        expect(id).toBe(earlier.id);
        expect(key).toBe(earlier.key);
        earlier.count++;
        await route.fulfill({ response: result });
      }
    },
  );
  await action(page, "Start upload").click();
  await expect(page.getByText(/Reconnecting \(retry/)).toBeVisible();
  await expect(action(page, "Approve and index")).toBeVisible({
    timeout: 20000,
  });
  expect([...replies.values()].map((x) => x.count)).toEqual([2, 2, 2]);
  await expect(
    page.getByRole("progressbar", { name: "Uploaded bytes" }),
  ).toHaveJSProperty("position", 1);
});

test("a lost approval reply can be retried with the same operation key", async ({
  page,
}) => {
  let firstKey = "";
  let job = "";
  let attempts = 0;
  await page.route("**/videos/*/review", async (route) => {
    const key = route.request().headers()["idempotency-key"];
    const response = await route.fetch();
    expect(response.status()).toBe(202);
    const body = await response.json();
    if (++attempts === 1) {
      firstKey = key;
      job = body.job_id;
      return route.abort("failed");
    }
    expect(body.job_id).toBe(job);
    return route.fulfill({ response });
  });
  await pick(page).setInputFiles(sample);
  await action(page, "Start upload").click();
  await action(page, "Core only").click();
  await action(page, "Approve and index").click();
  await expect(page.getByText(/Could not start indexing/)).toBeVisible();
  const retry = page.waitForRequest("**/videos/*/review");
  await action(page, "Approve and index").click();
  expect(firstKey).toBeTruthy();
  expect((await retry).headers()["idempotency-key"]).toBe(firstKey);
  await expect(page).toHaveURL(new RegExp("/jobs/" + job + "$"));
});

test("pause a disconnected upload and reselect the original file after refresh", async ({
  page,
}) => {
  const language = page.getByLabel("Source language");
  await language.selectOption("ta");
  await pick(page).setInputFiles(record);
  let first = 0;
  let second = 0;
  let offline = true;
  await page.route("**/uploads/*/parts/*", async (route) => {
    if (route.request().url().endsWith("/0")) first++;
    else {
      second++;
      if (offline) return route.fulfill({ status: 503 });
    }
    await route.continue();
  });
  await action(page, "Start upload").click();
  await expect(page.getByText(/Reconnecting \(retry/)).toBeVisible();
  await action(page, "Pause").click();
  await expect(action(page, "Resume upload")).toBeVisible();
  await expect(language).toBeDisabled();
  const paused = second;
  await page.reload();
  await expect(action(page, "Reselect recording")).toBeVisible();
  await expect(language).toHaveValue("ta");
  await expect(language).toBeDisabled();
  await pick(page).setInputFiles({
    ...record,
    buffer: Buffer.alloc(record.buffer.length, 9),
  });
  await action(page, "Resume upload").click();
  await expect(page.getByRole("alert")).toContainText("File contents changed");
  expect(second).toBe(paused);
  offline = false;
  await pick(page).setInputFiles(record);
  await action(page, "Resume upload").click();
  await expect(action(page, "Approve and index")).toBeVisible({
    timeout: 15000,
  });
  expect(first).toBe(1);
  expect(second).toBe(paused + 1);
});

test("persistent network failure is resumable and permanent rejection is not retried", async ({
  page,
}) => {
  await pick(page).setInputFiles(sample);
  let attempts = 0;
  await page.route("**/uploads/*/parts/*", (route) => {
    attempts++;
    return attempts <= 5
      ? route.abort("connectionreset")
      : route.fulfill({ status: 422 });
  });
  await action(page, "Start upload").click();
  await expect(page.getByRole("alert")).toContainText(
    "Confirmed parts will be reused",
    { timeout: 23000 },
  );
  expect(attempts).toBe(5);
  await action(page, "Resume upload").click();
  await expect(page.getByRole("alert")).toContainText("Check your input");
  expect(attempts).toBe(6);
  await action(page, "Cancel transfer").click();
  await expect(action(page, "Start upload")).toBeVisible();
});

test("storage denial keeps import and recovery controls usable", async ({
  page,
}) => {
  await page.addInitScript(() =>
    Object.defineProperty(window, "sessionStorage", {
      get() {
        throw new DOMException("Disabled", "SecurityError");
      },
    }),
  );
  await page.reload();
  await expect(page.getByText(/keep this tab open.*resume/i)).toBeVisible();
  await pick(page).setInputFiles(record);
  await page.route("**/uploads/*/parts/1", (route) =>
    route.fulfill({ status: 503 }),
  );
  await action(page, "Start upload").click();
  await expect(page.getByText(/Reconnecting \(retry/)).toBeVisible();
  await action(page, "Pause").click();
  await action(page, "Cancel transfer").click();
  await expect(page.getByText("Transfer cancelled")).toBeVisible();
});

test("registration survives a quota error after the server accepts the file", async ({
  page,
}) => {
  await page.evaluate(() => {
    const save = Storage.prototype.setItem;
    Storage.prototype.setItem = function (k, v) {
      if (k.startsWith("pending/") && k.endsWith("media"))
        throw new DOMException("Full", "QuotaExceededError");
      save.call(this, k, v);
    };
  });
  await pick(page).setInputFiles(record);
  let created = 0;
  await page.route("**/uploads", (route) => {
    created++;
    return route.continue();
  });
  await page.route("**/uploads/*/parts/1", (route) =>
    route.fulfill({ status: 503 }),
  );
  await action(page, "Start upload").click();
  await expect(page.getByText(/Reconnecting \(retry/)).toBeVisible();
  await action(page, "Pause").click();
  await expect(page.getByText(/keep this tab open.*resume/i)).toBeVisible();
  await page.unroute("**/uploads/*/parts/1");
  await action(page, "Resume upload").click();
  await expect(action(page, "Approve and index")).toBeVisible({
    timeout: 15000,
  });
  expect(created).toBe(1);
});
