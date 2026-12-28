import { test, expect } from "@playwright/test";
import { enter, indexFixture } from "./studio";

// The history cases need searchable media even on the first CI run, before P07.
test.beforeAll(() => {
  test.setTimeout(90000);
  indexFixture();
});

test("deep links share only the public studio card before JavaScript runs", async ({
  browser,
  baseURL,
}) => {
  const page = await browser.newPage({ baseURL, javaScriptEnabled: false });
  try {
    await page.goto("/l/private-id/search?query=private-query");
    const meta = (key: string) =>
      page.locator(`meta[property="${key}"],meta[name="${key}"]`);
    await expect(meta("description")).toHaveAttribute(
      "content",
      /transcripts/i,
    );
    await expect(meta("og:title")).toHaveAttribute(
      "content",
      "AI Media Indexer",
    );
    await expect(meta("twitter:card")).toHaveAttribute(
      "content",
      "summary_large_image",
    );
    const path = await meta("og:image").getAttribute("content");
    await expect(meta("twitter:image")).toHaveAttribute("content", path!);
    expect(await page.locator("head").innerHTML()).not.toMatch(
      /private-id|private-query/,
    );
    const url = new URL(path!, page.url());
    expect(url.pathname).toBe("/studio-card.png");
    expect(url.search).toBe("");
    const file = await page.request.get(url.pathname);
    expect(file.headers()["content-type"]).toContain("image/png");
    const image = await file.body();
    expect([image.readUInt32BE(16), image.readUInt32BE(20)]).toEqual([
      1200, 630,
    ]);
  } finally {
    await page.close();
  }
});

test("the sign-in landscape settles without loading media and stays still with reduced motion", async ({
  page,
}) => {
  const media: string[] = [];
  page.on("request", (r) => {
    if (r.resourceType() === "media" || r.url().includes("/libraries/"))
      media.push(r.url());
  });
  await page.route("**/auth/config", (r) =>
    r.fulfill({ json: { mode: "oidc" } }),
  );
  await page.route("**/api/v1/session", (r) => r.fulfill({ status: 401 }));
  await page.addInitScript(() => {
    document.addEventListener("animationstart", (event) => {
      if (
        event.target instanceof Element &&
        event.target.closest(".studio-scene")
      )
        document.documentElement.dataset.scene = event.animationName;
    });
  });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/");
  const scene = page.locator(".studio-scene");
  await expect(scene).toHaveAttribute("aria-hidden", "true");
  const login = page.getByRole("link", {
    name: "Sign in with your organization",
  });
  await expect(login).toHaveAttribute("href", "/api/v1/auth/login");
  await expect(page.locator("html")).toHaveAttribute("data-scene", /.+/);
  await expect
    .poll(
      () => scene.evaluate((el) => el.getAnimations({ subtree: true }).length),
      { intervals: [250], timeout: 6000 },
    )
    .toBe(0);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 320, height: 640 });
  await page.reload();
  await expect(scene).toBeVisible();
  await expect(login).toBeInViewport();
  await expect(login).toHaveCSS("white-space", "nowrap");
  await expect(page.locator(".entry")).toHaveCSS("min-height", "640px");
  await login.focus();
  await expect(login).toHaveCSS("outline-style", "solid");
  expect(await login.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await expect(page.locator("html")).not.toHaveAttribute("data-scene", /.+/);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    320,
  );
  expect(media).toEqual([]);
});

test("skip navigation focuses the workspace without changing history", async ({
  page,
}) => {
  await enter(page);
  const url = page.url();
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to content" });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  await expect(page).toHaveURL(url);
  await page.keyboard.press("Tab");
  await expect(page.locator("main :focus")).toHaveCount(1);
});

test("shared studio typography and color keep status, IDs and keyboard controls legible", async ({
  page,
}) => {
  await enter(page);
  const health = page.locator(".health").first();
  await expect(health).toBeVisible();
  for (const theme of ["dark", "light"]) {
    const palette = await health.evaluate((el) => {
      const style = getComputedStyle(el);
      return ["bg", "raised", "muted", "ink", "line"].map((k) =>
        style
          .getPropertyValue("--" + k)
          .trim()
          .split(/\s+/)[2]
          .replace(")", ""),
      );
    });
    expect(new Set(palette).size).toBe(1);
    await expect(page.locator(".side nav a[aria-current]").first()).toHaveCSS(
      "background-image",
      /linear-gradient/,
    );
    if (theme === "dark") await page.locator(".appearance").click();
  }
  await page.setViewportSize({ width: 320, height: 700 });
  await expect(health).toHaveCSS("font-size", "12px");
  expect(
    Number(await health.evaluate((el) => getComputedStyle(el).fontWeight)),
  ).toBeGreaterThanOrEqual(550);
  await expect(page.locator(".recording .timecode").first()).toHaveCSS(
    "font-variant-numeric",
    /slashed-zero/,
  );
  const menu = page.getByRole("button", { name: "Open navigation" });
  await page.getByRole("link", { name: "Skip to content" }).focus();
  await page.keyboard.press("Tab");
  await expect(menu).toBeFocused();
  await expect(menu).toHaveCSS("outline-style", "solid");
  await expect(menu).toHaveCSS("outline-width", "2px");
  expect(
    (await page.locator(".library-switch").boundingBox())!.width,
  ).toBeGreaterThanOrEqual(80);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("compact navigation keeps status readable and moves keyboard focus into the selected page", async ({
  page,
}) => {
  await enter(page);
  const main = page.getByRole("main");
  const health = page.getByText("API online");
  await page.getByRole("button", { name: "Collapse navigation" }).click();
  await expect(health).toHaveCSS("font-size", "12px");
  const search = page.getByRole("link", { name: "Search", exact: true });
  await search.press("Enter");
  await expect(main).toBeFocused();
  await expect(search).toHaveAttribute("aria-current", "page");
  await page.setViewportSize({ width: 375, height: 720 });
  const menu = page.getByRole("button", { name: "Open navigation" });
  await menu.press("Enter");
  const drawer = page.getByRole("dialog", { name: "Navigation" });
  await expect(drawer).toBeVisible();
  await drawer.getByRole("link", { name: "Dashboard" }).press("Enter");
  await expect(main).toBeFocused();
  await expect(drawer).toBeHidden();
  await page.keyboard.press("Tab");
  await expect(main.locator(":focus")).toHaveCount(1);
  await menu.press("Enter");
  await page.keyboard.press("Escape");
  await expect(menu).toBeFocused();
});

test("workspace motion follows navigation, native focus and reduced motion", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.addInitScript(() => {
    document.addEventListener("animationstart", (event) => {
      const root = document.documentElement;
      root.dataset.effects =
        (root.dataset.effects ?? "") + event.animationName + " ";
    });
    document.addEventListener("transitionrun", (event) => {
      if (
        event.target instanceof HTMLDialogElement &&
        event.propertyName === "translate"
      )
        document.documentElement.dataset.drawer = event.target.open
          ? "opening"
          : "closing";
    });
  });
  await enter(page);
  const root = page.locator("html");
  await expect(root).toHaveAttribute("data-effects", /mark-scan/);
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await expect(
    page.getByRole("textbox", { name: "Search subtitles" }),
  ).toBeVisible();
  await expect(root).toHaveAttribute("data-effects", /surface-enter/);
  await page.setViewportSize({ width: 375, height: 750 });
  const toggle = page.getByRole("button", { name: "Open navigation" });
  const captions = page.getByRole("switch", { name: "Captions across tabs" });
  const thumb = captions.locator(".switch-track");
  await expect(thumb).toBeVisible();
  await captions.hover();
  await page.mouse.down();
  await expect
    .poll(() => thumb.evaluate((el) => getComputedStyle(el, "::before").scale))
    .toBe("1.35 0.84");
  await page.mouse.up();
  await expect(captions).not.toBeChecked();
  await captions.press("Space");
  await expect(captions).toBeChecked();
  await toggle.click();
  await expect(root).toHaveAttribute("data-drawer", "opening");
  await expect(page.getByRole("dialog")).toHaveCSS(
    "transition-property",
    /clip-path/,
  );
  await expect(page.getByRole("dialog")).toBeInViewport({ ratio: 1 });
  await page.keyboard.press("Escape");
  await expect(root).toHaveAttribute("data-drawer", "closing");
  await expect(toggle).toBeFocused();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect
    .poll(() =>
      thumb.evaluate(
        (el) => getComputedStyle(el, "::before").transitionDuration,
      ),
    )
    .toBe("0s");
  await page.evaluate(() => {
    document.documentElement.dataset.effects = "";
    document.documentElement.dataset.drawer = "";
  });
  await toggle.click();
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(root).toHaveAttribute("data-effects", "");
  await expect(root).toHaveAttribute("data-drawer", "");
  const grid = page.getByRole("button", { name: "Grid view" });
  await grid.hover();
  await page.mouse.down();
  await expect(grid).toHaveCSS("translate", "none");
  await expect(grid).toHaveCSS("transform", "none");
  await page.mouse.up();
});

test("theme surfaces keep contrast, icons and navigation usable in short viewports", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await enter(page);
  const appearance = page.locator(".appearance");
  const desk = page.locator(".desk");
  for (const theme of ["dark", "light"]) {
    const ratios = await desk.evaluate((el) => {
      const style = getComputedStyle(el);
      const ctx = document.createElement("canvas").getContext("2d")!;
      const luminance = (...tokens: string[]) => {
        for (const token of tokens) {
          ctx.fillStyle = style.getPropertyValue("--" + token);
          ctx.fillRect(0, 0, 1, 1);
        }
        const [r, g, b] = Array.from(
          ctx.getImageData(0, 0, 1, 1).data,
          (value) => {
            const c = value / 255;
            return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
          },
        );
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
      };
      const ratio = (a: number, b: number) =>
        (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      const panel = luminance("panel");
      return {
        palette: style.getPropertyValue("--accent"),
        text: Math.min(
          ...["ink", "muted", "accent", "mint", "blue", "danger"].map((t) =>
            ratio(panel, luminance(t)),
          ),
        ),
        primary: ratio(luminance("accent"), luminance("on-accent")),
        field: ratio(panel, luminance("panel", "field-line")),
      };
    });
    expect(ratios.palette).toContain("oklch");
    expect(ratios.text).toBeGreaterThanOrEqual(4.5);
    expect(ratios.primary).toBeGreaterThanOrEqual(4.5);
    expect(ratios.field).toBeGreaterThanOrEqual(3);
    await expect(page.locator(".side")).toHaveCSS("border-right-color", /\//);
    await expect(page.locator(".topbar")).not.toHaveCSS("box-shadow", "none");
    await expect(appearance.locator("svg").first()).toHaveCSS(
      "transition-property",
      /filter/,
    );
    if (theme === "dark") {
      await appearance.click();
      await expect(appearance).toHaveAccessibleName("Switch to dark mode");
      await expect(appearance.locator("svg").last()).toHaveCSS("opacity", "1");
    }
  }
  await page.setViewportSize({ width: 1100, height: 420 });
  const nav = page.getByRole("navigation");
  const fade = () => nav.evaluate((el) => getComputedStyle(el).maskImage);
  await expect.poll(fade).toContain("100% - 18px");
  await nav.evaluate((el) => (el.scrollTop = el.scrollHeight));
  await expect.poll(fade).not.toContain("100% - 18px");
  await expect.poll(fade).toContain("18px");
  await page.getByRole("link", { name: "Settings" }).focus();
  await expect(nav).toHaveCSS("mask-image", "none");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(appearance.locator("svg").first()).toHaveCSS(
    "transition-duration",
    "0s",
  );
  await page.setViewportSize({ width: 375, height: 420 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  const drawer = page.getByRole("dialog");
  const settings = drawer.getByRole("link", { name: "Settings" });
  await settings.focus();
  for (const height of [420, 320]) {
    await page.setViewportSize({ width: 375, height });
    await expect(drawer).toHaveCSS("height", height + "px");
    await expect(settings).toBeFocused();
    await expect(settings).toBeInViewport({ ratio: 1 });
  }
});

test("wordmark decodes, theme wipes and stacked confirmations pause on focus", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.addInitScript(() => {
    document.addEventListener("animationstart", (e) => {
      if (["decode", "theme-wipe", "toast-enter"].includes(e.animationName))
        document.documentElement.dataset.motion =
          (document.documentElement.dataset.motion ?? "") +
          e.animationName +
          " ";
    });
  });
  await enter(page);
  const root = page.locator("html");
  await page.getByRole("link", { name: "AI Media Indexer" }).hover();
  await expect(root).toHaveAttribute("data-motion", /decode/);
  await page
    .getByRole("button", { name: "Switch to light mode" })
    .press("Enter");
  await expect(root).toHaveAttribute("data-motion", /theme-wipe/);
  await expect(root).toHaveAttribute("data-theme", "light");
  await page.getByRole("switch", { name: "Captions across tabs" }).click();
  const stack = page.locator(".toast-stack");
  await expect(stack).toContainText("Light mode");
  await expect(stack).toContainText("Captions off");
  await expect(root).toHaveAttribute("data-motion", /toast-enter/);
  const dismiss = stack.getByRole("button");
  await dismiss.last().focus();
  await expect(dismiss).toHaveCount(1, { timeout: 7000 });
  await expect(dismiss).toBeFocused();
  await dismiss.press("Enter");
  await expect(dismiss).toHaveCount(0);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await root.evaluate((el) => delete el.dataset.motion);
  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(root).toHaveAttribute("data-theme", "dark");
  await expect(stack).toContainText("Dark mode");
  await expect(root).not.toHaveAttribute("data-motion", /.+/);
});

test("expired sessions clear the workspace even when the event stream is down", async ({
  page,
}) => {
  await enter(page);
  await page.clock.install();
  const deadline = await page.evaluate(() =>
    new Date(Date.now() + 60000).toISOString(),
  );
  await page.route("**/events", (r) => r.fulfill({ status: 204 }));
  await page.route("**/auth/config", (r) =>
    r.fulfill({ json: { mode: "oidc" } }),
  );
  let checks = 0;
  await page.route("**/api/v1/session", async (route) => {
    if (checks++) return route.fulfill({ status: 401 });
    const response = await route.fetch();
    return route.fulfill({
      json: { ...(await response.json()), expires_at: deadline },
    });
  });
  await page.reload();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await page.clock.fastForward(61000);
  await expect(page.getByText("Sign in with your organization")).toBeVisible();
  await expect(page.getByRole("navigation")).toHaveCount(0);
  await expect(page.getByText("Dashboard")).toHaveCount(0);
  expect(checks).toBe(2);
});

test("dashboard checks the session immediately and loads other screens on demand", async ({
  page,
}) => {
  const requests: string[] = [];
  page.on("request", (request) =>
    requests.push(new URL(request.url()).pathname),
  );
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/v1/auth/config", async (route) => {
    await wait;
    await route.continue();
  });
  await page.goto("/");
  try {
    await expect.poll(() => requests.includes("/api/v1/session")).toBe(true);
    expect(requests).not.toContain("/api/v1/local/session");
    await expect(page.getByRole("navigation")).toHaveCount(0);
  } finally {
    release();
  }
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  const secondary = () =>
    requests.filter((url) =>
      /\/(Ask|Queue|ImportWizard|Settings|Permissions)\.tsx$/.test(url),
    );
  expect(secondary()).toEqual([]);
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await expect.poll(secondary).toEqual(["/src/features/jobs/Queue.tsx"]);
});

test("full player Back restores the exact results and scroll without replaying a search", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Search", exact: true }).click();
  const recording = page.getByRole("combobox", {
    name: "Recording",
    exact: true,
  });
  const id = await recording
    .locator("option")
    .filter({ hasText: "lantern.mp4" })
    .first()
    .getAttribute("value");
  const url = page.url() + "?source=" + id;
  await page.goto(url);
  let searches = 0;
  await page.route("**/search", (route) => {
    searches++;
    return route.fulfill({
      json: {
        state: "complete",
        citations: [],
        items: Array.from({ length: 12 }, (_, i) => ({
          id: String(i),
          video_id: id,
          title: "lantern.mp4",
          language: "en",
          start_ms: i * 1000,
          end_ms: i * 1000 + 700,
          excerpt: "Result " + i,
        })),
      },
    });
  });
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill("browse the results");
  await query.press("Enter");
  const hits = page.getByRole("link", { name: /Play moment in/ });
  await expect(hits).toHaveCount(12);
  for (const i of [8, 9]) {
    // A link near the bottom edge can be visible but still scroll when
    // clicked. Center it after the search bar has docked, then measure.
    await page
      .locator(".search-page")
      .evaluate((node) =>
        Promise.all(
          node.getAnimations().map((animation) => animation.finished),
        ),
      );
    await hits
      .nth(i)
      .evaluate((node) =>
        node.scrollIntoView({ block: "center", behavior: "instant" }),
      );
    await expect(hits.nth(i)).toBeInViewport({ ratio: 1 });
    const y = await page.evaluate(() => window.scrollY);
    expect(y).toBeGreaterThan(100);
    // Playwright can realign the link on a click retry during animation.
    // Keep the measured position fixed all the way into the preview.
    await hits.nth(i).click({ scroll: "none" });
    const preview = page.getByRole("dialog", { name: "Clip preview" });
    await expect(preview).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(y);
    await preview.getByRole("link", { name: "Open recording" }).click();
    await expect(
      page.getByRole("heading", { name: "Review moment" }),
    ).toBeVisible();
    const validation = page.waitForResponse("**/api/v1/session", {
      timeout: 5000,
    });
    if (i === 8) await page.goBack();
    else await page.getByRole("link", { name: "Back to search" }).click();
    await validation;
    await expect(page).toHaveURL(url);
    await expect(hits).toHaveCount(12);
    await expect(query).toHaveValue("browse the results");
    expect(searches).toBe(1);
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(y);
  }
  await query.fill("different terms");
  await expect(hits).toHaveCount(0);
  await query.press("Enter");
  await expect(hits).toHaveCount(12);
  expect(searches).toBe(2);
});

test("failed history revalidation removes the previous library and navigation", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await expect(page.getByLabel("Search subtitles")).toBeVisible();
  await page.route("**/api/v1/session", (route) =>
    route.fulfill({ status: 503 }),
  );
  await page.goBack();
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  await expect(page.getByLabel("Library", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("navigation")).toHaveCount(0);
});

test("the workspace opens once and keeps late results out of another library", async ({
  page,
}) => {
  let sessions = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/local/session")) sessions++;
  });
  await page.goto("/");
  const library = page.getByLabel("Library", { exact: true });
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByText("Enter studio")).toHaveCount(0);
  await expect(page.getByLabel("Fixture role")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Sign out" })).toHaveCount(0);
  const studio = await library.inputValue();
  let release!: () => void;
  const wait = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/videos", async (route) => {
    if (route.request().url().includes(studio)) return route.continue();
    await wait;
    await route
      .fulfill({
        json: {
          items: [{ id: "old", title: "Obsolete record", duration_ms: 300 }],
        },
      })
      .catch(() => {});
  });
  const pending = page.waitForRequest(
    (r) => r.url().endsWith("/videos") && !r.url().includes(studio),
  );
  await library.selectOption({ label: "Workshop" });
  await pending;
  await library.selectOption({ label: "Studio" });
  release();
  await expect(library).toHaveValue(studio);
  await expect(page.getByText("Obsolete record")).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  expect(sessions).toBe(1);
});
test("organization login cannot fall through to the synthetic account", async ({
  page,
}) => {
  let synthetic = false;
  await page.route("**/auth/config", (r) =>
    r.fulfill({ json: { mode: "oidc" } }),
  );
  await page.route("**/local/session", (r) => {
    synthetic = true;
    return r.abort();
  });
  await page.goto("/");
  await expect(page.getByText("Sign in with your organization")).toBeVisible();
  expect(synthetic).toBe(false);
});
test("dashboard and library selection fit narrow screens", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  for (const width of [320, 820, 1340]) {
    await page.setViewportSize({ width, height: 800 });
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width);
    await page.screenshot({
      path: "../../.local/screens/dashboard-" + width + ".png",
    });
  }
});
test("the health indicator and workspace recover when the API returns", async ({
  page,
}) => {
  let offline = true;
  for (const path of ["**/health/live", "**/api/v1/auth/config"]) {
    await page.route(path, (route) =>
      offline ? route.fulfill({ status: 502, body: "" }) : route.continue(),
    );
  }
  await page.goto("/");
  await expect(page.getByText("API unavailable")).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  offline = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("API online")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
});

test("theme, desktop rail, mobile drawer and viewer access", async ({
  page,
}) => {
  await page.route(/\/api\/v1\/(local\/)?session$/, async (route) => {
    const response = await route.fetch();
    if (!response.ok()) return route.fulfill({ response });
    const data = await response.json();
    await route.fulfill({
      response,
      json: {
        ...data,
        memberships: [
          { ...data.memberships[0], role: "viewer", actions: ["read"] },
        ],
      },
    });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(
    page.getByLabel("Library", { exact: true }).locator("option"),
  ).toHaveCount(1);
  await page.getByRole("button", { name: "Collapse navigation" }).click();
  await expect(
    page.getByRole("link", { name: "Search", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Ingest media")).toHaveCount(0);
  await page.getByRole("button", { name: "Expand navigation" }).click();
  await page.setViewportSize({ width: 320, height: 780 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page
    .getByRole("navigation")
    .getByRole("link", { name: "Search", exact: true })
    .click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByLabel("Search subtitles")).toBeVisible();
});

test("Back and Forward restore each view after session validation, never across libraries", async ({
  page,
}) => {
  await page.goto("/");
  const recordings = page.getByLabel("Filter recordings");
  await recordings.fill("lantern");
  await page.getByRole("button", { name: "Grid view" }).click();
  await page.getByRole("link", { name: "Search", exact: true }).click();
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  const query = page.getByRole("textbox", { name: "Search subtitles" });
  await query.fill('"Blue Lantern"');
  await query.press("Enter");
  await expect(page.locator(".match-card").first()).toBeVisible();
  await page.getByRole("link", { name: "Graph", exact: true }).click();
  await expect(page.locator(".match-card")).toHaveCount(0);
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(
    "**/api/v1/session",
    async (route) => {
      await pending;
      await route.continue();
    },
    { times: 1 },
  );
  const verifying = page.waitForRequest("**/api/v1/session", { timeout: 8000 });
  await page.goBack();
  await verifying;
  await expect(query).toHaveCount(0);
  release();
  await expect(query).toHaveValue('"Blue Lantern"');
  await expect(page.locator(".match-card").first()).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Transcript", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await page.goBack();
  await expect(recordings).toHaveValue("lantern");
  await expect(page.getByRole("button", { name: "Grid view" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.goForward();
  await expect(query).toHaveValue('"Blue Lantern"');
  await query.fill("private draft");
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await page.goBack();
  await expect(query).toHaveValue("private draft");
  expect(
    await page.evaluate(() =>
      JSON.stringify([
        history.state,
        localStorage,
        sessionStorage,
        location.href,
      ]),
    ),
  ).not.toContain("private draft");
  await page
    .getByLabel("Library", { exact: true })
    .selectOption({ label: "Workshop" });
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await page.goBack();
  await expect(query).toHaveValue("");
});
test("return to the same paused playhead and transcript filter", async ({
  page,
}) => {
  await page.goto("/");
  await page
    .getByRole("link", { name: /lantern.mp4/ })
    .first()
    .click();
  const filter = page.getByLabel("Filter transcript");
  await filter.fill("blue");
  await page
    .getByRole("button", { name: /Blue Lantern/ })
    .first()
    .click();
  await expect(page.locator("video").first()).toHaveJSProperty(
    "currentTime",
    4,
  );
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await page.goBack();
  await expect(filter).toHaveValue("blue");
  await expect(page.locator("video").first()).toHaveJSProperty(
    "currentTime",
    4,
  );
  await expect(page.locator("video").first()).toHaveJSProperty("paused", true);
});

test("restore scrolling after the list arrives, and a tracking draft without its approval", async ({
  page,
}) => {
  await page.goto("/");
  await page
    .getByRole("link", { name: "Tracking & masks", exact: true })
    .click();
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await button("Center box").click();
  await page.getByLabel("Track name").fill("Draft mask");
  await page.getByLabel("Direction").selectOption("back");
  const approval = page.getByRole("checkbox", {
    name: /approve local masking/,
  });
  await approval.check();
  const fixture = await page.getByLabel("Source recording").inputValue();
  await page.route("**/videos/list-*/playback", (route) =>
    route.continue({
      url: route
        .request()
        .url()
        .replace(/list-\d+/, fixture),
    }),
  );
  await page.route("**/videos", async (route) => {
    const response = await route.fetch();
    const { items } = await response.json();
    await route.fulfill({
      response,
      json: {
        items: Array.from({ length: 32 }, (_, i) => ({
          ...items[0],
          id: "list-" + i,
          title: "Recording " + i,
        })),
      },
    });
  });
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Recording 31", exact: true }),
  ).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, 620));
  const y = await page.evaluate(() => window.scrollY);
  expect(y).toBeGreaterThan(500);
  await page.getByRole("link", { name: "Jobs", exact: true }).click();
  await page.goBack();
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(y);
  await page.unroute("**/videos");
  await page.goBack();
  await expect(page.getByLabel("Track name")).toHaveValue("Draft mask");
  await expect(page.getByLabel("Direction")).toHaveValue("back");
  await expect(page.locator(".selection-rect")).toBeVisible();
  await expect(approval).not.toBeChecked();
});
