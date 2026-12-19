import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 60000,
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  use: { baseURL: "http://127.0.0.1:15173" },
  webServer: [
    {
      command: "uv run python -m indexer.worker",
      cwd: "../..",
      wait: { stdout: /Worker ready/ },
      timeout: 90000,
    },
    {
      command:
        "uv run uvicorn indexer.api.main:app --no-proxy-headers --host 127.0.0.1 --port 18000",
      cwd: "../..",
      env: { AUTH_MODE: "local" },
      url: "http://127.0.0.1:18000/health/live",
      timeout: 90000,
    },
    {
      command:
        "npm run dev -- --host 127.0.0.1 --port 15173 --strictPort --bypass-lock",
      env: { API_URL: "http://127.0.0.1:18000", INDEXER_BROWSER_TEST: "1" },
      url: "http://127.0.0.1:15173",
      timeout: 90000,
    },
  ],
});
