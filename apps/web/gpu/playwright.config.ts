import base from "../playwright.config";
import { defineConfig } from "@playwright/test";
export default defineConfig({
  ...base,
  testDir: ".",
  timeout: 120000,
  webServer: (Array.isArray(base.webServer) ? base.webServer : []).map(
    (entry) => ({
      ...entry,
      cwd: entry.cwd ? "../" + entry.cwd : "..",
      env: { ...entry.env, LOCAL_RETRIEVAL: "true" },
    }),
  ),
});
