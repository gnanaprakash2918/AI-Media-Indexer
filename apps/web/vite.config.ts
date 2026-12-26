import react from "@vitejs/plugin-react";
import { diagnostics, logger } from "./devDiagnostics.ts";
import { defineConfig } from "vitest/config";
// Keep the interactive API separate from the browser-test server and common dev ports.
const target = process.env.API_URL ?? "http://127.0.0.1:18001";
export default defineConfig({
  cacheDir: process.env.INDEXER_BROWSER_TEST
    ? "node_modules/.vite-testing"
    : undefined,
  customLogger: logger,
  plugins: [react(), diagnostics],
  server: { proxy: { "/api": target, "/health": target } },
  test: { include: ["src/**/*.test.{ts,tsx}"], environment: "jsdom" },
});
