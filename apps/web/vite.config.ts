import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
const target = process.env.API_URL ?? "http://127.0.0.1:8000";
export default defineConfig({
  cacheDir: process.env.INDEXER_BROWSER_TEST
    ? "node_modules/.vite-testing"
    : undefined,
  plugins: [react()],
  server: { proxy: { "/api": target, "/health": target } },
  test: { include: ["src/**/*.test.{ts,tsx}"], environment: "jsdom" },
});
