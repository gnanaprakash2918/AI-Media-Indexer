import react from "@vitejs/plugin-react";
import { diagnostics, logger } from "./devDiagnostics.ts";
import { defineConfig } from "vitest/config";
// Keep the interactive API separate from the browser-test server and common dev ports.
const target = process.env.API_URL ?? "http://127.0.0.1:18001";
let publicOrigin = "";
export default defineConfig({
  cacheDir: process.env.INDEXER_BROWSER_TEST
    ? "node_modules/.vite-testing"
    : undefined,
  customLogger: logger,
  plugins: [
    react(),
    diagnostics,
    {
      name: "studio-preview",
      configResolved({ env }) {
        // Never put a workspace path, query or credentials in a share card.
        publicOrigin = "";
        if (!env.VITE_PUBLIC_ORIGIN) return;
        const url = new URL(env.VITE_PUBLIC_ORIGIN);
        if (!["http:", "https:"].includes(url.protocol))
          throw new Error("VITE_PUBLIC_ORIGIN requires HTTP or HTTPS");
        publicOrigin = url.origin;
      },
      transformIndexHtml(html) {
        return html.replaceAll(
          'content="/studio-card.png"',
          `content="${publicOrigin}/studio-card.png"`,
        );
      },
    },
  ],
  server: { proxy: { "/api": target, "/health": target } },
  test: { include: ["src/**/*.test.{ts,tsx}"], environment: "jsdom" },
});
