import { test } from "@playwright/test";
import { execFileSync } from "node:child_process";
test("smoke through the running services", () => {
  test.setTimeout(90000);
  execFileSync(
    "uv",
    [
      "run",
      "python",
      "-m",
      "tools.dev",
      "smoke",
      "--base",
      "http://127.0.0.1:18000",
    ],
    { cwd: "../..", stdio: "inherit", timeout: 80000 },
  );
});
