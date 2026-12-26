import { test } from "@playwright/test";
import { indexFixture } from "./studio";
test("smoke through the running services", () => {
  test.setTimeout(90000);
  indexFixture();
});
