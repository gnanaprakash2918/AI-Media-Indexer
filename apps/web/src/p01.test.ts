import { expect, it } from "vitest";
import clocks from "../../../tests/gold/clocks.json";
import {
  firstTick,
  formatElapsed,
  parseElapsed,
} from "./features/review/clock";
it("shares exact source ticks and unbounded hours", () => {
  for (const [origin, num, den, ms, expected] of clocks)
    expect(
      firstTick(BigInt(ms), BigInt(origin), BigInt(num), BigInt(den)),
    ).toEqual(BigInt(expected));
  expect(formatElapsed(parseElapsed("99:59:59.9996"))).toBe("100:00:00.000");
  expect(() => parseElapsed("00:99:00.000")).toThrow();
});
