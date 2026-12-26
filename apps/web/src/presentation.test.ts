import { it, expect } from "vitest";
import regions from "../../../tests/gold/presentation.json";
import { firstTick } from "./features/review/clock";
it("orders VFR B-frames separately at discontinuities", () => {
  for (const r of regions) {
    const origin = BigInt(r.present[0]);
    const elapsed = r.decode
      .map((t) => BigInt(t) - origin)
      .sort((a, b) => Number(a - b));
    expect(elapsed.map((ms) => firstTick(ms, origin, 1n, 1000n))).toEqual(
      r.present.map(BigInt),
    );
  }
});
