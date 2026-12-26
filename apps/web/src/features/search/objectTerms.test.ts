import { expect, test } from "vitest";
import { objectTerms, lookupUrl } from "./objectTerms";

test("offers only short local clues and discards contact and path-like text", () => {
  expect(objectTerms("clock", "New watch ORBIT 73 here")).toEqual([
    "clock",
    "ORBIT 73",
  ]);
  expect(objectTerms(undefined, "Model XR-450")).toEqual(["XR-450"]);
  for (const line of [
    "MIRA@example.com",
    "D:\\SHOP\\XR-400",
    "CALL 9123456789",
    "https://STORE.com",
    "Meeting at home",
  ])
    expect(objectTerms(undefined, line)).toEqual([]);
});
test("only the reviewed terms go to a fixed public destination", () => {
  expect(lookupUrl("  ")).toBeUndefined();
  expect(lookupUrl("X".repeat(101))).toBeUndefined();
  const url = new URL(lookupUrl(" green  & blue + 鏡 #3")!);
  expect(url.origin).toBe("https://duckduckgo.com");
  expect([...url.searchParams]).toEqual([["q", "green & blue + 鏡 #3"]]);
});
