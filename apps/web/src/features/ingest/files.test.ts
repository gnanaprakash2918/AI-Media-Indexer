import { test, expect } from "vitest";
import { pairFiles } from "./files";
test("a folder batch pairs one SRT in the same directory, refuses ambiguous names and skips unrelated files", () => {
  const file = (webkitRelativePath: string) =>
    ({ webkitRelativePath, name: webkitRelativePath.split("/").pop() }) as File;
  const pairs = pairFiles(
    [
      "a/reel.mp4",
      "b/reel.mp4",
      "a/reel.SRT",
      "b/notes.txt",
      "other.mov",
      "other.wav",
      "other.srt",
    ].map(file),
  );
  expect(pairs.map((p) => p.subtitle?.webkitRelativePath)).toEqual([
    "a/reel.SRT",
    undefined,
    undefined,
    undefined,
  ]);
  expect(pairs.map((p) => p.ambiguous)).toEqual([false, false, true, true]);
});
