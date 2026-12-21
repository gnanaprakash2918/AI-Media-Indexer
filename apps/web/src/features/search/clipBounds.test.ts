import { describe, it, expect, afterEach, vi } from "vitest";
import {
  clipBounds,
  readContext,
  saveContext,
  validSeconds,
  matchEnd,
} from "./clipBounds";

const cue = { start_ms: 4000, end_ms: 5300 };
const frame = { start_ms: 4000, clip_start_ms: 2000, end_ms: 8000 };
const context = { before: 2, after: 2 };
const none = { before: 0, after: 0 };

describe("Clip previews", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it("uses two seconds by default and saves the two sides independently", () => {
    expect(readContext()).toEqual(context);
    const custom = { before: 0, after: 0.125 };
    saveContext(custom);
    expect(readContext()).toEqual(custom);
    expect(clipBounds(cue, readContext(), 8000)).toEqual({
      start: 4000,
      end: 5425,
    });
  });

  it("falls back safely when preferences are corrupt or unavailable", () => {
    const read = vi.spyOn(Storage.prototype, "getItem");
    read
      .mockReturnValueOnce("{")
      .mockReturnValueOnce('{"before":1,"after":-5}')
      .mockImplementationOnce(() => {
        throw new Error("disabled");
      });
    for (let i = 0; i < 3; i++) expect(readContext()).toEqual(context);
    expect([60, 0.001, 0].every(validSeconds)).toBe(true);
    expect(
      [Infinity, NaN, -0.5, 60.001, 0.0001, "", null].some(validSeconds),
    ).toBe(false);
  });

  it("clips context at both ends, keeping evidence and subsecond precision", () => {
    const hit = { start_ms: 8, end_ms: 222 };
    expect(clipBounds(hit, context, 320)).toEqual({ start: 0, end: 320 });
    expect(clipBounds(hit, none, 320)).toEqual({ start: 8, end: 222 });
    const hour120 = 120 * 3600 * 1000;
    expect(
      clipBounds(
        { start_ms: hour120, end_ms: hour120 + 93 },
        { before: 1.001, after: 0.999 },
        hour120 + 3000,
      ),
    ).toEqual({ start: hour120 - 1001, end: hour120 + 1092 });
  });

  it("does not stack frame padding and can stop on a single frame", () => {
    expect(clipBounds(frame, context, 10000)).toEqual({
      start: 2000,
      end: 6000,
    });
    expect(clipBounds({ ...frame, match_end_ms: 4000 }, none, 10000)).toEqual({
      start: 4000,
      end: 4000,
    });
    expect(matchEnd({ ...frame, match_end_ms: 0, start_ms: 0 })).toBe(0);
  });

  it("uses the second event's end for sequences, including ones at the file edge", () => {
    const pair = {
      start_ms: 1500,
      clip_start_ms: 500,
      then: { at: 4000 },
      end_ms: 5500,
    };
    expect(matchEnd(pair)).toBe(4000);
    expect(
      clipBounds(
        { ...pair, match_end_ms: 5250 },
        { before: 0.5, after: 0.125 },
        5500,
      ),
    ).toEqual({ start: 1000, end: 5375 });
  });

  it("declines invalid evidence instead of padding it into a playable result", () => {
    expect(clipBounds(cue, context, 5000)).toBeNull();
    expect(clipBounds(cue, context, NaN)).toBeNull();
    for (const start_ms of [-1, NaN, 0.5, 6000])
      expect(clipBounds({ ...cue, start_ms }, context, 6000)).toBeNull();
  });
});
