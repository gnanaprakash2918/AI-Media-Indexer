import { describe, it, expect, afterEach, vi } from "vitest";
import {
  clipBounds,
  readContext,
  saveContext,
  validSeconds,
  matchEnd,
  matchAt,
  groupFrames,
} from "./clipBounds";

const cue = { start_ms: 4000, end_ms: 5300 };
const frame = { start_ms: 4000, clip_start_ms: 2000, end_ms: 8000 };
const context = { before: 2, after: 2 };
const defaults = { before: 5, after: 5 };
const none = { before: 0, after: 0 };

describe("Clip previews", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it("uses five seconds by default and saves the two sides independently", () => {
    expect(readContext()).toEqual(defaults);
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
    for (let i = 0; i < 3; i++) expect(readContext()).toEqual(defaults);
    expect([60, 0.001, 0].every(validSeconds)).toBe(true);
    expect(
      [Infinity, NaN, -0.5, 60.001, 0.0001, "", null].some(validSeconds),
    ).toBe(false);
  });

  it("targets the measured frame within a half-open evidence interval", () => {
    expect(matchAt({ ...cue, frame_ms: 5189 })).toBe(5189);
    for (const frame_ms of [3999, 5300, 4100.5, NaN])
      expect(matchAt({ ...cue, frame_ms })).toBe(4000);
  });

  it("plays close samples together while retaining the top anchor, separate recordings and later occurrences", () => {
    const sample = (at: number, video_id = "a") => ({
      video_id,
      start_ms: at,
      match_end_ms: at,
      end_ms: at + 4000,
    });
    const rows = [
      sample(6000),
      sample(1500),
      sample(6000, "b"),
      sample(10000),
      sample(14000),
      sample(6000),
    ];
    const clips = groupFrames(rows);
    expect(clips.map((h) => [h.video_id, matchAt(h), matchEnd(h)])).toEqual([
      ["a", 6000, 6000],
      ["b", 6000, 6000],
      ["a", 14000, 14000],
    ]);
    expect(clipBounds(clips[0], context, 20000)).toEqual({
      start: 0,
      end: 12000,
    });
    expect(clipBounds(clips[0], none, 20000)).toEqual({
      start: 1500,
      end: 10000,
    });
    expect(rows[0]).toEqual(sample(6000));
    expect(
      groupFrames([
        { ...cue, video_id: "a" },
        { ...cue, video_id: "a", end_ms: 5800 },
      ]),
    ).toHaveLength(2);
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

  it("keeps rapid returns separate across event boundaries, even on the same page", () => {
    const frame = (start_ms: number, visual_group: number) => ({
      video_id: "one",
      start_ms,
      end_ms: start_ms,
      visual_group,
    });
    const clips = groupFrames([
      frame(800, 1),
      frame(100, 0),
      frame(1700, 2),
      frame(820, 1),
    ]);
    expect(clips.map((h) => h.start_ms)).toEqual([800, 100, 1700]);
    expect(clipBounds(clips[0], none, 2000)).toEqual({ start: 800, end: 820 });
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
