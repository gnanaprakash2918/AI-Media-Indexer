import { expect, test } from "vitest";
import type { Client } from "../../api/client";
import { relatedSections, type Results } from "./Related";

test("a caption with one frame cannot hide another occurrence inside its interval", () => {
  const base = { video_id: "one", title: "Clip", end_ms: 3500 };
  const result: Results = {
    items: [
      {
        ...base,
        start_ms: 0,
        visual_group: 0,
        rank_score: 1 / 61,
        matches: {
          frame: { at: 100, score: 0.4 },
          transcript: { at: 0, score: 0.6 },
        },
      },
    ],
    missing: [],
    visual: {
      frame_count: 3,
      items: [100, 800, 1700].map((start_ms, visual_group) => ({
        ...base,
        start_ms,
        clip_start_ms: 0,
        visual_group,
        score: 0.4,
      })),
    },
  };
  for (const individualFrames of [false, true]) {
    const related = relatedSections({
      api: {} as Client,
      root: "",
      language: "en",
      result,
      individualFrames,
    });
    expect(
      related.sections.find((s) => s.name === "visual")?.levels,
    ).toHaveLength(2);
  }
});

test("partial caption evidence stays visible without frames or embeddings", () => {
  const hit = {
    video_id: "a",
    title: "Ferry",
    start_ms: 20,
    end_ms: 300,
    excerpt: "The ferry leaves at noon.",
    rank_score: 1 / 61,
    matches: { bm25: { at: 20, score: 2.3, rank: 1 } },
  };
  const result: Results = { items: [hit], missing: ["multilingual"] };
  const related = relatedSections({
    api: {} as Client,
    root: "",
    language: "en",
    result,
  });
  expect(related.scenes).toEqual([hit]);
});
