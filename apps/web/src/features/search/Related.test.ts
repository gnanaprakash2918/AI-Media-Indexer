import { expect, test } from "vitest";
import type { Client } from "../../api/client";
import { relatedSections, type Results } from "./Related";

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
