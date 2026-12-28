import { expect, it } from "vitest";
import { ranked } from "./resultOrder";
import type { Explanation } from "./EvidenceScore";

it("preserves the server's ordering of near-tied visual events across pages", () => {
  const rows = [
    { ...hit("leader", 1, 0.195), visual_group: 0 },
    { ...hit("return", 1, 0.192), visual_group: 1 },
    { ...hit("repeat", 1, 0.194), visual_group: 0 },
  ];
  for (const row of rows) row.explanation.metric = "similarity";
  expect(ranked(rows).map((h) => h.id)).toEqual(["leader", "return", "repeat"]);
});

function hit(
  id: string,
  confidence: number,
  score: number,
  secondPass?: number,
) {
  const explanation: Explanation = {
    confidence,
    score,
    metric: "fusion",
    reason: "terms",
    signals: [],
    votes: [],
  };
  if (secondPass !== undefined)
    explanation.rerank = { method: "signals", prior: 1, score: secondPass };
  return { id, explanation };
}

it("sorts by confidence then second-pass relevance without changing the stored response", () => {
  const rows = [
    hit("a", 1, 0.9, 1),
    hit("b", 2, 0.8, 0.1),
    hit("c", 2, 0.1, 0.6),
    hit("d", 3, 0),
  ];
  expect(ranked(rows).map((h) => h.id)).toEqual(["d", "c", "b", "a"]);
  expect(rows.map((h) => h.id)).toEqual(["a", "b", "c", "d"]);
});

it.each([false, true])(
  "keeps Qwen comparisons ahead of incomparable scores within their evidence level (context %s)",
  (context) => {
    const rows = [
      hit("first", 1, 0.04, 0.12),
      hit("second", 1, 0.09, 0),
      hit("uncompared", 1, 0.9, 0.99),
      hit("verified", 3, 1),
    ];
    rows[0].explanation.rerank!.vision = 0.12;
    rows[1].explanation.rerank!.vision = 0;
    if (context) {
      rows[0].explanation.rerank!.joint = 0.12;
      rows[1].explanation.rerank!.joint = 0;
    }
    expect(ranked(rows).map((h) => h.id)).toEqual([
      "verified",
      "first",
      "second",
      "uncompared",
    ]);
    expect(ranked(rows.slice(1, 3)).map((h) => h.id)).toEqual([
      "second",
      "uncompared",
    ]);
  },
);

it("retains stable ties and puts unavailable confidence after measured zero", () => {
  const rows = [
    { id: "unknown", explanation: undefined },
    hit("b", 1, 0.1),
    hit("c", 0, 1),
    hit("a", 1, 0.1),
  ];
  expect(ranked(rows).map((h) => h.id)).toEqual(["b", "a", "c", "unknown"]);
});

it("keeps backend relevance order for tied candidates on different score scales", () => {
  const rows = [
    hit("fused", 1, 0.01),
    hit("similar", 1, 0.99),
    hit("checked", 3, 1),
  ];
  rows[1].explanation.metric = "similarity";
  expect(ranked(rows).map((h) => h.id)).toEqual([
    "checked",
    "fused",
    "similar",
  ]);
});
