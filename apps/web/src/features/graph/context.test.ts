import { expect, it } from "vitest";
import { buildGraph, neighborhood, layout, type Evidence } from "./context";

const sample: Evidence = {
  id: "a",
  video_id: "one",
  title: "Same.mp4",
  language: "en",
  text: "Shared phrase",
  version: 0,
  start_ms: 4000,
  end_ms: 5300,
};

it("joins exact quotes by language without merging sources or repeated cues", () => {
  const graph = buildGraph([
    sample,
    sample,
    { ...sample, id: "b", video_id: "two" },
    { ...sample, id: "c", language: "ta" },
  ]);
  expect(graph.nodes.filter((n) => n.kind === "video")).toHaveLength(2);
  expect(graph.nodes.filter((n) => n.kind === "phrase")).toHaveLength(2);
  expect(graph.links).toHaveLength(6);
  expect(
    neighborhood(graph, "phrase:a", 1)
      .nodes.map((n) => n.id)
      .sort(),
  ).toEqual(["cue:a", "cue:b", "phrase:a"]);
  expect(
    neighborhood(graph, "phrase:a", 2)
      .nodes.map((n) => n.id)
      .sort(),
  ).toEqual(["cue:a", "cue:b", "phrase:a", "video:one", "video:two"]);
});
it("keeps a stable layout, terminates on cycles and handles no evidence", () => {
  const rows = [
    sample,
    { ...sample, id: "b" },
    { ...sample, id: "c", text: "New cue" },
  ];
  const first = buildGraph(rows);
  const before = JSON.stringify(first);
  const coords = (graph: typeof first) =>
    layout(graph).nodes.map((n) => [n.id, n.x, n.y]);
  expect(coords(first)).toEqual(coords(buildGraph([...rows].reverse())));
  expect(neighborhood(first, "video:one", 2).nodes).toHaveLength(6);
  expect(JSON.stringify(first)).toBe(before);
  expect(buildGraph([])).toEqual({ nodes: [], links: [] });
});
