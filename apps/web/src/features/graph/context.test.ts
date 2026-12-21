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

it("joins overlapping tracks in one recording without assigning identity", () => {
  const face = {
    ...sample,
    id: "f",
    channel: "face" as const,
    text: "Face 1",
    track_id: "1",
  };
  const voice = {
    ...sample,
    id: "v",
    channel: "voice" as const,
    text: "Voice 1",
    track_id: "1",
  };
  const graph = buildGraph([
    sample,
    face,
    voice,
    { ...face, id: "elsewhere", video_id: "two" },
    { ...voice, id: "later", start_ms: sample.end_ms, end_ms: 6000 },
    { ...sample, id: "sign", channel: "ocr", track_id: "sign" },
    { ...sample, id: "same", channel: "sound", track_id: "1" },
    { ...sample, id: "clock", channel: "object", track_id: "1" },
  ]);
  expect(graph.nodes.filter((n) => n.kind === "face")).toHaveLength(2);
  expect(graph.nodes.filter((n) => n.kind === "voice")).toHaveLength(1);
  expect(graph.nodes.filter((n) => n.kind === "sound")).toHaveLength(1);
  expect(graph.nodes.filter((n) => n.kind === "object")).toHaveLength(1);
  expect(graph.nodes.find((n) => n.kind === "voice")?.rows).toHaveLength(2);
  expect(graph.nodes.filter((n) => n.kind === "phrase")).toHaveLength(1);
  const edges = graph.links.filter((l) => l.relation === "overlaps");
  expect(
    edges.some(
      (l) => [l.source.id, l.target.id].sort().join(",") === "cue:f,cue:v",
    ),
  ).toBe(true);
  expect(
    edges.every((l) =>
      [l.source.id, l.target.id].every(
        (id) => !["cue:elsewhere", "cue:later"].includes(id),
      ),
    ),
  ).toBe(true);
});

it("labels an automatic group by first appearance even if later clips sort first", () => {
  const first = {
    ...sample,
    id: "z",
    channel: "face" as const,
    track_id: "group",
    text: "Face 1",
  };
  const next = {
    ...first,
    id: "a",
    start_ms: 6000,
    end_ms: 7000,
    text: "Face 2",
  };
  for (const rows of [
    [first, next],
    [next, first],
  ]) {
    const group = buildGraph(rows).nodes.find((node) => node.kind === "face");
    expect(group?.label).toBe("Face 1");
    expect(group?.rows.map((row) => row.id)).toEqual(["z", "a"]);
  }
});
