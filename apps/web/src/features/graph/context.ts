import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationNodeDatum,
} from "d3-force";
import { formatElapsed } from "../review/clock";

export interface Evidence {
  channel?: Exclude<Kind, "video" | "cue" | "phrase">;
  track_id?: string;
  provenance?: string;
  id: string;
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  text: string;
  language: string;
  version: number;
}
export const kinds = {
  phrase: "Subtitle",
  cue: "Moment",
  video: "Recording",
  face: "Face track",
  voice: "Voice track",
  mask: "Object",
  scene: "Scene",
  ocr: "Screen text",
  object: "Detected object",
  sound: "Sound event",
  frame: "Frame",
} as const;
export type Kind = keyof typeof kinds;
export interface Vertex extends SimulationNodeDatum {
  id: string;
  kind: Kind;
  label: string;
  rows: Evidence[];
  x: number;
  y: number;
}
export interface Connection {
  source: Vertex;
  target: Vertex;
  row: Evidence;
  relation: "contains" | "quotes" | "observed" | "overlaps";
}
export interface Graph {
  nodes: Vertex[];
  links: Connection[];
}

// A shared quote is a textual link only. Neither matching file names nor a
// person's name in a subtitle establishes identity across recordings.
export function buildGraph(rows: Evidence[]): Graph {
  const all = new Map<string, Vertex>();
  const links: Connection[] = [];
  const quotes = new Map<string, string>();
  const unique = Array.from(new Map(rows.map((r) => [r.id, r])).values()).sort(
    (a, b) => a.id.localeCompare(b.id),
  );
  for (const [i, row] of unique.entries()) {
    const angle = (2 * Math.PI * i) / unique.length;
    function node(kind: Kind, id: string, label: string, r: number) {
      const current = all.get(id) ?? {
        kind,
        id,
        label,
        rows: [] as Evidence[],
        x: Math.cos(angle) * r,
        y: Math.sin(angle) * r,
      };
      current.rows.push(row);
      all.set(id, current);
      return current;
    }
    const video = node("video", "video:" + row.video_id, row.title, 240);
    const cue = node("cue", "cue:" + row.id, formatElapsed(row.start_ms), 130);
    if (row.channel) {
      const ref = JSON.stringify([
        row.video_id,
        row.channel,
        row.track_id ?? row.id,
      ]);
      const observation = node(row.channel, ref, row.text, 60);
      links.push(
        { source: video, target: cue, row, relation: "contains" },
        { source: cue, target: observation, row, relation: "observed" },
      );
      continue;
    }
    const key = JSON.stringify([row.language, row.text.normalize("NFC")]);
    const group = quotes.get(key) ?? "phrase:" + row.id;
    quotes.set(key, group);
    const phrase = node("phrase", group, row.text, 0);
    links.push(
      { source: video, target: cue, row, relation: "contains" },
      { source: cue, target: phrase, row, relation: "quotes" },
    );
  }
  // An automatic group retains each original track number. Use the same first
  // appearance as the gallery, independent of opaque fragment IDs.
  for (const group of all.values()) {
    if (group.kind === "face" || group.kind === "voice") {
      group.rows.sort((a, b) => a.start_ms - b.start_ms);
      group.label = group.rows[0].text;
    }
  }
  // One nearby overlap per other channel limits visual clutter. The edge is
  // symmetric in time and has no implication about speaker identity.
  const byTime = [...unique].sort((a, b) => a.start_ms - b.start_ms);
  for (const [i, row] of byTime.entries()) {
    const linked = new Set<string>();
    for (let j = i - 1; j >= 0; j--) {
      const other = byTime[j];
      const type = other.channel ?? "subtitle";
      if (
        linked.has(type) ||
        other.channel === row.channel ||
        other.video_id !== row.video_id ||
        other.end_ms <= row.start_ms
      )
        continue;
      linked.add(type);
      links.push({
        source: all.get("cue:" + other.id)!,
        target: all.get("cue:" + row.id)!,
        row,
        relation: "overlaps",
      });
    }
  }
  return { nodes: Array.from(all.values()), links };
}

export function neighborhood(graph: Graph, focus: string, depth: number) {
  if (depth === 0) return graph;
  const keep = new Set([focus]);
  for (let i = 0; i < depth; i++) {
    const prior = new Set(keep);
    for (const { source, target } of graph.links) {
      if (prior.has(source.id)) keep.add(target.id);
      if (prior.has(target.id)) keep.add(source.id);
    }
  }
  return {
    nodes: graph.nodes.filter((n) => keep.has(n.id)),
    links: graph.links.filter(
      (l) => keep.has(l.source.id) && keep.has(l.target.id),
    ),
  };
}

export function layout(graph: Graph) {
  const nodes = graph.nodes.map((n) => ({ ...n }));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const links = graph.links.map((l) => ({
    ...l,
    source: byId.get(l.source.id)!,
    target: byId.get(l.target.id)!,
  }));
  const simulation = forceSimulation(nodes)
    .force("charge", forceManyBody().strength(-420))
    .force(
      "link",
      forceLink<Vertex, Connection>(links)
        .distance((l) => (l.relation === "quotes" ? 128 : 102))
        .strength(0.8),
    )
    .force("x", forceX().strength(0.06))
    .force("y", forceY().strength(0.06))
    .force("collide", forceCollide(48))
    .force("center", forceCenter())
    .stop();
  simulation.tick(135);
  return { nodes, links };
}
