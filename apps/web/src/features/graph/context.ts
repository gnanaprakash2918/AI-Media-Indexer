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
  relation: "contains" | "quotes";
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
    const key = JSON.stringify([row.language, row.text.normalize("NFC")]);
    const group = quotes.get(key) ?? "phrase:" + row.id;
    quotes.set(key, group);
    const phrase = node("phrase", group, row.text, 0);
    links.push(
      { source: video, target: cue, row, relation: "contains" },
      { source: cue, target: phrase, row, relation: "quotes" },
    );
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
