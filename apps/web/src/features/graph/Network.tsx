import { useEffect, useMemo, useRef, useState } from "react";
import { Focus, Minus, Plus, RotateCcw } from "lucide-react";
import { kinds, layout, type Vertex, type Graph } from "./context";

type Point = { x: number; y: number };
type Drag = { id?: string; start: Point; origin: Point; pointer: number };
const zero = { x: 0, y: 0 };
const initial = { ...zero, k: 1 };
const short = (text: string) =>
  Array.from(text).length > 19
    ? Array.from(text).slice(0, 17).join("") + "…"
    : text;

export function Network({
  graph,
  focus,
  pick,
  edge,
}: {
  graph: Graph;
  focus: string;
  pick: (id: string) => void;
  edge: (id: string) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [size, resize] = useState({ w: 720, h: 520 });
  const [camera, move] = useState(initial);
  const [pins, pin] = useState<Record<string, Point>>({});
  const [over, hover] = useState("");
  const drag = useRef<Drag | null>(null);
  const moved = useRef(false);
  const { nodes, links } = useMemo(() => layout(graph), [graph]);
  useEffect(() => {
    move(initial);
    pin({});
    hover("");
  }, [graph]);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      resize({ w: entry.contentRect.width, h: entry.contentRect.height }),
    );
    observer.observe(svg.current!);
    return () => observer.disconnect();
  }, []);
  function zoom(factor: number, anchor = zero) {
    move((c) => {
      const k = Math.min(8, Math.max(0.25, c.k * factor));
      return {
        k,
        x: anchor.x + ((c.x - anchor.x) * k) / c.k,
        y: anchor.y + ((c.y - anchor.y) * k) / c.k,
      };
    });
  }
  useEffect(() => {
    const el = svg.current!;
    const wheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) return;
      e.preventDefault();
      const box = el.getBoundingClientRect();
      zoom(Math.exp(-e.deltaY * 0.0018), {
        x: e.clientX - box.left - box.width / 2,
        y: e.clientY - box.top - box.height / 2,
      });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, []);
  const dx = Math.max(1, ...nodes.map((n) => Math.abs(n.x)));
  const dy = Math.max(1, ...nodes.map((n) => Math.abs(n.y)));
  const fit = Math.max(
    0.07,
    Math.min(1.25, (size.w - 130) / (2 * dx), (size.h - 154) / (2 * dy)),
  );
  const scale = fit * camera.k;
  const position = (n: Vertex) => {
    const p = pins[n.id] ?? n;
    return {
      x: size.w / 2 + camera.x + p.x * scale,
      y: size.h / 2 + camera.y + p.y * scale,
    };
  };
  // Bound invisible targets by the nearest neighbor in layout coordinates.
  // Panning, hovering and zooming can reuse the same separation calculation.
  const clearance = useMemo(() => {
    const nearest = nodes.map(() => Infinity);
    for (let i = 0; i < nodes.length; i++) {
      const a = pins[nodes[i].id] ?? nodes[i];
      for (let j = 0; j < i; j++) {
        const b = pins[nodes[j].id] ?? nodes[j];
        const squared = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        nearest[i] = Math.min(nearest[i], squared);
        nearest[j] = Math.min(nearest[j], squared);
      }
    }
    return nearest.map((d) => Math.sqrt(d) / 2);
  }, [nodes, pins]);
  const highlight = over || focus;
  const adjacent = new Set([highlight]);
  for (const { source, target } of links) {
    if (source.id === highlight) adjacent.add(target.id);
    if (target.id === highlight) adjacent.add(source.id);
  }
  const occupied: Point[] = [];
  const visible = new Set<string>();
  const weight = (n: Vertex) =>
    n.id === highlight
      ? 1000
      : n.id === focus
        ? 900
        : n.kind === "cue"
          ? 0
          : n.rows.length;
  for (const n of [...nodes].sort((a, b) => weight(b) - weight(a))) {
    const p = position(n);
    if (
      n.id === highlight ||
      !occupied.some(
        (q) => Math.abs(p.x - q.x) < 117 && Math.abs(p.y - q.y) < 32,
      )
    ) {
      occupied.push(p);
      visible.add(n.id);
    }
  }
  return (
    <div className="map-area">
      <svg
        className="network"
        ref={svg}
        role="group"
        aria-label="Context network"
        onPointerDown={(e) => {
          if (e.button !== 0 || drag.current) return;
          const target = (e.target as Element).closest<SVGElement>(
            "[data-vertex]",
          );
          const id = target?.dataset.vertex;
          moved.current = false;
          const n = nodes.find((n) => n.id === id);
          drag.current = {
            id,
            pointer: e.pointerId,
            start: { x: e.clientX, y: e.clientY },
            origin: n ? (pins[n.id] ?? n) : camera,
          };
          (target ?? (e.target as Element)).setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d || d.pointer !== e.pointerId) return;
          const dx = e.clientX - d.start.x,
            dy = e.clientY - d.start.y;
          if (!moved.current && Math.hypot(dx, dy) < 4) return;
          moved.current = true;
          if (d.id)
            pin((prev) => ({
              ...prev,
              [d.id!]: {
                x: d.origin.x + dx / scale,
                y: d.origin.y + dy / scale,
              },
            }));
          else
            move((prev) => ({
              ...prev,
              x: d.origin.x + dx,
              y: d.origin.y + dy,
            }));
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
        onPointerCancel={() => {
          drag.current = null;
          hover("");
        }}
        onPointerLeave={() => hover("")}
      >
        {links.map((l) => {
          const a = position(l.source),
            b = position(l.target);
          const lit = l.source.id === highlight || l.target.id === highlight;
          return (
            <g
              className={"wire " + l.relation + (lit ? " lit" : "")}
              key={l.relation + "/" + l.source.id + "/" + l.target.id}
              onClick={() => {
                if (!moved.current) edge(l.row.id);
              }}
            >
              <title>
                {l.source.label} {l.relation} {l.target.label}
              </title>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
              <line className="edge-hit" x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
            </g>
          );
        })}
        {nodes.map((n, index) => {
          const p = position(n);
          const active = n.id === focus;
          const space = Math.max(1, clearance[index] * scale);
          const radius = Math.min(
            space,
            Math.max(
              3,
              Math.min(
                17,
                (n.kind === "cue"
                  ? 5
                  : n.kind === "video"
                    ? 8
                    : 9 + Math.sqrt(n.rows.length) * 1.4) * Math.sqrt(scale),
              ),
            ),
          );
          const label = n.kind === "cue" ? n.label.slice(3, 8) : short(n.label);
          return (
            <g
              key={n.id}
              className={
                "vertex " +
                n.kind +
                (over && !adjacent.has(n.id) ? " fade" : "")
              }
              transform={"translate(" + p.x + "," + p.y + ")"}
              data-vertex={n.id}
              role="button"
              tabIndex={0}
              aria-pressed={active}
              aria-label={
                kinds[n.kind] +
                " " +
                n.label +
                " " +
                n.rows[0].video_id.slice(0, 6)
              }
              onPointerEnter={() => {
                if (!drag.current) hover(n.id);
              }}
              onPointerLeave={() => hover("")}
              onFocus={(e) => {
                hover(n.id);
                if (
                  e.currentTarget.matches(":focus-visible") &&
                  (p.x < 25 ||
                    p.y < 60 ||
                    p.x > size.w - 25 ||
                    p.y > size.h - 70)
                )
                  move((c) => ({
                    ...c,
                    x: c.x + size.w / 2 - p.x,
                    y: c.y + size.h / 2 - p.y,
                  }));
              }}
              onBlur={() => hover("")}
              onClick={() => {
                if (!moved.current) pick(n.id);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  pick(n.id);
                }
              }}
            >
              <title>
                {kinds[n.kind]} · {n.label}
              </title>
              <circle
                fill="transparent"
                r={Math.min(space, Math.max(radius + 9, 15))}
              />
              {(active || n.id === over) && (
                <circle className="halo" pointerEvents="none" r={radius + 5} />
              )}
              <circle className="dot" r={radius} />
              {visible.has(n.id) && (
                <text
                  y={radius + 19}
                  textAnchor="middle"
                  unicodeBidi="plaintext"
                >
                  {label}
                  {n.kind === "video" && (
                    <tspan x="0" dy="14" className="id-label">
                      {n.rows[0].video_id.slice(0, 6)}
                    </tspan>
                  )}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <div className="zoom-buttons">
        <button
          aria-label="Zoom out"
          title="Zoom out"
          onClick={() => zoom(1 / 1.3)}
        >
          <Minus />
        </button>
        <output aria-label="Zoom">{Math.round(camera.k * 100)}%</output>
        <button aria-label="Zoom in" title="Zoom in" onClick={() => zoom(1.3)}>
          <Plus />
        </button>
        <button
          aria-label="Center selection"
          title="Center selection"
          onClick={() => {
            const current = nodes.find((n) => n.id === focus);
            if (!current) return;
            const p = pins[focus] ?? current;
            move((c) => ({ ...c, x: -p.x * scale, y: -p.y * scale }));
          }}
        >
          <Focus />
        </button>
        <button
          aria-label="Reset layout"
          title="Reset layout"
          onClick={() => {
            move(initial);
            pin({});
          }}
        >
          <RotateCcw />
        </button>
      </div>
    </div>
  );
}
