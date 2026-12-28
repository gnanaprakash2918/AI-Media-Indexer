import { useLoad } from "../../api/useLoad";
import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { Link, useLocation } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  Clapperboard,
  Library,
  ScanFace,
  AudioLines,
  Scan,
  Captions,
  Images,
  Shapes,
  ScanText,
  Music2,
  Network,
  Search,
  MessageCircle,
  ListChecks,
} from "lucide-react";
import { Preview } from "./Preview";
import type { ToolProps } from "../tools/RecordingTool";
import { formatElapsed } from "../review/clock";
import "./recordings.css";

export const recordingSummaries = "/videos?view=summary";
type Item = {
  id: string;
  title: string;
  duration_ms?: number | null;
  preview_asset_id?: string | null;
  frame_count?: number;
  cue_count?: number;
};
function recordingDetails(item: Item) {
  const id = item.id.slice(0, 6);
  return item.duration_ms == null
    ? id
    : formatElapsed(item.duration_ms).slice(0, -4) + " · " + id;
}
export const RecordingAccess = createContext({
  generation: null as string | null,
  read: false,
  review: false,
  jobs: false,
});
export const artifactNames = {
  scene: "Scenes",
  object: "Objects",
  ocr: "Screen text",
  sound: "Sounds",
};
export type Artifact = keyof typeof artifactNames;
const icons = {
  scene: Clapperboard,
  object: Shapes,
  ocr: ScanText,
  sound: Music2,
};
type Props = ToolProps & {
  source?: string;
  items: Item[];
  all?: boolean;
  kind?: Artifact;
  reviewPage?: boolean;
  voices?: boolean;
};

// The strip and the optional "All recordings" link move together. Leave
// virtualized card positions and the selected recording untouched.
function cancelRebound(rail: HTMLElement) {
  for (const item of rail.children) {
    for (const animation of item.getAnimations()) {
      if (animation.id === "shelf-edge") animation.cancel();
    }
  }
}
function pageShelf(rail: HTMLElement | null, direction: -1 | 1) {
  if (!rail || rail.hasAttribute("data-dragging")) return;
  cancelRebound(rail);
  const limit = rail.scrollWidth - rail.clientWidth;
  if (limit <= 0) return;
  const space = direction === 1 ? limit - rail.scrollLeft : rail.scrollLeft;
  if (space > 0.5) {
    rail.scrollBy({ left: direction * Math.round(rail.clientWidth * 0.8) });
    return;
  }
  if (!matchMedia("(prefers-reduced-motion: no-preference)").matches) return;
  for (const child of rail.children) {
    child.animate(
      [
        { translate: "0px" },
        { translate: -direction * 18 + "px", offset: 0.28 },
        { translate: direction * 2 + "px", offset: 0.7 },
        { translate: "0px" },
      ],
      { id: "shelf-edge", duration: 360, easing: "ease-out" },
    );
  }
}

function useShelfDrag() {
  const drag = useRef<{
    pointer: number;
    x: number;
    left: number;
    limit: number;
    card: HTMLAnchorElement;
  } | null>(null);
  const moved = useRef(false);
  function release(event: React.PointerEvent<HTMLDivElement>) {
    if (event.pointerId !== drag.current?.pointer) return;
    delete drag.current.card.dataset.tilt;
    drag.current = null;
    const rail = event.currentTarget;
    delete rail.dataset.dragging;
    rail.style.removeProperty("--pull");
    rail.style.removeProperty("--tilt");
  }
  return {
    onPointerDown(event: React.PointerEvent<HTMLDivElement>) {
      if (!event.isPrimary || event.button !== 0) return;
      moved.current = false;
      const rail = event.currentTarget;
      cancelRebound(rail);
      const card = (event.target as Element).closest("a");
      const limit = rail.scrollWidth - rail.clientWidth;
      if (!card || !limit) return;
      // Capture on the link so taps and clicks still activate it.
      card.setPointerCapture(event.pointerId);
      drag.current = {
        pointer: event.pointerId,
        x: event.clientX,
        left: rail.scrollLeft,
        limit,
        card,
      };
    },
    onPointerMove(event: React.PointerEvent<HTMLDivElement>) {
      const start = drag.current;
      if (!start || start.pointer !== event.pointerId) return;
      const dx = event.clientX - start.x;
      if (!moved.current && Math.abs(dx) < 6) return;
      const rail = event.currentTarget;
      if (!moved.current) {
        // The rail remains mounted when virtualization drops the first card.
        rail.setPointerCapture(event.pointerId);
        moved.current = true;
        rail.dataset.dragging = "";
        start.card.dataset.tilt = "";
      }
      const target = start.left - dx;
      const bounded = Math.max(0, Math.min(start.limit, target));
      rail.scrollLeft = bounded;
      rail.style.setProperty(
        "--pull",
        38 * Math.tanh((bounded - target) / 100) + "px",
      );
      rail.style.setProperty("--tilt", 3 * Math.tanh(dx / 80) + "deg");
    },
    onPointerUp: release,
    onPointerCancel: release,
    onLostPointerCapture(event: React.PointerEvent<HTMLDivElement>) {
      if (event.target === event.currentTarget) release(event);
    },
    onClickCapture(event: React.MouseEvent<HTMLDivElement>) {
      if (moved.current && event.detail) {
        event.preventDefault();
        event.stopPropagation();
      }
    },
  };
}

// Keep one selected recording in the URL. Deliberately drop playheads, tracks
// and other recording-local IDs when changing source.
export function RecordingShelf({
  api,
  root,
  items,
  source,
  all,
  kind,
  reviewPage,
  voices,
}: Props) {
  const { pathname, search } = useLocation();
  const permissions = useContext(RecordingAccess);
  const rail = useRef<HTMLDivElement>(null);
  const drag = useShelfDrag();
  const strip = useRef<HTMLDivElement>(null);
  const selectedIndex = items.findIndex((v) => v.id === source);
  const selected = items[selectedIndex];
  const [range, setRange] = useState({ first: 0, end: 10 });
  const people = pathname === root + "/people";
  const current = new URLSearchParams(search);
  function href(id: string) {
    const base = root + "/video/" + id;
    if (kind) return base + "/artifacts/" + kind;
    if (reviewPage || pathname.startsWith(root + "/jobs/"))
      return reviewPage ? base + "/review" : root + "/jobs?source=" + id;
    const params = new URLSearchParams({ source: id });
    if (people) {
      if (current.get("kind") === "voice") params.set("kind", "voice");
      if (current.get("view") === "clips") params.set("view", "clips");
    }
    return pathname + "?" + params;
  }
  useLayoutEffect(() => {
    const list = rail.current,
      track = strip.current;
    if (!list || !track || !items.length) return;
    // CSS owns the responsive card size. Keep the entire scroll range available
    // and mount a few links on either side for keyboard and touch navigation.
    const count = items.length;
    function update() {
      if (!list || !track) return;
      const step = track.getBoundingClientRect().width / count;
      if (!step) return;
      const first = Math.max(
        0,
        Math.floor((list.scrollLeft - track.offsetLeft) / step) - 3,
      );
      const end = first + Math.ceil(list.clientWidth / step) + 7;
      setRange((prev) =>
        prev.first === first && prev.end === end ? prev : { first, end },
      );
    }
    const center = () => {
      if (selectedIndex >= 0) {
        const step = track.getBoundingClientRect().width / count;
        list.scrollLeft =
          track.offsetLeft +
          (selectedIndex + 0.5) * step -
          list.clientWidth / 2;
      } else if (all && !source) {
        list.scrollLeft = 0;
      }
      update();
    };
    const resize = new ResizeObserver(center);
    resize.observe(list);
    resize.observe(track);
    list.addEventListener("scroll", update, { passive: true });
    center();
    return () => {
      list.removeEventListener("scroll", update);
      resize.disconnect();
    };
  }, [selectedIndex, source, items.length, all, permissions.read]);
  if (!permissions.read || (!items.length && !source)) return null;
  return (
    <section className="recording-shelf" aria-label="Browse recordings">
      {items.length > 0 && (
        <div className="shelf-track">
          {items.length > 2 && (
            <button
              aria-label="Earlier recordings"
              onClick={() => pageShelf(rail.current, -1)}
            >
              <ChevronLeft size={16} />
            </button>
          )}
          <div className="shelf-cards edge-fade" ref={rail} {...drag}>
            {all && (
              <Link
                draggable={false}
                aria-label="Browse all recordings"
                aria-current={!source}
                to={pathname + "?source="}
                state={voices ? { fresh: true, voices: true } : undefined}
              >
                <Library size={18} />
                All recordings
              </Link>
            )}
            <div
              className="shelf-window"
              ref={strip}
              style={{ width: `calc(var(--step) * ${items.length})` }}
            >
              {items.slice(range.first, range.end).map((v, i) => (
                <Link
                  key={v.id}
                  draggable={false}
                  style={{ left: `calc(var(--step) * ${range.first + i})` }}
                  aria-label={
                    "Open recording " + v.title + " " + recordingDetails(v)
                  }
                  title={v.title}
                  aria-current={v.id === source}
                  to={href(v.id)}
                  state={voices ? { fresh: true, voices: true } : undefined}
                >
                  <Preview
                    api={api}
                    video={v.id}
                    asset={v.preview_asset_id}
                    at={Math.floor((v.duration_ms ?? 0) / 2)}
                  />
                  <span>
                    <strong dir="auto">{v.title}</strong>{" "}
                    <small>{recordingDetails(v)}</small>
                  </span>
                </Link>
              ))}
            </div>
          </div>
          {items.length > 2 && (
            <button
              aria-label="Later recordings"
              onClick={() => pageShelf(rail.current, 1)}
            >
              <ChevronRight size={16} />
            </button>
          )}
        </div>
      )}
      {source && (
        <Artifacts
          key={source}
          api={api}
          root={root}
          source={source}
          item={selected}
        />
      )}
    </section>
  );
}

function Counts({
  api,
  source,
  children,
}: {
  api: ToolProps["api"];
  source: string;
  children: (stats?: Record<string, number>) => React.ReactNode;
}) {
  const { value } = useLoad<Record<string, number>>(
    api,
    "/stats?video_id=" + encodeURIComponent(source),
  );
  return children(value?.recordings ? value : undefined);
}

function Artifacts({
  api,
  root,
  source,
  item,
}: ToolProps & { source: string; item?: Item }) {
  const { review, jobs } = useContext(RecordingAccess);
  const { pathname, search } = useLocation();
  const video = "/video/" + encodeURIComponent(source);
  const scoped = "?source=" + encodeURIComponent(source);
  const active = pathname.slice(root.length);
  function links(stats?: Record<string, number>) {
    function link(
      to: string,
      label: string,
      Icon: typeof Images,
      count?: number,
      selected = active === to.split("?")[0],
    ) {
      return (
        <Link
          key={to}
          aria-current={selected ? "page" : undefined}
          to={root + to}
        >
          <Icon size={15} aria-hidden />
          {label}
          {count != null && <b>{count.toLocaleString()}</b>}
        </Link>
      );
    }
    const voices = new URLSearchParams(search).get("kind") === "voice";
    return (
      <div
        className="artifact-links edge-fade"
        role="group"
        aria-label="Recording artifacts"
      >
        {link(
          video + "/review",
          "Frames",
          Images,
          stats?.frames ?? item?.frame_count,
        )}
        {link(
          "/player" + scoped,
          "Transcript",
          Captions,
          stats?.cues ?? item?.cue_count,
        )}
        {review && (
          <>
            {link(
              "/people" + scoped + "&kind=face",
              "Face clips",
              ScanFace,
              stats?.face,
              active === "/people" && !voices,
            )}
            {link(
              "/people" + scoped + "&kind=voice",
              "Voice clips",
              AudioLines,
              stats?.voice,
              active === "/people" && voices,
            )}
            {link("/tracking" + scoped, "Masks", Scan, stats?.mask)}
          </>
        )}
        {(Object.keys(artifactNames) as Artifact[]).map((kind) =>
          link(
            video + "/artifacts/" + kind,
            artifactNames[kind],
            icons[kind],
            stats?.[kind],
          ),
        )}
        {link("/search" + scoped, "Find moments", Search)}
        {link("/agent" + scoped, "Ask about video", MessageCircle)}
        {link("/graph" + scoped, "Connections", Network)}
        {jobs && link("/jobs" + scoped, "Indexing", ListChecks)}
      </div>
    );
  }
  return review ? (
    <Counts api={api} source={source}>
      {links}
    </Counts>
  ) : (
    links()
  );
}

// Pages without an existing recording picker use the same permitted catalog.
export function CatalogShelf(props: Omit<Props, "items">) {
  const access = useContext(RecordingAccess);
  return access.read ? <LoadedShelf {...props} /> : null;
}
function LoadedShelf(props: Omit<Props, "items">) {
  const { value } = useLoad<{ items: Item[] }>(props.api, recordingSummaries);
  return <RecordingShelf {...props} items={value?.items ?? []} />;
}
