import { useLoad } from "../../api/useLoad";
import {
  createContext,
  useCallback,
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
// Include the optional shorter "All recordings" tile and the last, partial
// page. Only the visible links are mounted, so use the full track's stride.
function snapOffset(
  rail: HTMLElement,
  track: HTMLElement,
  count: number,
  target: number,
  limit: number,
) {
  const step = track.getBoundingClientRect().width / count;
  const first =
    track.offsetLeft - parseFloat(getComputedStyle(rail).paddingLeft);
  if (!step || target <= first / 2) return 0;
  if (target >= limit) return limit;
  const index = Math.max(0, Math.round((target - first) / step));
  const snap = first + index * step;
  return Math.abs(snap - target) < limit - target ? snap : limit;
}

function pageShelf(
  rail: HTMLElement | null,
  track: HTMLElement | null,
  count: number,
  direction: -1 | 1,
) {
  if (!rail || rail.hasAttribute("data-dragging")) return;
  cancelRebound(rail);
  const limit = rail.scrollWidth - rail.clientWidth;
  if (limit <= 0) return;
  const space = direction === 1 ? limit - rail.scrollLeft : rail.scrollLeft;
  if (space > 0.5) {
    if (track)
      rail.scrollLeft = snapOffset(
        rail,
        track,
        count,
        rail.scrollLeft + direction * rail.clientWidth * 0.8,
        limit,
      );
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

function useShelfDrag(
  strip: React.RefObject<HTMLDivElement | null>,
  count: number,
) {
  const drag = useRef<{
    pointer: number;
    x: number;
    left: number;
    limit: number;
    card: HTMLAnchorElement;
    lastX: number;
    lastTime: number;
    velocity: number;
  } | null>(null);
  const moved = useRef(false);
  const brake = useRef(false);
  const glide = useRef<{ rail: HTMLDivElement; frame: number } | null>(null);
  const stop = useCallback(() => {
    if (!glide.current) return;
    cancelAnimationFrame(glide.current.frame);
    delete glide.current.rail.dataset.settling;
    glide.current = null;
    window.removeEventListener("keydown", stop, true);
    window.removeEventListener("blur", stop);
  }, []);
  function settle(rail: HTMLDivElement, limit: number, velocity: number) {
    if (!strip.current || !count) return;
    const reduce = matchMedia("(prefers-reduced-motion: reduce)");
    const from = rail.scrollLeft;
    const max = rail.clientWidth * 1.25;
    const coast = reduce.matches
      ? 0
      : Math.max(-max, Math.min(max, velocity * 175));
    const to = snapOffset(rail, strip.current, count, from + coast, limit);
    const distance = to - from;
    if (reduce.matches || Math.abs(distance) < 1) {
      rail.scrollLeft = to;
      return;
    }
    const start = performance.now();
    const duration = Math.min(420, 190 + Math.abs(distance) * 0.34);
    rail.dataset.settling = "";
    function tick(now: number) {
      const progress = reduce.matches
        ? 1
        : Math.max(0, Math.min(1, (now - start) / duration));
      rail.scrollLeft = from + distance * (1 - (1 - progress) ** 3);
      if (progress === 1) stop();
      else if (glide.current) glide.current.frame = requestAnimationFrame(tick);
    }
    glide.current = { rail, frame: requestAnimationFrame(tick) };
    window.addEventListener("keydown", stop, true);
    window.addEventListener("blur", stop);
  }
  function release(event: React.PointerEvent<HTMLDivElement>) {
    if (event.pointerId !== drag.current?.pointer) return;
    const start = drag.current;
    delete start.card.dataset.tilt;
    drag.current = null;
    const rail = event.currentTarget;
    delete rail.dataset.dragging;
    rail.style.removeProperty("--pull");
    rail.style.removeProperty("--tilt");
    if (moved.current && event.type === "pointerup") {
      // Pausing before release means place the card here, not fling it.
      const speed = event.timeStamp - start.lastTime < 80 ? start.velocity : 0;
      settle(rail, start.limit, speed);
    }
  }
  return {
    stop,
    handlers: {
      onWheel: stop,
      onFocusCapture: stop,
      onPointerDown(event: React.PointerEvent<HTMLDivElement>) {
        if (!event.isPrimary || event.button !== 0) return;
        moved.current = false;
        const rail = event.currentTarget;
        brake.current = !!glide.current;
        stop();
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
          lastX: event.clientX,
          lastTime: event.timeStamp,
          velocity: 0,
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
        const elapsed = event.timeStamp - start.lastTime;
        if (elapsed > 0) {
          const speed = (start.lastX - event.clientX) / Math.max(8, elapsed);
          start.velocity =
            elapsed > 100 ? speed : start.velocity * 0.45 + speed * 0.55;
          start.lastTime = event.timeStamp;
          start.lastX = event.clientX;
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
        if ((moved.current || brake.current) && event.detail) {
          event.preventDefault();
          event.stopPropagation();
        }
      },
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
  const strip = useRef<HTMLDivElement>(null);
  const { handlers, stop } = useShelfDrag(strip, items.length);
  function page(direction: -1 | 1) {
    stop();
    pageShelf(rail.current, strip.current, items.length, direction);
  }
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
      stop();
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
      stop();
      list.removeEventListener("scroll", update);
      resize.disconnect();
    };
  }, [selectedIndex, source, items.length, all, permissions.read, stop]);
  if (!permissions.read || (!items.length && !source)) return null;
  return (
    <section className="recording-shelf" aria-label="Browse recordings">
      {items.length > 0 && (
        <div className="shelf-track">
          {items.length > 2 && (
            <button aria-label="Earlier recordings" onClick={() => page(-1)}>
              <ChevronLeft size={16} />
            </button>
          )}
          <div className="shelf-cards edge-fade" ref={rail} {...handlers}>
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
            <button aria-label="Later recordings" onClick={() => page(1)}>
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
