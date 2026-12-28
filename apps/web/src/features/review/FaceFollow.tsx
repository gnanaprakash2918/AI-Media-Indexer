import { useEffect, useState } from "react";
import { Play, SkipBack, SkipForward, X } from "lucide-react";
import { Link } from "react-router-dom";
import type { Track } from "../search/TrackGroups";
import { maxTrackGapMs, type Slice } from "./PlayerTracks";
import { RequestError, type Client } from "../../api/client";
import type { Box } from "./useMaskFrame";
import { formatElapsed } from "./clock";

type Sample = {
  at: number;
  end: number;
  start: number;
  fragment_id: string;
  box: Box;
};
type FaceWindow = {
  start_ms: number;
  end_ms: number;
  label: string;
  appearances: number;
  group_id: string;
  previous_ms: number | null;
  next_ms: number | null;
  samples: Sample[];
  limited?: boolean;
};

// A running older API exposes authorized timeline samples and the current
// recording's track memberships separately. Never substitute a name match.
async function timelineWindow(
  api: Client,
  video: string,
  detection: string,
  anchor: number,
  start: number,
  signal: AbortSignal,
): Promise<FaceWindow> {
  const timeline = (at: number) =>
    api<Slice>("/videos/" + video + "/timeline?start_ms=" + at, { signal });
  const current = timeline(start);
  const [page, origin, catalog] = await Promise.all([
    current,
    anchor >= start && anchor < start + 15000 ? current : timeline(anchor),
    api<{ items: { video_id: string; tracks: Track[] }[] }>("/tracks/face", {
      signal,
    }),
  ]);
  const sample = origin.samples.find((s) => s.detection_id === detection);
  const span = origin.items.find(
    (i) => i.kind === "face" && i.fragment_id === sample?.fragment_id,
  );
  const tracks =
    catalog.items
      .find((v) => v.video_id === video)
      ?.tracks.filter((t) => t.state === "estimated") ?? [];
  const owner = tracks.find((t) => t.id === span?.id);
  if (!owner?.group_id) throw new RequestError(404);
  const members = tracks.filter((t) => t.group_id === owner.group_id);
  const ids = new Set(members.map((t) => t.id));
  const spans = new Map(
    page.items
      .filter((s) => s.kind === "face" && ids.has(s.id))
      .map((s) => [s.fragment_id, s]),
  );
  const starts = members.map((t) => t.first_ms).sort((a, b) => a - b);
  const samples: Sample[] = [];
  for (const item of page.samples) {
    const fragment = spans.get(item.fragment_id);
    if (
      !fragment ||
      item.at < fragment.start_ms ||
      item.at >= fragment.end_ms ||
      item.box.length !== 4
    )
      continue;
    samples.push({
      at: item.at,
      end: Math.min(item.at + maxTrackGapMs, fragment.end_ms),
      start: fragment.start_ms,
      fragment_id: item.fragment_id,
      box: item.box as Box,
    });
  }
  return {
    start_ms: page.start_ms,
    end_ms: page.end_ms,
    label: owner.label,
    group_id: owner.group_id,
    appearances: members.reduce((sum, t) => sum + t.count, 0),
    previous_ms: starts.filter((t) => t < start).at(-1) ?? null,
    next_ms: starts.find((t) => t >= page.end_ms) ?? null,
    samples,
    limited: true,
  };
}

async function loadWindow(
  api: Client,
  url: string,
  video: string,
  detection: string,
  anchor: number,
  start: number,
  signal: AbortSignal,
) {
  try {
    return await api<FaceWindow>(url, { signal });
  } catch (error) {
    if (!(error instanceof RequestError && error.status === 404)) throw error;
    // FastAPI returns 405 for HEAD on a registered GET. A missing or revoked
    // observation on a current API must fail closed.
    try {
      await api(url, { method: "HEAD", signal });
    } catch (probe) {
      if (probe instanceof RequestError && probe.status === 404)
        return timelineWindow(api, video, detection, anchor, start, signal);
    }
    throw error;
  }
}

export type FaceTarget = { id: string; anchor: number; color: string };
const colors = [
  "#68ffd2",
  "#ffbe74",
  "#a5c4ff",
  "#f6a6da",
  "#e0ee77",
  "#c7a7ff",
];
export function addFace(list: FaceTarget[], id: string, anchor: number) {
  const prior = list.find((item) => item.id === id);
  const color =
    prior?.color ??
    colors.find((c) => !list.some((f) => f.color === c)) ??
    colors[list.length % colors.length];
  return [...list.filter((item) => item.id !== id), { id, anchor, color }];
}

type Loaded = { key: string; data?: FaceWindow };
export function useFaceFollows(
  api: Client,
  video: string,
  targets: FaceTarget[],
  at: number,
) {
  const start = Math.floor(at / 15000) * 15000;
  const [loaded, setLoaded] = useState<Map<string, Loaded>>(new Map());
  const [retry, refresh] = useState(0);
  const key = video + "/" + start;
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: number;
    async function read() {
      // Share the timeline and catalog within this refresh only. An older
      // server may be serving several faces in the same 15-second slice.
      const requests = new Map<string, Promise<unknown>>();
      const shared: Client = <T,>(path: string, options?: RequestInit) => {
        if (options?.method) return api<T>(path, options);
        if (!requests.has(path)) requests.set(path, api<T>(path, options));
        return requests.get(path) as Promise<T>;
      };
      await Promise.all(
        targets.map(async (target) => {
          const url =
            "/videos/" +
            video +
            "/face-follow/" +
            encodeURIComponent(target.id) +
            "?start_ms=" +
            start;
          let data: FaceWindow | undefined;
          try {
            data = await loadWindow(
              shared,
              url,
              video,
              target.id,
              target.anchor,
              start,
              signal,
            );
          } catch {
            // One removed face must not clear another person's evidence.
          }
          if (!signal.aborted)
            setLoaded((old) => new Map(old).set(target.id, { key, data }));
        }),
      );
      if (!signal.aborted) timer = window.setTimeout(read, 30000);
    }
    setLoaded(
      (old) =>
        new Map(
          [...old].filter(
            ([id, x]) => x.key === key && targets.some((t) => t.id === id),
          ),
        ),
    );
    if (targets.length) void read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, video, targets, start, key, retry]);
  const matches = targets.map((target) => {
    const result = loaded.get(target.id);
    const valid = result?.key === key;
    return {
      ...target,
      ...position(valid ? result.data : undefined, at),
      failed: valid && !result.data,
    };
  });
  // A second click on the same person in a later shot replaces their anchor.
  const rows = matches.filter(
    (m, i) =>
      !m.data?.group_id ||
      !matches
        .slice(i + 1)
        .some((other) => other.data?.group_id === m.data?.group_id),
  );
  return { rows, retry: () => refresh((n) => n + 1) };
}
function position(data: FaceWindow | undefined, at: number) {
  const seen = new Map<string, Sample>();
  const starts = new Set<number>();
  if (data && at >= data.start_ms && at < data.end_ms) {
    for (const sample of data.samples) {
      starts.add(sample.start);
      if (sample.at <= at && at < sample.end) {
        const earlier = seen.get(sample.fragment_id);
        if (!earlier || earlier.at < sample.at)
          seen.set(sample.fragment_id, sample);
      }
    }
  }
  // An incorrect manual merge can put two faces on screen at once.
  const current = seen.size === 1 ? seen.values().next().value : undefined;
  const times = [...starts].sort((a, b) => a - b);
  const previous =
    times.filter((t) => t < (current?.start ?? at)).at(-1) ?? data?.previous_ms;
  const next = times.find((t) => t > at) ?? data?.next_ms;
  return {
    data,
    current,
    ambiguous: seen.size > 1,
    previous,
    next,
  };
}

type Row = ReturnType<typeof useFaceFollows>["rows"][number];
export function FaceFollow({
  rows,
  hidden,
  toggle,
  remove,
  retry,
  seek,
  play,
  people,
  clear,
}: {
  rows: Row[];
  hidden: string[];
  toggle: (id: string) => void;
  remove: (id: string) => void;
  retry: () => void;
  seek: (ms: number) => void;
  play: () => void;
  people: string;
  clear: () => void;
}) {
  const [focus, focusOn] = useState("");
  const active =
    rows.find((row) => row.id === focus && row.data) ??
    [...rows].reverse().find((row) => row.data);
  return (
    <section className="face-follow" aria-label="Follow face">
      <strong>
        {rows.length > 1 ? (
          "Following " + rows.length + " faces"
        ) : active ? (
          <>
            Following <bdi>{active.data?.label}</bdi>
          </>
        ) : (
          "Follow face"
        )}
      </strong>
      <div className="watched-faces">
        {rows.map((row) => {
          const { data, id, color } = row;
          const on = !hidden.includes(id);
          return (
            <div
              className="watched-face"
              key={id}
              data-active={active?.id === id}
            >
              {row.failed ? (
                <div role="alert">
                  This face is unavailable. Check access or select it again.{" "}
                  <button onClick={retry}>Retry</button>
                </div>
              ) : !data ? (
                <small role="status">Finding indexed appearances…</small>
              ) : (
                <>
                  <button
                    className="face-focus"
                    aria-label={"Navigate " + data.label + " appearances"}
                    aria-pressed={active?.id === id}
                    onClick={() => focusOn(id)}
                  >
                    <span
                      className="face-swatch"
                      style={{ backgroundColor: color }}
                    />
                    <span>
                      <bdi>{data.label}</bdi>
                      <small>
                        {data.appearances}{" "}
                        {data.appearances === 1 ? "appearance" : "appearances"}{" "}
                        ·{" "}
                        {row.ambiguous
                          ? "Multiple matches in view"
                          : row.current
                            ? "Face in view"
                            : "No detection here"}
                      </small>
                    </span>
                  </button>
                  <button
                    role="switch"
                    aria-checked={on}
                    aria-label={"Show " + data.label}
                    className="track-box-toggle"
                    onClick={() => toggle(id)}
                  >
                    <span
                      className="switch-track"
                      aria-hidden="true"
                      style={on ? { backgroundColor: color } : undefined}
                    />
                  </button>
                </>
              )}
              {rows.length > 1 && (
                <button
                  className="face-remove"
                  aria-label={
                    "Remove " + (data?.label ?? "face") + " from view"
                  }
                  onClick={() => remove(id)}
                >
                  <X size={15} />
                </button>
              )}
            </div>
          );
        })}
      </div>
      {active && (
        <>
          <button className="primary" onClick={play}>
            <Play size={15} /> Play from start
          </button>
          {rows.length > 1 && (
            <small>
              Jump between appearances of <bdi>{active.data?.label}</bdi>
            </small>
          )}
          <div className="face-skip">
            <button
              aria-label="Previous appearance"
              disabled={active.previous == null}
              onClick={() => active.previous != null && seek(active.previous)}
            >
              <SkipBack size={15} /> Previous
            </button>
            <button
              aria-label="Next appearance"
              disabled={active.next == null}
              onClick={() => active.next != null && seek(active.next)}
            >
              Next <SkipForward size={15} />
            </button>
          </div>
          {active.next != null && (
            <small>Next appearance at {formatElapsed(active.next)}</small>
          )}
          {active.data?.limited && (
            <small>
              Using the timeline. Restart the API for full appearance navigation
              in crowded shots.
            </small>
          )}
          <small>
            Only indexed matches are shown.{" "}
            <Link to={people}>Review face groups</Link>
          </small>
        </>
      )}
      <button onClick={clear}>Stop following</button>
    </section>
  );
}
