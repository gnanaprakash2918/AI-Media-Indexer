import { useEffect, useState } from "react";
import { Play, SkipBack, SkipForward } from "lucide-react";
import { Link } from "react-router-dom";
import type { Track } from "../search/TrackGroups";
import type { Slice } from "./PlayerTracks";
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
      end: Math.min(item.at + 200, fragment.end_ms),
      start: fragment.start_ms,
      fragment_id: item.fragment_id,
      box: item.box as Box,
    });
  }
  return {
    start_ms: page.start_ms,
    end_ms: page.end_ms,
    label: owner.label,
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

// Key each short window to its authorized detection, never to a displayed name.
export function useFaceFollow(
  api: Client,
  video: string,
  detection: string | undefined,
  anchor: number,
  at: number,
) {
  const start = Math.floor(at / 15000) * 15000;
  const url = detection
    ? "/videos/" +
      video +
      "/face-follow/" +
      encodeURIComponent(detection) +
      "?start_ms=" +
      start
    : "";
  const [loaded, setLoaded] = useState<{ url: string; data?: FaceWindow }>();
  const [retry, refresh] = useState(0);
  useEffect(() => {
    setLoaded(undefined);
    if (!url) return;
    const controller = new AbortController();
    let timer: number;
    async function read() {
      try {
        const data = await loadWindow(
          api,
          url,
          video,
          detection!,
          anchor,
          start,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        setLoaded({ url, data });
        timer = window.setTimeout(read, 30000);
      } catch {
        if (!controller.signal.aborted) setLoaded({ url });
      }
    }
    void read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, url, video, detection, anchor, start, retry]);

  const data = loaded?.url === url ? loaded.data : undefined;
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
    failed: !!url && loaded?.url === url && !data,
    retry: () => refresh((n) => n + 1),
  };
}

export function FaceFollow({
  state,
  seek,
  play,
  people,
  clear,
}: {
  state: ReturnType<typeof useFaceFollow>;
  seek: (ms: number) => void;
  play: () => void;
  people: string;
  clear: () => void;
}) {
  const { data, current, ambiguous, previous, next } = state;
  return (
    <section className="face-follow" aria-label="Follow face">
      {state.failed ? (
        <div role="alert">
          This face is unavailable. Check access or select it again.{" "}
          <button onClick={state.retry}>Retry</button>
        </div>
      ) : !data ? (
        <small role="status">Finding indexed appearances…</small>
      ) : (
        <>
          <strong>
            Following <bdi>{data.label}</bdi>
          </strong>
          <small>
            {data.appearances}{" "}
            {data.appearances === 1 ? "appearance" : "appearances"} ·{" "}
            {ambiguous
              ? "Multiple matches in view"
              : current
                ? "Face in view"
                : "No detection here"}
          </small>
          {data.limited && (
            <small>
              Using the timeline. Restart the API for full appearance navigation
              in crowded shots.
            </small>
          )}
          <button className="primary" onClick={play}>
            <Play size={15} /> Play from start
          </button>
          <div className="face-skip">
            <button
              aria-label="Previous appearance"
              disabled={previous == null}
              onClick={() => previous != null && seek(previous)}
            >
              <SkipBack size={15} /> Previous
            </button>
            <button
              aria-label="Next appearance"
              disabled={next == null}
              onClick={() => next != null && seek(next)}
            >
              Next <SkipForward size={15} />
            </button>
          </div>
          {next != null && (
            <small>Next appearance at {formatElapsed(next)}</small>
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
