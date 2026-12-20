import { useEffect, useState, type RefObject } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "./clock";

type Span = {
  id: string;
  fragment_id: string;
  start_ms: number;
  end_ms: number;
  label: string;
  kind: "face" | "voice" | "scene" | "mask" | "ocr";
};
type Sample = {
  fragment_id: string;
  at: number;
  box: number[];
  detection_id: string;
};
type Slice = {
  items: Span[];
  samples: Sample[];
  start_ms: number;
  end_ms: number;
  more: boolean;
};

export function useTimeline(
  api: Client,
  video: string | undefined,
  enabled: boolean,
  clock: number,
  media: RefObject<HTMLVideoElement | null>,
) {
  const [page, update] = useState<Slice & { video: string }>();
  const [failed, fail] = useState(false);
  const [now, tick] = useState(clock);
  const [size, resize] = useState([0, 0]);
  const ms = media.current?.paused === false ? now : clock;
  const start = Math.floor(ms / 15000) * 15000;
  useEffect(() => {
    const v = media.current;
    if (!enabled || !v) return;
    function refresh() {
      if (v) {
        tick(Math.round(v.currentTime * 1000));
        resize([v.videoWidth, v.videoHeight]);
      }
    }
    refresh();
    v.addEventListener("loadedmetadata", refresh);
    v.addEventListener("seeked", refresh);
    let token = 0;
    const shown: VideoFrameRequestCallback = (_, meta) => {
      tick(Math.round(meta.mediaTime * 1000));
      token = v.requestVideoFrameCallback(shown);
    };
    if (v.requestVideoFrameCallback) token = v.requestVideoFrameCallback(shown);
    else v.addEventListener("timeupdate", refresh);
    return () => {
      v.removeEventListener("loadedmetadata", refresh);
      v.removeEventListener("seeked", refresh);
      v.removeEventListener("timeupdate", refresh);
      if (token) v.cancelVideoFrameCallback(token);
    };
  }, [enabled, video, media]);
  useEffect(() => {
    update(undefined);
    fail(false);
    if (!enabled || !video) return;
    const ac = new AbortController();
    api<Slice>("/videos/" + video + "/timeline?start_ms=" + start, {
      signal: ac.signal,
    })
      .then((data) => {
        if (!ac.signal.aborted) update({ ...data, video });
      })
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [enabled, api, video, start]);
  const visible =
    enabled && video === page?.video && start === page?.start_ms
      ? page
      : undefined;
  const active =
    visible?.items.filter((row) => row.start_ms <= ms && row.end_ms > ms) ?? [];
  const sample = new Map(
    visible?.samples
      .filter((s) => s.at <= ms && s.at + 200 > ms)
      .map((s) => [s.fragment_id, s]),
  );
  const faces = active.flatMap((item) => {
    const point = sample.get(item.fragment_id);
    return item.kind === "face" && point ? [{ item, point }] : [];
  });
  const [width, height] = size;
  const overlay = !!width && faces.length > 0 && (
    <svg
      className="face-overlay"
      viewBox={"0 0 " + width + " " + height}
      preserveAspectRatio="xMidYMid meet"
      aria-label="Sampled faces"
    >
      {faces.map(
        ({
          item,
          point: {
            box: [x, y, r, b],
          },
        }) => (
          <g key={item.fragment_id}>
            <rect
              x={width * x}
              y={height * y}
              width={(r - x) * width}
              height={(b - y) * height}
              stroke="#67ffca"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
              fill="none"
            />
            <text
              x={width * x}
              y={Math.max(height * 0.055, height * y - height * 0.012)}
              fontSize={Math.max(height, width * 0.6) * 0.042}
              fill="#67ffca"
              stroke="#0b1417"
              strokeWidth={height * 0.01}
              paintOrder="stroke"
            >
              {item.label}
            </text>
          </g>
        ),
      )}
    </svg>
  );
  const voices = visible?.items.filter((t) => t.kind === "voice") ?? [];
  function overlap(cue: { start_ms: number; end_ms: number }) {
    return [
      ...new Set(
        voices
          .filter((t) => cue.start_ms < t.end_ms && cue.end_ms > t.start_ms)
          .map((t) => t.label),
      ),
    ].join(", ");
  }
  return { visible, failed, active, faces, overlay, overlap };
}

export function PlayerTracks({
  root,
  video,
  state,
  seek,
}: {
  root: string;
  video: string;
  state: ReturnType<typeof useTimeline>;
  seek: (ms: number) => void;
}) {
  const { visible, failed, active, faces } = state;
  if (failed)
    return (
      <p role="alert">Track overlays are unavailable for this recording.</p>
    );
  if (!visible) return <p role="status">Loading nearby tracks…</p>;
  return (
    <section className="player-tracks" aria-label="Recording tracks">
      <div className="row">
        {faces.map(({ item, point }) => (
          <Link
            key={item.fragment_id}
            to={
              root +
              "/tracking?source=" +
              video +
              "&at=" +
              point.at +
              "&face=" +
              item.fragment_id +
              "&sample=" +
              point.detection_id
            }
          >
            Track {item.label}
          </Link>
        ))}
        {active
          .filter((t) => t.kind !== "face")
          .map((t) =>
            t.kind === "mask" ? (
              <Link
                key={t.id}
                to={root + "/tracking?source=" + video + "&track=" + t.id}
              >
                Mask · {t.label}
              </Link>
            ) : (
              <span key={t.fragment_id}>
                {t.kind === "voice"
                  ? "Speech · "
                  : t.kind === "ocr"
                    ? "Text · "
                    : ""}
                {t.label}
              </span>
            ),
          )}
      </div>
      <small>
        {formatElapsed(visible.start_ms)} – {formatElapsed(visible.end_ms)} ·{" "}
        {visible.more
          ? "Partial track list"
          : "Sampled detections and overlapping speech"}
      </small>
      <div className="row player-chapters">
        {visible.items.map((t) => (
          <button
            key={t.fragment_id}
            aria-pressed={active.includes(t)}
            onClick={() => seek(t.start_ms)}
          >
            {t.label} · {formatElapsed(t.start_ms)}
          </button>
        ))}
        {!visible.items.length && (
          <small>
            No indexed tracks here.{" "}
            <Link to={root + "/people?source=" + video}>
              Index faces or voices
            </Link>
          </small>
        )}
      </div>
    </section>
  );
}
