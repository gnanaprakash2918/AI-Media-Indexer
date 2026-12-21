import { useViewState } from "../../app/ViewHistory";
import { useEffect, useState, type RefObject } from "react";
import { type Result, useMaskFrame } from "./useMaskFrame";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "./clock";
import { TrackBox } from "./TrackBox";

// Match the maximum time between samples of one continuous indexed track.
export const maxTrackGapMs = 250;

type Span = {
  id: string;
  fragment_id: string;
  start_ms: number;
  end_ms: number;
  label: string;
  kind: "face" | "voice" | "scene" | "mask" | "ocr" | "object" | "sound";
};
type Sample = {
  fragment_id: string;
  at: number;
  box: number[];
  detection_id: string;
};
export type Slice = {
  items: Span[];
  samples: Sample[];
  start_ms: number;
  end_ms: number;
  more: boolean;
};

function faceURL(root: string, video: string, item: Span, point: Sample) {
  return (
    root +
    "/tracking?source=" +
    video +
    "&at=" +
    point.at +
    "&face=" +
    item.fragment_id +
    "&sample=" +
    point.detection_id
  );
}

export function useTimeline(
  api: Client,
  video: string | undefined,
  enabled: boolean,
  root: string,
  clock: number,
  media: RefObject<HTMLVideoElement | null>,
) {
  const [page, update] = useState<Slice & { video: string }>();
  const [failed, fail] = useState(false);
  const [now, tick] = useState(clock);
  const [seeking, setSeeking] = useState(false);
  const [size, resize] = useState([0, 0]);
  const ms = media.current?.paused === false ? now : clock;
  const start = Math.floor(ms / 15000) * 15000;
  useEffect(() => {
    const v = media.current;
    if (!enabled || !v) return;
    function refresh() {
      if (v) {
        setSeeking(v.seeking);
        tick(Math.round(v.currentTime * 1000));
        resize([v.videoWidth, v.videoHeight]);
      }
    }
    refresh();
    v.addEventListener("loadedmetadata", refresh);
    v.addEventListener("seeking", refresh);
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
      v.removeEventListener("seeking", refresh);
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
      .filter((s) => s.at <= ms && s.at + maxTrackGapMs > ms)
      .map((s) => [s.fragment_id, s]),
  );
  const faces = active.flatMap((item) => {
    const point = sample.get(item.fragment_id);
    return item.kind === "face" && point ? [{ item, point }] : [];
  });
  const [width, height] = size;
  const [boxes, showBoxes] = useViewState("player.boxes" + video, true);
  const [selection, chooseMask] = useViewState("player.mask" + video, "");
  const [preview, showMask] = useState<{ id: string; data: Result }>();
  const [maskFailed, maskError] = useState(false);
  useEffect(() => {
    if (!enabled) chooseMask("");
  }, [video, enabled]);
  const selectedMask = visible?.items.find(
    (t) => t.kind === "mask" && t.id === selection,
  );
  const maskId = selectedMask?.id;
  useEffect(() => {
    maskError(false);
    showMask(undefined);
    if (!enabled || !video || !maskId) return;
    const ac = new AbortController();
    api<Result>("/videos/" + video + "/masks/" + maskId, { signal: ac.signal })
      .then((data) => {
        if (!ac.signal.aborted) showMask({ id: maskId, data });
      })
      .catch(() => {
        if (!ac.signal.aborted) maskError(true);
      });
    return () => ac.abort();
  }, [maskId, api, video, enabled]);
  const measured = useMaskFrame(
    preview?.id === maskId ? preview?.data : undefined,
    ms,
    api,
    "/videos/" + video + "/masks/" + maskId,
  );
  const currentMask = selectedMask && active.includes(selectedMask) && measured;
  const overlay = !seeking &&
    !!width &&
    video &&
    ((boxes && faces.length > 0) || !!currentMask) && (
      <>
        <svg
          className="face-overlay"
          viewBox={"0 0 " + width + " " + height}
          preserveAspectRatio="xMidYMid meet"
          aria-label="Tracked regions"
        >
          {currentMask && (
            <image
              data-testid="player-mask"
              width={width}
              height={height}
              opacity={0.48}
              href={"data:image/png;base64," + currentMask.png}
            />
          )}
          {boxes &&
            faces.map(({ item, point }) => {
              const [x, y, r, b] = point.box;
              // Keep the face link interactive but avoid painting the same name
              // twice when its highlighted mask covers the face.
              const covered =
                currentMask &&
                selectedMask?.label === item.label &&
                currentMask.box[0] <= (x + r) / 2 &&
                (x + r) / 2 <= currentMask.box[2] &&
                currentMask.box[1] <= (y + b) / 2 &&
                (y + b) / 2 <= currentMask.box[3];
              return (
                <a
                  key={item.fragment_id}
                  href={faceURL(root, video, item, point)}
                  aria-label={"Select face " + item.label}
                >
                  <rect
                    x={width * x}
                    y={height * y}
                    width={(r - x) * width}
                    height={(b - y) * height}
                    stroke={covered ? "transparent" : "#67ffca"}
                    strokeWidth="2"
                    vectorEffect="non-scaling-stroke"
                    fill="none"
                  />
                  {!covered && (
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
                  )}
                </a>
              );
            })}
        </svg>
        {boxes && currentMask && selectedMask && (
          <TrackBox
            box={currentMask.box}
            label={selectedMask.label}
            aspect={width / height}
          />
        )}
      </>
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
  return {
    visible,
    failed,
    active,
    faces,
    overlay,
    overlap,
    boxes,
    showBoxes,
    chooseMask,
    maskId,
    maskFailed,
    loading: !!maskId && !preview && !maskFailed,
  };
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
          <Link key={item.fragment_id} to={faceURL(root, video, item, point)}>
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
                  : t.kind === "object"
                    ? "Object · "
                    : t.kind === "sound"
                      ? "Sound · "
                      : t.kind === "ocr"
                        ? "Text · "
                        : ""}
                {t.label}
              </span>
            ),
          )}
      </div>
      {visible.items.some((t) => t.kind === "mask") && (
        <div className="row player-chapters">
          {visible.items
            .filter((t) => t.kind === "mask")
            .map((t) => (
              <button
                key={t.id}
                aria-pressed={state.maskId === t.id}
                onClick={() => {
                  if (state.maskId === t.id) state.chooseMask("");
                  else {
                    state.chooseMask(t.id);
                    seek(t.start_ms);
                  }
                }}
              >
                Highlight {t.label} · {formatElapsed(t.start_ms)}
              </button>
            ))}
          {state.loading && <small role="status">Loading mask…</small>}
          {state.maskFailed && (
            <small role="alert">
              Mask preview unavailable. Check the track or reload the recording.
            </small>
          )}
        </div>
      )}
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
