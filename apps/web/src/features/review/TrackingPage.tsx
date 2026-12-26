import { useLoad } from "../../api/useLoad";
import {
  CaptionButton,
  TimedCaptions,
  useCaptions,
  useCaptionTracks,
} from "./Captions";
import { useRestoredView, useViewState } from "../../app/ViewHistory";
import { ObjectLookup } from "../search/ObjectLookup";
import "./tracking.css";
import { useState, useRef, useEffect, useMemo, type PointerEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AudioLines,
  ScanFace,
  BoxSelect,
  CirclePlus,
  CircleMinus,
  Play,
  Pause,
  ScanLine,
  Trash2,
  Scissors,
  StepBack,
  StepForward,
  Undo2,
  Layers3,
} from "lucide-react";
import { post, RequestError } from "../../api/client";
import { RenameMask, maskFailure } from "./MaskControls";
import type { Selected, Manifest } from "../tools/RecordingTool";
import { formatElapsed } from "./clock";
import { Clip } from "../search/Clip";
import {
  FaceFollow,
  useFaceFollows,
  addFace,
  type FaceTarget,
} from "./FaceFollow";
import { TrackBox, TrackBoxToggle } from "./TrackBox";

import {
  type Box,
  type Result,
  type Overlay,
  useMaskFrame,
} from "./useMaskFrame";
type Point = [number, number, 0 | 1];
interface Prompt {
  label: string;
  box: Box;
  points: Point[];
  at_ms: number;
  reverse: boolean;
  duration_ms: number;
  follow?: boolean;
  detection_id?: string;
}
type FaceAnchor = {
  detection_id: string;
  box: Box;
  label: string;
  at_ms: number;
};
type Anchors = { items: FaceAnchor[]; available: boolean };
interface MaskRun {
  revision: number;
  id: string;
  label: string;
  prompt: Prompt;
  state: string;
  reason: string;
  start_ms: number | null;
  end_ms: number | null;
}
interface Catalog {
  available: boolean;
  items: MaskRun[];
}
const pending = ["ready", "running", "paused", "retry_wait"];
const modes = ["Highlight", "Outline", "Blur", "Cover", "Off"] as const;
type Style = (typeof modes)[number];

export function TrackingPage(props: Selected) {
  const { api, video, root } = props;
  const { value, error } = useLoad<Manifest>(
    api,
    "/videos/" + video.id + "/playback",
  );
  if (error) return <p role="alert">This recording is unavailable.</p>;
  if (!value) return <p role="status">Loading video…</p>;
  if (!value.mime.startsWith("video/"))
    return (
      <p>
        This recording has no video.{" "}
        <Link to={root + "/people?kind=voice&source=" + video.id}>
          Browse voices
        </Link>
      </p>
    );
  return (
    <Editor
      {...props}
      asset={value.asset_id}
      alternate={value.alternate_language}
    />
  );
}

type Scene = {
  fragment_id: string;
  label: string;
  title: string;
  start_ms: number;
  end_ms: number;
  video_id: string;
};
function RecordingAnalysis({
  kind,
  api,
  root,
  video,
  seek,
}: Selected & {
  kind: "scene" | "ocr" | "sound" | "object";
  seek: (ms: number) => void;
}) {
  const screen = kind === "ocr";
  const detector = kind === "object" || kind === "sound";
  const target = kind === "object" ? "objects" : "sounds";
  const query = detector
    ? kind === "object"
      ? "detected objects"
      : "sounds"
    : screen
      ? "screen text"
      : "scenes";
  const [finished, finish] = useState(false);
  const [page, set] = useState<{ items: Scene[]; more: boolean }>();
  const [offset, move] = useState(0);
  const [job, watch] = useState<string>();
  const [error, fail] = useState(false);
  const [busy, wait] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    let timer: number;
    async function read() {
      try {
        if (job) {
          const current = await api<{ state: string }>("/jobs/" + job, {
            signal: ac.signal,
          });
          if (pending.includes(current.state)) {
            timer = window.setTimeout(read, 1200);
            return;
          }
          watch(undefined);
          fail(current.state !== "committed");
          finish(current.state === "committed");
          return;
        }
        const result = await api<{ tracks: { items: Scene[]; more: boolean } }>(
          "/search",
          {
            ...post({
              query,
              limit: 10,
              offset,
              filters: { video_ids: [video.id], channels: [kind] },
            }),
            signal: ac.signal,
          },
        );
        if (!ac.signal.aborted) set(result.tracks);
      } catch {
        if (!ac.signal.aborted) {
          fail(true);
          watch(undefined);
        }
      }
    }
    read();
    return () => {
      ac.abort();
      clearTimeout(timer);
    };
  }, [api, video.id, job, offset, kind, query]);
  async function segment() {
    finish(false);
    wait(true);
    fail(false);
    try {
      const result = await api<{ job_id: string }>(
        "/videos/" + video.id + "/tracks/" + kind,
        post({ decision: "reviewed_local_nonpersonal" }),
      );
      move(0);
      watch(result.job_id);
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  return (
    <section className="panel card">
      <div className="row">
        {kind === "object" ? (
          <BoxSelect size={19} />
        ) : kind === "sound" ? (
          <AudioLines size={19} />
        ) : screen ? (
          <ScanLine size={19} />
        ) : (
          <Scissors size={19} />
        )}
        <h2>
          {detector
            ? kind === "object"
              ? "Detected objects"
              : "Sound events"
            : screen
              ? "On-screen text"
              : "Scene segmentation"}
        </h2>
        {job ? (
          <Link className="end" to={root + "/jobs/" + job}>
            {detector
              ? "Indexing " + target + "…"
              : screen
                ? "Reading frames…"
                : "Detecting scenes…"}
          </Link>
        ) : (
          <button className="end" disabled={busy} onClick={segment}>
            {detector
              ? "Index " + target
              : screen
                ? "Index screen text"
                : "Detect scenes"}
          </button>
        )}
      </div>
      <p>
        {detector
          ? kind === "object"
            ? "Detect objects in this reviewed video and keep their measured positions. Search for a category such as clock."
            : "Classify short audio windows in this reviewed recording. Requires an audio stream. Try sounds with music in Search."
          : screen
            ? "Approve local text recognition on this reviewed, non-personal video. Sampled frames may miss brief text. Search with “screen text with” followed by the words you saw."
            : "Detect abrupt cuts in this reviewed video and split longer shots into clips of up to 30 seconds."}
      </p>
      {error && (
        <p role="alert">
          {detector
            ? "Check the recording streams, local models and indexing job."
            : screen
              ? "Screen text recognition unavailable. Check the OCR installation and job."
              : "Scene detection unavailable. Check the job and retry."}
        </p>
      )}
      {detector && finished && page && !page.items.length && offset === 0 && (
        <p role="status">No {target} detected in the sampled windows.</p>
      )}
      {screen && finished && page && !page.items.length && offset === 0 && (
        <p role="status">No text recognized in the sampled frames.</p>
      )}
      {page?.items.map((item) => (
        <div className="row shot-row" key={item.fragment_id}>
          <button onClick={() => seek(item.start_ms)}>{item.label}</button>
          <small>
            {formatElapsed(item.start_ms)} – {formatElapsed(item.end_ms)}
          </small>
          <Clip api={api} hit={item} />
          {(screen || kind === "object") && (
            <ObjectLookup
              category={kind === "object" ? item.label : undefined}
              ocr={screen ? item.label : undefined}
            />
          )}
        </div>
      ))}
      {(offset > 0 || page?.more) && (
        <div className="row">
          <button onClick={() => move(offset - 10)} disabled={offset === 0}>
            {detector
              ? "Previous " + target
              : screen
                ? "Previous lines"
                : "Previous scenes"}
          </button>
          <button onClick={() => move(offset + 10)} disabled={!page?.more}>
            {detector
              ? "Next " + target
              : screen
                ? "Next lines"
                : "Next scenes"}
          </button>
        </div>
      )}
    </section>
  );
}

function Editor({
  video,
  api,
  root,
  asset,
  alternate,
}: Selected & { asset: string; alternate?: string | null }) {
  const [params] = useSearchParams();
  const captions = useCaptions();
  const captionTracks = useCaptionTracks(api, video.id, alternate);
  const first = Number(params.get("at") ?? 0);
  const start =
    Number.isSafeInteger(first) && first >= 0 && first < video.duration_ms
      ? first
      : 0;
  const src = "/api/v1/libraries/" + root.split("/").pop() + "/media/" + asset;
  const base = "/videos/" + video.id + "/masks";
  const movie = useRef<HTMLVideoElement>(null);
  const pendingSeek = useRef<number | undefined>(undefined);
  const metadataReady = useRef(false);
  const [at, time] = useViewState("TrackingPage.at" + video.id, start);
  const returning = useRestoredView("TrackingPage.at" + video.id);
  const [resumeAt] = useState(at);
  const [size, resize] = useState([0, 0]);
  const [playing, playingNow] = useState(false);
  const [scrubbing, scrub] = useState(false);
  const [catalog, update] = useState<Catalog>();
  const [retry, refresh] = useState(0);
  const [catalogError, catalogFail] = useState("");
  const [problem, warn] = useState("");
  const fragment = returning ? null : params.get("face");
  const sampleId = params.get("sample");
  const faceUrl = "/videos/" + video.id + "/face-anchors";
  const [picking, pick] = useState(false);
  const [anchors, found] = useState<Anchors>();
  const [detection, bind] = useViewState<string | undefined>(
    "TrackingPage.detection" + video.id,
    undefined,
  );
  const [faceError, faceFail] = useState("");
  const [loadingFace, loading] = useState(!!fragment);
  const [busy, lock] = useState(false);
  const [label, name] = useViewState(
    "TrackingPage.label" + video.id,
    "Object 1",
  );
  const [box, draw] = useViewState<Box | undefined>(
    "TrackingPage.box" + video.id,
    undefined,
  );
  const [points, mark] = useViewState<Point[]>(
    "TrackingPage.points" + video.id,
    [],
  );
  const [tool, change] = useViewState<"box" | "include" | "exclude">(
    "TrackingPage.tool" + video.id,
    "box",
  );
  const [duration, setDuration] = useViewState(
    "TrackingPage.duration" + video.id,
    0,
  );
  const [reverse, backwards] = useViewState(
    "TrackingPage.reverse" + video.id,
    false,
  );
  const [mode, style] = useViewState<Style>(
    "TrackingPage.mode" + video.id,
    "Highlight",
  );
  const [boxes, showBoxes] = useViewState(
    "TrackingPage.boxes" + video.id,
    true,
  );
  const [selection, select] = useViewState(
    "TrackingPage.selection" + video.id,
    params.get("track") ?? "",
  );
  const restoredSelection = useRef(returning ? selection : "");
  const [result, display] = useState<Result>();
  const stopAt = useRef<Overlay | undefined>(undefined);

  const handleTime = (ms: number) => {
    const end = stopAt.current;
    if (end && ms >= end.end) {
      seek(end.at);
      return;
    }
    time(ms);
  };
  const [previewAttempt, retryPreview] = useState(0);
  const [remove, confirm] = useState("");
  const drag = useRef<number[]>([]);
  const [anchor, anchorAt] = useViewState(
    "TrackingPage.anchor" + video.id,
    start,
  );
  const [reviewed, approve] = useState(false);
  const ticket = useRef(0);
  const selected = catalog?.items.find((item) => item.id === selection);
  const faceId = detection ?? selected?.prompt.detection_id;
  const [watched, watch] = useViewState<FaceTarget[]>(
    "TrackingPage.faces" + video.id,
    [],
  );
  const [hidden, hide] = useViewState<string[]>(
    "TrackingPage.hidden" + video.id,
    [],
  );
  const faceAt = detection ? anchor : (selected?.prompt.at_ms ?? 0);
  const targets = useMemo(
    () =>
      faceId && !watched.some((f) => f.id === faceId)
        ? addFace(watched, faceId, faceAt)
        : watched,
    [watched, faceId, faceAt],
  );
  const follows = useFaceFollows(api, video.id, targets, at);
  const follow = follows.rows.find((f) => f.id === faceId);
  const showFace = !faceId || (!!follow?.data && !hidden.includes(faceId));
  function keepFaces(exclude?: string) {
    return targets.filter(
      (t) => t.id !== exclude && follows.rows.some((row) => row.id === t.id),
    );
  }
  function removeFace(id: string) {
    const rest = keepFaces(id);
    if (id === faceId) reset();
    watch(rest);
    hide(hidden.filter((h) => rest.some((t) => t.id === h)));
  }
  function toggleFace(id: string) {
    hide((old) =>
      old.includes(id) ? old.filter((h) => h !== id) : [...old, id],
    );
  }
  const measured = useMaskFrame(result, at, api, base + "/" + selection);
  const last = result?.last ?? result?.frames.at(-1);
  const boundary = selected?.prompt.reverse ? result?.frames[0] : last;
  const frame =
    !scrubbing && !!size[0] && selected?.state === "committed" && measured;
  const activeJob = catalog?.items.find((item) => pending.includes(item.state));
  useEffect(() => {
    const ac = new AbortController();
    let timer: number;
    let retries = 0;
    async function read() {
      try {
        const list = await api<Catalog>(base, { signal: ac.signal });
        if (ac.signal.aborted) return;
        update(list);
        catalogFail("");
        retries = 0;
        if (list.items.some((item) => pending.includes(item.state)))
          timer = window.setTimeout(read, 1500);
      } catch (e) {
        if (ac.signal.aborted) return;
        update(undefined);
        display(undefined);
        const retryable =
          !(e instanceof RequestError) || e.status >= 500 || e.status === 429;
        if (retryable && retries < 2) {
          retries++;
          catalogFail("Reconnecting to mask tracks…");
          timer = window.setTimeout(read, 650 * retries);
        } else catalogFail(maskFailure(e));
      }
    }
    read();
    return () => {
      ac.abort();
      clearTimeout(timer);
    };
  }, [api, base, retry]);
  useEffect(() => {
    const ac = new AbortController();
    display(undefined);
    if (selected?.state === "committed") {
      const position = ticket.current;
      api<Result>(base + "/" + selected.id, { signal: ac.signal })
        .then((r) => {
          if (ac.signal.aborted) return;
          display(r);
          if (
            position === ticket.current &&
            movie.current?.paused &&
            restoredSelection.current !== selected.id
          )
            seek(r.frames[0].at);
          restoredSelection.current = "";
        })
        .catch(() => {
          if (!ac.signal.aborted) warn("The preview is no longer available.");
        });
    }
    return () => ac.abort();
  }, [api, base, selected?.id, selected?.state, previewAttempt]);
  useEffect(() => {
    const v = movie.current!;
    if (!v.requestVideoFrameCallback) return;
    let id = 0;
    const shown: VideoFrameRequestCallback = (_, meta) => {
      // A callback queued before a paused seek may still describe the old frame.
      // The seeked event owns the paused clock.
      if (!v.paused && !v.seeking)
        handleTime(Math.round(meta.mediaTime * 1000));
      id = v.requestVideoFrameCallback(shown);
    };
    id = v.requestVideoFrameCallback(shown);
    return () => v.cancelVideoFrameCallback(id);
  }, [video.duration_ms]);
  function seek(ms: number) {
    stopAt.current = undefined;
    const v = movie.current;
    if (!v) return;
    ticket.current++;
    v.pause();
    const target = Math.min(video.duration_ms - 1, Math.max(0, ms));
    scrub(true);
    time(target);
    // A mask or timeline selection can arrive before the video knows its clock.
    // Apply the newest requested time once metadata is available.
    if (!metadataReady.current) {
      pendingSeek.current = target;
      return;
    }
    pendingSeek.current = undefined;
    // Move inside the measured frame even when its PTS rounded down to a millisecond.
    v.currentTime = target === 0 ? 0 : (target + 0.5) / 1000;
  }
  async function playTrack() {
    if (!result || !movie.current) return;
    seek(result.frames[0].at);
    stopAt.current = last;
    try {
      await movie.current.play();
    } catch {
      stopAt.current = undefined;
      warn("Could not play this track.");
    }
  }
  function fromMeasurement(sample: Overlay, reverse: boolean) {
    if (!selected) return;
    reset();
    anchorAt(sample.at);
    seek(sample.at);
    draw(sample.box);
    name(selected.label);
    backwards(reverse);
    setDuration(selected.prompt.follow ? 0 : selected.prompt.duration_ms);
  }
  async function step(
    direction: "previous" | "next",
    from = at,
    restart?: MaskRun,
  ) {
    movie.current?.pause();
    const token = ++ticket.current;
    try {
      const f = await api<{ elapsed_ms: number }>(
        "/videos/" +
          video.id +
          "/frame?direction=" +
          direction +
          "&at_ms=" +
          from,
      );
      if (ticket.current !== token) return;
      if (restart) {
        reset();
        name(restart.label);
        backwards(restart.prompt.reverse);
        setDuration(restart.prompt.follow ? 0 : restart.prompt.duration_ms);
      }
      seek(f.elapsed_ms);
    } catch {
      if (ticket.current === token)
        warn("No frame available in this direction.");
    }
  }
  useEffect(() => {
    if (!fragment || !size[0]) return;
    const ac = new AbortController();
    const position = ticket.current;
    api<Anchors>(
      faceUrl +
        "?fragment_id=" +
        encodeURIComponent(fragment) +
        (sampleId ? "&detection_id=" + encodeURIComponent(sampleId) : ""),
      {
        signal: ac.signal,
      },
    )
      .then((data) => {
        if (ac.signal.aborted || position !== ticket.current) return;
        if (data.items[0]) selectFace(data.items[0]);
        else
          faceFail(
            "This face is no longer available. Choose a current detection.",
          );
      })
      .catch(() => {
        if (!ac.signal.aborted)
          faceFail(
            "Face selection unavailable. Check face indexing and permissions.",
          );
      })
      .finally(() => {
        if (!ac.signal.aborted) loading(false);
      });
    return () => ac.abort();
  }, [api, faceUrl, fragment, sampleId, size[0]]);
  useEffect(() => {
    found(undefined);
    if (!picking || scrubbing || playing) return;
    const ac = new AbortController();
    faceFail("");
    const timer = window.setTimeout(() => {
      api<Anchors>(faceUrl + "?at_ms=" + at, { signal: ac.signal })
        .then((data) => {
          if (!ac.signal.aborted) found(data);
        })
        .catch(() => {
          if (!ac.signal.aborted)
            faceFail(
              "Could not fetch face detections. Try selecting faces again.",
            );
        });
    }, 120);
    return () => {
      ac.abort();
      clearTimeout(timer);
    };
  }, [api, faceUrl, at, picking, playing, scrubbing]);
  async function playFromStart() {
    if (!movie.current) return;
    seek(0);
    try {
      await movie.current.play();
    } catch {
      warn("Could not start playback. Press Play video to try again.");
    }
  }
  function selectFace(face: FaceAnchor) {
    const next = addFace(keepFaces(), face.detection_id, face.at_ms);
    reset();
    watch(next);
    hide(
      hidden.filter(
        (h) => h !== face.detection_id && next.some((t) => t.id === h),
      ),
    );
    showBoxes(true);
    style("Highlight");
    seek(face.at_ms);
    anchorAt(face.at_ms);
    draw(face.box);
    bind(face.detection_id);
    name(face.label);
  }
  function reset() {
    watch([]);
    hide([]);
    restoredSelection.current = "";
    stopAt.current = undefined;
    pick(false);
    bind(undefined);
    faceFail("");
    ticket.current++;
    select("");
    display(undefined);
    draw(undefined);
    mark([]);
    change("box");
    warn("");
    confirm("");
    approve(false);
  }
  function choose(run: MaskRun) {
    if (run.id === selection && run.state === "committed") {
      confirm("");
      warn("");
      style("Highlight");
      if (result) seek(result.frames[0].at);
      else retryPreview((n) => n + 1);
      return;
    }
    reset();
    select(run.id);
    style("Highlight");
    seek(run.start_ms ?? run.prompt.at_ms);
  }
  function edit(run: MaskRun) {
    const p = run.prompt;
    reset();
    anchorAt(p.at_ms);
    seek(p.at_ms);
    draw(p.box);
    mark(p.points);
    name(run.label);
    setDuration(p.follow ? 0 : p.duration_ms);
    backwards(p.reverse);
  }
  function coords(e: PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    ];
  }
  function down(e: PointerEvent<HTMLDivElement>) {
    if (
      !size[0] ||
      playing ||
      busy ||
      scrubbing ||
      picking ||
      loadingFace ||
      e.button !== 0
    )
      return;
    const [x, y] = coords(e);
    if (tool !== "box" && box && anchor === at && !result) {
      if (points.length < 16)
        mark([...points, [x, y, tool === "include" ? 1 : 0]]);
      return;
    }
    reset();
    anchorAt(at);
    drag.current = [x, y];
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function move(e: PointerEvent<HTMLDivElement>) {
    if (!drag.current.length || !e.currentTarget.hasPointerCapture(e.pointerId))
      return;
    const [x, y] = coords(e),
      [a, b] = drag.current;
    draw([Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)]);
  }
  async function run() {
    if (!box || busy || !reviewed) return;
    lock(true);
    warn("");
    try {
      const { job_id } = await api<{ job_id: string }>(
        base,
        post({
          decision: "reviewed_local_nonpersonal",
          label,
          box,
          points,
          reverse,
          duration_ms: duration || 5000,
          follow: duration === 0,
          at_ms: anchor,
          detection_id: detection,
        }),
      );
      const keep = keepFaces();
      reset();
      watch(keep);
      hide(hidden);
      select(job_id);
      style("Highlight");
      refresh((i) => i + 1);
    } catch {
      warn(
        "Tracking could not start. Check the selection, review status and local model.",
      );
    } finally {
      lock(false);
    }
  }
  async function discard(run: MaskRun) {
    lock(true);
    try {
      if (pending.includes(run.state)) {
        const job = await api<{ revision: number }>("/jobs/" + run.id);
        await api(
          "/jobs/" + run.id + "/actions",
          post({ action: "cancel", expected_revision: job.revision }),
        );
      } else await api(base + "/" + run.id, { method: "DELETE" });
      if (run.id === selection) reset();
      confirm("");
      refresh((i) => i + 1);
    } catch {
      warn("Job status changed. Refresh the list and try again.");
      refresh((i) => i + 1);
    } finally {
      lock(false);
    }
  }
  const valid =
    box &&
    box[2] - box[0] >= 0.005 &&
    box[3] - box[1] >= 0.005 &&
    anchor === at &&
    !playing;
  const mask = frame
    ? "url(data:image/png;base64," + frame.png + ")"
    : undefined;
  const drawn =
    !!box && !!size[0] && anchor === at && !playing && !scrubbing && !result;
  return (
    <section className="tracking">
      <div className="tracking-desk">
        <article className="panel tracking-monitor">
          <div className="row tracking-bar">
            <span className="preview-status">
              <Layers3 size={16} /> Preview only
            </span>
            <div className="end">
              <TrackBoxToggle
                checked={mode !== "Off" && boxes}
                onChange={(visible) => {
                  if (visible && mode === "Off") style("Outline");
                  showBoxes(visible);
                }}
              />
            </div>
            <CaptionButton />
            {captionTracks.picker}
            <select
              aria-label="Mask style"
              value={mode}
              onChange={(e) => {
                const next = e.target.value as Style;
                if (next === "Outline") showBoxes(true);
                style(next);
              }}
            >
              {modes.map((m) => (
                <option key={m}>{m}</option>
              ))}
            </select>
          </div>
          <div className="tracking-stage">
            <div
              className="tracking-canvas"
              style={{
                aspectRatio: size[0] ? size[0] + "/" + size[1] : "16/9",
                width: size[0]
                  ? "min(100%, " + (52 * size[0]) / size[1] + "vh)"
                  : "100%",
              }}
              data-testid="mask-canvas"
              onPointerDown={down}
              onPointerMove={move}
              onPointerUp={(e) => {
                move(e);
                drag.current = [];
              }}
              onPointerCancel={() => {
                drag.current = [];
                draw(undefined);
              }}
            >
              <video
                ref={movie}
                playsInline
                preload="auto"
                src={src}
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  metadataReady.current = true;
                  resize([v.videoWidth, v.videoHeight]);
                  seek(
                    pendingSeek.current ??
                      (returning ? resumeAt : (result?.frames[0].at ?? start)),
                  );
                }}
                onPlay={() => playingNow(true)}
                onPause={() => playingNow(false)}
                onSeeking={() => scrub(true)}
                onSeeked={(e) => {
                  scrub(false);
                  time(Math.floor(e.currentTarget.currentTime * 1000));
                }}
                onTimeUpdate={(e) => {
                  if (
                    !("requestVideoFrameCallback" in HTMLVideoElement.prototype)
                  )
                    handleTime(Math.floor(e.currentTarget.currentTime * 1000));
                }}
                onError={() => {
                  warn("Video unavailable.");
                  display(undefined);
                  resize([0, 0]);
                }}
              />
              {frame && mode !== "Off" && mode !== "Outline" && (
                <div
                  className={"tracked-pixels " + mode.toLowerCase()}
                  data-testid="tracked-pixels"
                  data-pts={frame.pts}
                  style={{ maskImage: mask, WebkitMaskImage: mask }}
                />
              )}
              {picking &&
                !playing &&
                !scrubbing &&
                anchors?.items.map((face) => (
                  <button
                    key={face.detection_id}
                    type="button"
                    className="face-target"
                    aria-label={"Select " + face.label}
                    style={{
                      left: face.box[0] * 100 + "%",
                      top: face.box[1] * 100 + "%",
                      width: (face.box[2] - face.box[0]) * 100 + "%",
                      height: (face.box[3] - face.box[1]) * 100 + "%",
                    }}
                    onClick={() => selectFace(face)}
                  >
                    <span>{face.label}</span>
                  </button>
                ))}
              {frame && boxes && mode !== "Off" && showFace && (
                <TrackBox
                  box={frame.box}
                  label={selected.label}
                  color={follow?.color}
                />
              )}
              {drawn &&
                (!detection || (showFace && boxes && mode !== "Off")) && (
                  <TrackBox
                    box={box}
                    label={label}
                    color={follow?.color}
                    draft
                    hideName={!boxes || mode === "Off"}
                  />
                )}
              {boxes &&
                mode !== "Off" &&
                !scrubbing &&
                !!size[0] &&
                !picking &&
                follows.rows.map(
                  (row) =>
                    row.current &&
                    row.data &&
                    !hidden.includes(row.id) &&
                    !(row.id === faceId && (drawn || frame)) && (
                      <TrackBox
                        key={row.id}
                        box={row.current.box}
                        label={row.data.label}
                        color={row.color}
                      />
                    ),
                )}
              {drawn &&
                points.map(([x, y, include], i) => (
                  <i
                    key={i}
                    className={"prompt-dot " + (include ? "yes" : "no")}
                    style={{ left: x * 100 + "%", top: y * 100 + "%" }}
                  >
                    {include ? "+" : "−"}
                  </i>
                ))}
              {captions && (
                <TimedCaptions
                  tracks={captionTracks}
                  api={api}
                  video={video.id}
                  at={at}
                  end={video.duration_ms}
                />
              )}
            </div>
          </div>
          <div className="track-transport">
            <input
              aria-label="Tracking position"
              type="range"
              min={0}
              max={video.duration_ms - 1}
              step={1}
              value={Math.min(at, video.duration_ms - 1)}
              onChange={(e) => seek(+e.target.value)}
            />
            <div className="row">
              <button
                aria-label="Previous frame"
                onClick={() => step("previous")}
              >
                <StepBack size={17} />
              </button>
              <button
                className="primary"
                aria-label={playing ? "Pause video" : "Play video"}
                onClick={() =>
                  playing ? movie.current?.pause() : movie.current?.play()
                }
              >
                {playing ? <Pause size={18} /> : <Play size={18} />}
              </button>
              <button aria-label="Next frame" onClick={() => step("next")}>
                <StepForward size={17} />
              </button>
              <time>{formatElapsed(at)}</time>
              <small>/ {formatElapsed(video.duration_ms)}</small>
            </div>
            {result ? (
              <div className="row track-inspect">
                <small>
                  {frame
                    ? "Mask at frame PTS " + frame.pts
                    : "No mask at this frame"}
                </small>
                <small>
                  ·{" "}
                  {result.ranges
                    ? result.ranges.length + " windows"
                    : result.frames.length +
                      (result.frames.length === 1 ? " frame" : " frames")}{" "}
                  {result.device?.toUpperCase()}{" "}
                  {result.reason === "cut"
                    ? "· Stopped at scene cut"
                    : result.reason === "lost"
                      ? "· Tracking lost"
                      : result.reason === "gap"
                        ? "· Timestamp gap"
                        : result.reason === "limit"
                          ? "· Clip limit reached"
                          : ""}
                </small>
                {result.reason === "lost" && boundary && selected && (
                  <div className="track-loss">
                    <small role="status">
                      Last reliable mask at {formatElapsed(boundary.at)}. If the
                      subject is visible in the next unmasked frame, draw a new
                      box and add an Include point.
                    </small>
                    <button
                      disabled={playing || busy || scrubbing}
                      onClick={() =>
                        step(
                          selected.prompt.reverse ? "previous" : "next",
                          boundary.at,
                          selected,
                        )
                      }
                    >
                      Redraw at first miss
                    </button>
                  </div>
                )}
                <button
                  className="end"
                  onClick={() => seek(result.frames[0].at)}
                >
                  Go to mask
                </button>
                <div className="row track-playback">
                  <button onClick={playTrack} disabled={playing}>
                    <Play size={15} /> Play track
                  </button>
                  <button
                    onClick={() =>
                      frame &&
                      fromMeasurement(frame, !!selected?.prompt.reverse)
                    }
                    disabled={!frame || playing || busy}
                  >
                    Refine here
                  </button>
                  <button
                    onClick={() => fromMeasurement(result.frames[0], true)}
                    disabled={playing || busy || result.frames[0].at === 0}
                  >
                    Extend backward
                  </button>
                  <button
                    onClick={() => last && fromMeasurement(last, false)}
                    disabled={
                      playing || busy || !last || last.end >= video.duration_ms
                    }
                  >
                    Extend forward
                  </button>
                </div>
                <small>
                  Extension starts a new selection at the edge of this track.
                  Check the box and approve it before running.
                </small>
              </div>
            ) : follows.rows.length ? (
              <small>
                Play from here or choose Play from start. Use Box &amp; name to
                hide all face labels.
              </small>
            ) : (
              <small>
                Pause to select a face or drag a box around one object.
              </small>
            )}
          </div>
        </article>
        <aside className="panel card tracking-options">
          <h2 className="row">
            <ScanLine size={20} /> Object tracking
          </h2>
          <small>
            Pick faces in the video to follow them across shots. Switch each box
            on or off during playback.
          </small>
          <button
            disabled={!size[0] || busy || loadingFace}
            aria-pressed={picking}
            onClick={() => {
              movie.current?.pause();
              faceFail("");
              pick(!picking);
            }}
          >
            <ScanFace size={16} />
            {picking
              ? "Done selecting"
              : follows.rows.length
                ? "Add a face"
                : "Select a face"}
          </button>
          {loadingFace && <small role="status">Loading face selection…</small>}
          {picking && (
            <div className="face-picks">
              {anchors?.items.length ? (
                <>
                  <small>Choose a face to snap to its measured frame.</small>
                  <div className="row">
                    {anchors.items.map((face) => (
                      <button
                        key={face.detection_id}
                        onClick={() => selectFace(face)}
                      >
                        {face.label}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                !faceError && (
                  <small>
                    {playing
                      ? "Pause to see detections."
                      : !anchors
                        ? "Looking for faces…"
                        : anchors.available
                          ? "No measured face here. Move to another frame."
                          : "Index faces for this recording first."}
                  </small>
                )
              )}
              <Link to={root + "/people?kind=face&source=" + video.id}>
                Browse indexed faces
              </Link>
            </div>
          )}
          {faceError && <p role="alert">{faceError}</p>}
          {follows.rows.length > 0 && (
            <FaceFollow
              rows={follows.rows}
              hidden={hidden}
              toggle={toggleFace}
              remove={removeFace}
              retry={follows.retry}
              seek={seek}
              play={playFromStart}
              people={root + "/people?kind=face&source=" + video.id}
              clear={reset}
            />
          )}
          <h3 className="sam-heading">Mask this shot</h3>
          <small>SAM 2.1 Tiny · Local video segmentation</small>
          {detection && follow?.data && (
            <small role="status">
              Mask target · <bdi>{follow.data.label}</bdi> at{" "}
              {formatElapsed(anchor)}. Return to this frame to start masking.
            </small>
          )}
          <div className="row prompt-tools">
            <button
              aria-pressed={tool === "box" && !picking}
              onClick={() => {
                pick(false);
                change("box");
              }}
            >
              <BoxSelect size={15} /> Box
            </button>
            <button
              aria-pressed={tool === "include"}
              disabled={!drawn}
              onClick={() => change("include")}
            >
              <CirclePlus size={15} /> Include
            </button>
            <button
              aria-pressed={tool === "exclude"}
              disabled={!drawn}
              onClick={() => change("exclude")}
            >
              <CircleMinus size={15} /> Exclude
            </button>
          </div>
          {tool !== "box" && drawn && (
            <>
              <small>
                Click the image to {tool} a point. {points.length}/16
              </small>
              <details>
                <summary>Enter a point in pixels</summary>
                <form
                  className="pixels"
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (points.length >= 16) return;
                    const data = new FormData(e.currentTarget);
                    const x = Number(data.get("x")) / size[0];
                    const y = Number(data.get("y")) / size[1];
                    mark([...points, [x, y, tool === "include" ? 1 : 0]]);
                  }}
                >
                  {["x", "y"].map((axis, i) => (
                    <label key={axis}>
                      Point {axis.toUpperCase()}
                      <input
                        type="number"
                        required
                        name={axis}
                        min={0}
                        max={size[i] - 1}
                      />
                    </label>
                  ))}
                  <button type="submit" disabled={points.length >= 16}>
                    Add point
                  </button>
                </form>
              </details>
            </>
          )}
          <div className="row">
            <button
              onClick={() => {
                reset();
                anchorAt(at);
                draw([0.25, 0.25, 0.75, 0.75]);
              }}
              disabled={!size[0] || playing || loadingFace}
            >
              Center box
            </button>
            {drawn && points.length > 0 && (
              <button
                aria-label="Undo last point"
                onClick={() => mark(points.slice(0, -1))}
              >
                <Undo2 size={16} />
              </button>
            )}
            <button className="end" onClick={reset}>
              Clear
            </button>
          </div>
          {box && drawn && (
            <details>
              <summary>Adjust box in pixels</summary>
              <div className="pixels">
                {["Left", "Top", "Right", "Bottom"].map((title, i) => (
                  <label key={title}>
                    {title}
                    <input
                      type="number"
                      min={0}
                      max={size[i % 2]}
                      value={Math.round(box[i] * size[i % 2])}
                      onChange={(e) => {
                        const next = [...box] as Box;
                        next[i] = Math.max(
                          0,
                          Math.min(1, +e.currentTarget.value / size[i % 2]),
                        );
                        draw(next);
                      }}
                    />
                  </label>
                ))}
              </div>
            </details>
          )}
          <ObjectLookup key={video.id} />
          <label>
            Track name
            <input
              value={label}
              maxLength={64}
              onChange={(e) => name(e.target.value)}
            />
          </label>
          <div className="tracking-inputs">
            <label>
              Direction
              <select
                value={reverse ? "back" : "forward"}
                onChange={(e) => backwards(e.target.value === "back")}
              >
                <option value="forward">Forward</option>
                <option value="back">Backward</option>
              </select>
            </label>
            <label>
              Length
              <select
                value={duration}
                onChange={(e) => setDuration(+e.target.value)}
              >
                <option value="0">Until cut or loss</option>
                <option value="250">0.25 s preview</option>
                {[500, 1000, 2000, 5000].map((t) => (
                  <option key={t} value={t}>
                    {t / 1000} s
                  </option>
                ))}
              </select>
            </label>
          </div>
          <small>
            {duration === 0
              ? "Follow the target through this shot in successive windows. "
              : "Preview up to 120 frames. "}
            Tracking stops at a cut, gap or lost subject.
          </small>
          {box && (
            <label className="row confirm-mask">
              <input
                type="checkbox"
                checked={reviewed}
                onChange={(e) => approve(e.target.checked)}
              />
              I reviewed this non-personal clip and approve local masking.
            </label>
          )}
          {catalog && !catalog.available ? (
            <p role="status">SAM 2.1 is missing. See the model setup guide.</p>
          ) : (
            <button
              className="primary"
              onClick={run}
              disabled={
                !catalog ||
                !!activeJob ||
                !valid ||
                (!!detection && !follow?.data) ||
                !reviewed ||
                !label.trim() ||
                busy
              }
            >
              Track &amp; mask
            </button>
          )}
          {activeJob && (
            <div className="row" role="status">
              <Link to={root + "/jobs/" + activeJob.id}>
                Tracking · {activeJob.state}{" "}
                {activeJob.reason.includes("/")
                  ? activeJob.reason + " frames"
                  : ""}
              </Link>
              <button disabled={busy} onClick={() => discard(activeJob)}>
                Cancel tracking
              </button>
            </div>
          )}
          {catalogError && (
            <p role="alert">
              {catalogError}{" "}
              <button onClick={() => refresh((i) => i + 1)}>Retry masks</button>
            </p>
          )}
          {problem && <p role="alert">{problem}</p>}
        </aside>
      </div>
      <section className="panel card mask-list">
        <div className="row">
          <h2>Mask tracks</h2>
          <small>{catalog?.items.length ?? 0}</small>
          <button className="end" onClick={() => refresh((i) => i + 1)}>
            Refresh
          </button>
        </div>
        {catalog && !catalog.items.length && (
          <p>
            Tracked objects will appear here. The original video stays
            unchanged.
          </p>
        )}
        {catalog?.items.map((run) => (
          <div key={run.id} className="row saved-mask">
            <button
              aria-pressed={selection === run.id}
              onClick={() => choose(run)}
            >
              {run.label}
            </button>
            <small>
              {run.state === "committed" &&
              run.start_ms != null &&
              run.end_ms != null
                ? formatElapsed(run.start_ms) +
                  " – " +
                  formatElapsed(run.end_ms)
                : run.state}
            </small>
            {run.state === "failed" && (
              <span>Try a tighter box or shorter clip.</span>
            )}
            {run.state === "committed" && (
              <RenameMask
                key={run.id + run.revision}
                run={run}
                video={video.id}
                api={api}
                refresh={() => refresh((i) => i + 1)}
              />
            )}
            <button
              className={run.state === "committed" ? "" : "end"}
              onClick={() => edit(run)}
            >
              Edit as new
            </button>
            {!pending.includes(run.state) &&
              (remove === run.id ? (
                <>
                  <button onClick={() => discard(run)} disabled={busy}>
                    Delete mask
                  </button>
                  <button onClick={() => confirm("")}>Keep</button>
                </>
              ) : (
                <button
                  aria-label={"Remove " + run.label}
                  onClick={() => confirm(run.id)}
                >
                  <Trash2 size={16} />
                </button>
              ))}
          </div>
        ))}
      </section>
      {(["scene", "ocr", "object", "sound"] as const).map((kind) => (
        <RecordingAnalysis
          key={video.id + kind}
          kind={kind}
          api={api}
          video={video}
          root={root}
          seek={seek}
        />
      ))}
    </section>
  );
}
