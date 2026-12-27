import {
  CaptionButton,
  CaptionLines,
  useCaptions,
  useCaptionTracks,
} from "./Captions";
import { CatalogShelf } from "../library/RecordingShelf";
import {
  useInvalidateResults,
  useSearchOrigin,
  useViewState,
} from "../../app/ViewHistory";
import {
  ArrowLeft,
  StepBack,
  StepForward,
  ScanLine,
  FileText,
  ListVideo,
} from "lucide-react";
import { Reindex } from "./Reindex";
import { TranscriptExport } from "./TranscriptExport";
import { RegionExport } from "./RegionExport";
import { OutlineBrowser } from "./OutlineBrowser";
import { IndexedFrames } from "./IndexedFrames";
import { TrackBoxToggle } from "./TrackBox";
import { PlayerTracks, useTimeline } from "./PlayerTracks";
import { CueTrack } from "./CueTrack";
import { VideoInsights } from "./VideoInsights";
import "./review.css";
import { Compare } from "./Compare";
import { useState, useRef, useEffect, useMemo } from "react";
import {
  useNavigate,
  useParams,
  useSearchParams,
  Link,
} from "react-router-dom";
import { formatElapsed, parseElapsed } from "./clock";
import type { Client } from "../../api/client";
interface Cue {
  provenance?: string;
  version: number;
  id: string;
  start_ms: number;
  end_ms: number;
  text: string;
  language: string;
}
interface Props {
  recording?: string;
  epoch: string;
  editable: boolean;
  api: Client;
  root: string;
  prefix: string;
}
interface Playback {
  alternate_language?: string | null;
  local_retrieval: boolean;
  frame_count: number;
  clip_count?: number | null;
  speech: boolean;
  mime: string;
  asset_id: string;
  duration_ms: number;
}
import { CorrectionForm } from "./CorrectionForm";
export function ReviewPage({
  api,
  root,
  prefix,
  editable,
  epoch,
  recording,
}: Props) {
  const paramsVideo = useParams().video;
  const video = recording ?? paramsVideo;
  const [params] = useSearchParams();
  const graph = params.get("from") === "graph";
  const origin = useSearchOrigin();
  const invalidateResults = useInvalidateResults();
  const navigate = useNavigate();
  const at = Number(params.get("at") ?? 0);
  const media = useRef<HTMLVideoElement>(null);
  const [clock, setClock] = useViewState("ReviewPage.clock" + video, at);
  const [entry, setEntry] = useViewState("ReviewPage.entry" + video, "");
  const [data, setData] = useState<{ manifest: Playback; cues: Cue[] }>();
  const [error, setError] = useState("");
  const captions = useCaptions();
  const captionTracks = useCaptionTracks(
    api,
    video,
    data?.manifest.alternate_language,
  );
  const { mode, originals } = captionTracks;
  const displayCues = useMemo<Cue[]>(() => {
    const primary = data?.cues ?? [];
    if (mode === "whisper") return primary;
    const source = originals.map((c) => ({
      ...c,
      version: 0,
      provenance: "original",
    }));
    return mode === "original"
      ? source
      : [...primary, ...source].sort((a, b) => a.start_ms - b.start_ms);
  }, [mode, originals, data?.cues]);
  const canEditTranscript = editable && mode === "whisper";
  const [filter, setFilter] = useViewState("ReviewPage.filter" + video, "");
  const [bracket, setBracket] = useState("");
  const [selected, setSelected] = useViewState<string | undefined>(
    "ReviewPage.selected" + video,
    undefined,
  );
  const [pending, setPending] = useState(false);
  const frameQueue = useRef<string[] | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    setPending(false);
    setData(undefined);
    setError("");
    Promise.all([
      api<Playback>("/videos/" + video + "/playback", options),
      api<{ items: Cue[] }>("/videos/" + video + "/window", options),
    ])
      .then(([manifest, window]) => {
        if (!Number.isSafeInteger(at) || at < 0 || at >= manifest.duration_ms)
          throw Error();
        if (!controller.signal.aborted)
          setData({ manifest, cues: window.items });
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("This item is unavailable");
      });
    return () => {
      frameQueue.current = null;
      controller.abort();
    };
  }, [api, video, at]);
  async function step(direction: string) {
    // Keep distinct key presses while a seek is pending. Moving the playhead
    // manually or navigating away invalidates the entire request chain.
    if (frameQueue.current) {
      if (direction !== "refine" && frameQueue.current[0] !== "refine")
        frameQueue.current.push(direction);
      return;
    }
    const queue = [direction];
    frameQueue.current = queue;
    media.current?.pause();
    let position = media.current
      ? Math.floor(media.current.currentTime * 1000 + 1e-6)
      : clock;
    setBracket("");
    setError("");
    setPending(true);
    try {
      while (queue.length) {
        const result = await api<{
          elapsed_ms: number;
          brackets?: {
            lower: number | null;
            upper: number;
            present: boolean;
          }[];
        }>(
          "/videos/" +
            video +
            "/frame?at_ms=" +
            position +
            "&direction=" +
            queue[0],
        );
        if (frameQueue.current !== queue) return;
        if (result.brackets) {
          const change = result.brackets.find(
            (b) => b.present && b.lower !== null,
          );
          setBracket(
            change && change.lower !== null
              ? formatElapsed(change.lower) +
                  " – " +
                  formatElapsed(change.upper) +
                  " · " +
                  (change.upper - change.lower) +
                  " ms"
              : "No measured onset in this window",
          );
          break;
        }
        position = result.elapsed_ms;
        applySeek(position);
        queue.shift();
      }
    } catch {
      if (frameQueue.current === queue)
        setError("No frame available at this position.");
    } finally {
      if (frameQueue.current === queue) {
        frameQueue.current = null;
        setPending(false);
      }
    }
  }
  function seek(ms: number) {
    frameQueue.current = null;
    setPending(false);
    setBracket("");
    applySeek(ms);
  }
  function applySeek(ms: number) {
    if (!media.current || !data || ms < 0 || ms >= data.manifest.duration_ms)
      return;
    media.current.currentTime = ms / 1000;
    setClock(ms);
  }
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (
        !data ||
        (e.repeat && frameQueue.current !== null) ||
        e.altKey ||
        e.metaKey ||
        e.ctrlKey ||
        e.isComposing
      )
        return;
      if (
        e.target instanceof HTMLElement &&
        e.target.closest("input,textarea,select,[contenteditable],video")
      )
        return;
      if (e.key === "," || e.key === ".") {
        e.preventDefault();
        void step(e.key === "," ? "previous" : "next");
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  const [tracks, showTracks] = useViewState("ReviewPage.tracks" + video, false);
  const timeline = useTimeline(
    api,
    video,
    !!data && editable && tracks,
    root,
    clock,
    media,
  );
  const editorCue = data?.cues.find((c) => c.id === selected) ?? data?.cues[0];
  const visibleCues = displayCues.filter(
    (c) =>
      c.text.toLocaleLowerCase().includes(filter.toLocaleLowerCase()) ||
      timeline
        .overlap(c)
        .toLocaleLowerCase()
        .includes(filter.toLocaleLowerCase()),
  );
  const active = (cue: Cue) => cue.start_ms <= clock && clock < cue.end_ms;
  const transcript = (
    <section className="panel card transcript">
      <div className="row">
        <h2 className="row">
          <ListVideo size={19} />
          Transcript
        </h2>
        <input
          type="search"
          aria-label="Filter transcript"
          value={filter}
          placeholder="Filter transcript"
          onChange={(e) => setFilter(e.target.value)}
        />
      </div>
      {!visibleCues.length && <p>No matching subtitles in this window</p>}
      {visibleCues.map((c) => (
        <button
          key={c.id}
          aria-pressed={active(c)}
          onClick={() => {
            if (c.provenance !== "original") setSelected(c.id);
            seek(c.start_ms);
          }}
        >
          <FileText size={16} />
          <time className="timecode">
            {formatElapsed(c.start_ms)} – {formatElapsed(c.end_ms)}
          </time>
          <span dir="auto" lang={c.language}>
            {mode === "both" && (
              <small className="cue-voices">
                {c.provenance === "original" ? "Original" : "Whisper"}
              </small>
            )}
            {timeline.overlap(c) && (
              <small className="cue-voices">
                Overlapping speech · {timeline.overlap(c)}
              </small>
            )}
            {c.text}
          </span>
        </button>
      ))}
    </section>
  );
  return (
    <>
      <div className="row">
        {!recording && <h1>Review moment</h1>}
        {editable && video && data?.manifest.mime.startsWith("video/") && (
          <Link to={root + "/tracking?source=" + video + "&at=" + clock}>
            Tracking &amp; masks
          </Link>
        )}
        {editable && video && (
          <Link to={root + "/people?source=" + video}>Faces &amp; voices</Link>
        )}
        <Link
          className="end row back"
          to={graph ? root + "/graph" : (origin ?? root + "/search")}
          onClick={(event) => {
            if (
              !graph &&
              origin &&
              event.button === 0 &&
              !event.metaKey &&
              !event.ctrlKey &&
              !event.altKey &&
              !event.shiftKey
            ) {
              event.preventDefault();
              navigate(-1);
            }
          }}
        >
          <ArrowLeft size={16} /> {graph ? "Back to graph" : "Back to search"}
        </Link>
      </div>
      {!recording && video && (
        <CatalogShelf api={api} root={root} source={video} reviewPage />
      )}
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <div className={recording ? "review player-review" : "review"}>
            <section className="panel monitor" aria-label="Source player">
              <div className="stage">
                <video
                  controls
                  playsInline
                  ref={media}
                  src={"/api/v1" + prefix + "/media/" + data.manifest.asset_id}
                  onLoadedMetadata={() =>
                    seek(clock < data.manifest.duration_ms ? clock : at)
                  }
                  onTimeUpdate={(e) =>
                    setClock(Math.floor(e.currentTarget.currentTime * 1000))
                  }
                  onError={() => {
                    setData(undefined);
                    setError("Playback unavailable");
                  }}
                />
                {timeline.overlay}
                {captions && <CaptionLines at={clock} cues={displayCues} />}
              </div>
              <div className="transport row">
                <div className="times timecode">
                  <time>{formatElapsed(clock)}</time>{" "}
                  <small>/ {formatElapsed(data.manifest.duration_ms)}</small>
                </div>
                <button
                  aria-label="Previous frame"
                  title="Previous frame (,)"
                  disabled={pending || clock === 0}
                  onClick={() => step("previous")}
                >
                  <StepBack size={16} />
                  <span>Previous frame</span>
                </button>
                <button
                  aria-label="Next frame"
                  title="Next frame (.)"
                  disabled={pending}
                  onClick={() => step("next")}
                >
                  <StepForward size={16} />
                  <span>Next frame</span>
                </button>
                <button onClick={() => seek(Math.max(clock - 5000, 0))}>
                  −5 s
                </button>
                <button
                  onClick={() =>
                    seek(Math.min(clock + 5000, data.manifest.duration_ms - 1))
                  }
                >
                  +5 s
                </button>
                <CaptionButton />
                {captionTracks.picker}
                {editable && (
                  <button
                    aria-pressed={tracks}
                    onClick={() => showTracks(!tracks)}
                  >
                    Show tracks
                  </button>
                )}
                {editable && (
                  <TrackBoxToggle
                    checked={tracks && timeline.boxes}
                    onChange={(value) => {
                      if (value) showTracks(true);
                      timeline.showBoxes(value);
                    }}
                  />
                )}
              </div>
              <CueTrack
                previews={
                  video && data.manifest.mime.startsWith("video/")
                    ? "/api/v1" + prefix + "/videos/" + video
                    : undefined
                }
                duration={data.manifest.duration_ms}
                clock={clock}
                cues={displayCues}
                seek={seek}
              />
              {video && editable && tracks && (
                <PlayerTracks
                  state={timeline}
                  video={video}
                  root={root}
                  seek={seek}
                />
              )}
              {video && (
                <VideoInsights
                  key={epoch + video + data.manifest.asset_id}
                  api={api}
                  editable={editable}
                  video={video}
                  duration={data.manifest.duration_ms}
                  cues={data.cues}
                  clock={clock}
                  seek={(ms) => {
                    media.current?.pause();
                    seek(ms);
                  }}
                />
              )}
            </section>
            {recording && transcript}
            <aside className="panel card">
              <h2 className="row">
                <ScanLine className="accent" size={19} />
                Evidence
              </h2>
              <p>
                {mode === "original"
                  ? "Original subtitles · Read only"
                  : mode === "both"
                    ? "Whisper and original subtitles · Search uses Whisper"
                    : data.cues.length === 0
                      ? "No transcript available"
                      : data.cues[0].provenance === "asr"
                        ? "Whisper · Automatic transcript · Estimated timing"
                        : "Supplied subtitles · Cue timing"}
              </p>
              <form
                className="jump"
                onSubmit={(e) => {
                  e.preventDefault();
                  try {
                    const ms = parseElapsed(entry);
                    if (ms >= data.manifest.duration_ms) throw Error();
                    seek(ms);
                    setError("");
                  } catch {
                    setError(
                      "Enter a valid elapsed time inside this recording",
                    );
                  }
                }}
              >
                <input
                  aria-label="Source time"
                  placeholder="HH:MM:SS.mmm"
                  value={entry}
                  onChange={(e) => setEntry(e.target.value)}
                />
                <button>Go to time</button>
              </form>
              <hr />
              <h2>Visual change</h2>
              <p>
                Inspect the two seconds on either side of the playhead for a
                change to blue.
              </p>
              <button disabled={pending} onClick={() => step("refine")}>
                Refine color change
              </button>
              <p role="status" className="timecode accent">
                {bracket}
              </p>
              {editable && video && (
                <Reindex
                  api={api}
                  root={root}
                  video={video}
                  manifest={data.manifest}
                  automatic={data.cues[0]?.provenance === "asr"}
                  language={data.cues[0]?.language}
                  corrected={data.cues.some((c) => c.version > 0)}
                />
              )}
              {canEditTranscript && editorCue && <hr />}
              {canEditTranscript && data.cues.length > 1 && (
                <select
                  aria-label="Subtitle to correct"
                  value={editorCue?.id}
                  onChange={(e) => setSelected(e.target.value)}
                >
                  {data.cues.map((c, i) => (
                    <option key={c.id} value={c.id}>
                      {i + 1} · {formatElapsed(c.start_ms)}
                    </option>
                  ))}
                </select>
              )}
              {canEditTranscript &&
                data.cues
                  .filter((c) => c.id === editorCue?.id)
                  .map((c) => (
                    <CorrectionForm
                      key={c.id + ":" + c.version}
                      api={api}
                      video={video!}
                      cue={c}
                      epoch={epoch}
                      onChange={(text, version) => {
                        invalidateResults();
                        setData({
                          ...data,
                          cues: data.cues.map((row) =>
                            row === c ? { ...c, text, version } : row,
                          ),
                        });
                      }}
                    />
                  ))}
            </aside>
          </div>
          {editable && video && data.manifest.mime.startsWith("video/") && (
            <RegionExport
              key={"region-" + video + "-" + data.manifest.asset_id}
              api={api}
              video={video}
              duration={data.manifest.duration_ms}
            />
          )}
          {canEditTranscript && video && data.cues.length > 0 && (
            <TranscriptExport
              key={
                "export:" + video + ":" + data.cues.map((c) => c.version).join()
              }
              api={api}
              video={video}
            />
          )}
          {video && (
            <OutlineBrowser
              editable={editable}
              key={"outline-" + video}
              api={api}
              video={video}
              clock={Math.max(
                0,
                Math.min(data.manifest.duration_ms - 1, clock),
              )}
              seek={(ms) => {
                media.current?.pause();
                seek(ms);
              }}
            />
          )}
          {video && data.manifest.frame_count > 0 && (
            <IndexedFrames
              key={video}
              api={api}
              video={video}
              count={data.manifest.frame_count}
              seek={(ms) => {
                media.current?.pause();
                seek(ms);
              }}
            />
          )}
          {data.manifest.local_retrieval && video && (
            <Compare
              key={video + ":" + data.cues.map((c) => c.version).join()}
              api={api}
              video={video}
              seek={seek}
            />
          )}
          {!recording && transcript}
        </>
      )}
    </>
  );
}
