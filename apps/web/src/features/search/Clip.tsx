import {
  CaptionButton,
  TimedCaptions,
  useCaptions,
  useCaptionTracks,
} from "../review/Captions";
import { log } from "../../telemetry";
import "./clip.css";
import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import {
  Link,
  useParams,
  useLocation,
  useNavigate,
  type LinkProps,
} from "react-router-dom";
import {
  Play,
  X,
  RotateCcw,
  ExternalLink,
  AudioLines,
  SkipForward,
  Repeat,
} from "lucide-react";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { PosterOverlay } from "../library/Preview";
import { LayerControls, PlayingTracks, TrackLayer } from "./PreviewTracks";

import {
  clipBounds,
  matchAt,
  matchEnd,
  readContext,
  type Timing,
  type Context,
} from "./clipBounds";

// Use durations already listed by Search. Opening a preview always checks
// playback access and the current media duration again.
export const ClipCatalog = createContext<{
  recordings?: { id: string; duration_ms: number | null }[];
  context: Context;
} | null>(null);

export function timeSpan(start: number, end: number) {
  return (
    formatElapsed(start) + (start === end ? "" : " – " + formatElapsed(end))
  );
}

type Hit = Timing & {
  video_id: string;
  title: string;
  excerpt?: string;
};
type Channel = "visual" | "transcript" | "combined" | "tracks";
type Props = {
  api: Client;
  hit: Hit;
  channel?: Channel;
  startAtScene?: boolean;
};
// Push only an opaque key. Back closes the dialog without reloading search or
// putting the query, media identifiers or excerpts in browser history.
function usePreview(props: Props, destination?: LinkProps["to"]) {
  const [key] = useState(() => crypto.randomUUID());
  const location = useLocation();
  const navigate = useNavigate();
  const open = () =>
    navigate(
      {
        pathname: location.pathname,
        search: location.search,
        hash: location.hash,
      },
      {
        state: {
          ...location.state,
          viewKey: location.state?.viewKey ?? location.key,
          preview: key,
        },
        preventScrollReset: true,
      },
    );
  const player =
    location.state?.preview === key &&
    createPortal(
      <Player
        {...props}
        destination={destination}
        close={() => navigate(-1)}
      />,
      document.body,
    );
  return { open, player };
}

export function ClipLink({
  api,
  hit,
  channel,
  startAtScene,
  onClick,
  to,
  children,
  ...link
}: Props & LinkProps) {
  const { open, player } = usePreview({ api, hit, channel, startAtScene }, to);
  const playable = hit.end_ms > (hit.clip_start_ms ?? hit.start_ms);
  return (
    <>
      <Link
        {...link}
        to={to}
        aria-haspopup={playable ? "dialog" : undefined}
        onClick={(e) => {
          onClick?.(e);
          if (
            !playable ||
            e.defaultPrevented ||
            e.button !== 0 ||
            e.altKey ||
            e.shiftKey ||
            e.metaKey ||
            e.ctrlKey
          )
            return;
          e.preventDefault();
          open();
        }}
      >
        <PosterOverlay.Provider value={TrackLayer}>
          {children}
        </PosterOverlay.Provider>
      </Link>
      {player}
    </>
  );
}

export function Clip(props: Props) {
  const { hit } = props;
  const { open, player } = usePreview(props);
  const catalog = useContext(ClipCatalog);
  if (!(hit.end_ms > (hit.clip_start_ms ?? hit.start_ms))) return null;
  const duration = catalog?.recordings?.find(
    (r) => r.id === hit.video_id,
  )?.duration_ms;
  const bounds =
    catalog && duration ? clipBounds(hit, catalog.context, duration) : null;
  const length = matchEnd(hit) - hit.start_ms;
  return (
    <>
      <button
        className="clip-trigger"
        type="button"
        aria-haspopup="dialog"
        onClick={open}
      >
        <span>
          <Play size={15} fill="currentColor" />
          Play clip
        </span>
        <small>
          {bounds
            ? "Preview " + timeSpan(bounds.start, bounds.end)
            : length
              ? length / 1000 + " s match"
              : "Frame"}
        </small>
      </button>
      {player}
    </>
  );
}

function Player({
  api,
  hit,
  channel = "combined",
  startAtScene = false,
  close,
  destination,
}: Props & { close: () => void; destination?: LinkProps["to"] }) {
  const { id } = useParams();
  const location = useLocation();
  const dialog = useRef<HTMLDialogElement>(null);
  const media = useRef<HTMLVideoElement>(null);
  const [context] = useState(readContext);
  const anchor = matchAt(hit);
  const first = hit.samples?.first;
  const last = hit.samples?.last;
  const from = hit.start_ms,
    to = matchEnd(hit);
  const [duration, setDuration] = useState(0);
  const [full, setFull] = useState(false);
  const [bounds, setBounds] = useState<{ start: number; end: number } | null>(
    null,
  );
  const [at, seek] = useState(from);
  const [playing, setPlaying] = useState(false);
  const [looping, setLooping] = useState(false);
  const repeat = useRef(false);
  const [audio, isAudio] = useState(false);
  const captions = useCaptions();
  const [alternate, setAlternate] = useState<string | null>();
  const captionTracks = useCaptionTracks(api, hit.video_id, alternate);
  const [error, fail] = useState(false);
  const { start, end } = full
    ? { start: 0, end: duration }
    : (bounds ?? { start: from, end: to });

  function goTo(ms: number) {
    media.current!.currentTime = ms / 1000;
    seek(ms);
  }
  function play() {
    const node = media.current;
    if (!node || start === end) return;
    if (node.currentTime * 1000 >= end || node.currentTime * 1000 < start)
      goTo(start);
    node.play().catch(() => setPlaying(false));
  }
  useLayoutEffect(() => {
    const node = media.current!,
      modal = dialog.current!;
    modal.showModal();
    log("DEBUG", "preview.open");
    const abort = new AbortController();
    setBounds(null);
    setFull(false);
    setAlternate(undefined);
    fail(false);
    api<{
      asset_id: string;
      duration_ms: number;
      mime: string;
      alternate_language?: string | null;
    }>("/videos/" + hit.video_id + "/playback", { signal: abort.signal })
      .then((data) => {
        if (abort.signal.aborted) return;
        const timing = {
          start_ms: from,
          end_ms: to,
          samples: first != null && last != null ? { first, last } : undefined,
        };
        if (!id || !clipBounds(timing, context, data.duration_ms))
          throw Error();
        isAudio(data.mime.startsWith("audio/"));
        setAlternate(data.alternate_language);
        node.onloadedmetadata = () => {
          // A browser may report a slightly shorter duration than the container.
          const duration = Math.min(
            data.duration_ms,
            Math.round(node.duration * 1000),
          );
          const window = clipBounds(timing, context, duration);
          if (!window) return fail(true);
          // Exit suggestions already include the lead-in. Keep the user's
          // extra context seekable without starting in a preceding scene.
          const initial = startAtScene ? from : window.start;
          node.currentTime = initial / 1000;
          seek(initial);
          setDuration(duration);
          setBounds(window);
        };
        node.src = "/api/v1/libraries/" + id + "/media/" + data.asset_id;
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => {
      abort.abort();
      node.onloadedmetadata = null;
      node.pause();
      node.removeAttribute("src");
      node.load();
      modal.close();
      log("DEBUG", "preview.close");
    };
  }, [api, id, hit.video_id, from, to, context, first, last, startAtScene]);

  useLayoutEffect(() => {
    if (!bounds || start === end) return;
    const node = media.current!;
    let tick = 0;
    function update() {
      const now = node.currentTime * 1000;
      if (now >= end || node.ended) {
        if (repeat.current) {
          const replay = node.ended;
          node.currentTime = start / 1000;
          seek(start);
          if (replay) node.play().catch(() => setPlaying(false));
          return;
        }
        node.pause();
        if (now > end) node.currentTime = end / 1000;
        seek(end);
      } else seek(Math.max(start, Math.round(now)));
    }
    function loop() {
      update();
      if (!node.paused) tick = requestAnimationFrame(loop);
    }
    node.onplaying = () => {
      cancelAnimationFrame(tick);
      loop();
    };
    node.ontimeupdate = update;
    node.play().catch(() => setPlaying(false));
    return () => {
      node.onplaying = node.ontimeupdate = null;
      cancelAnimationFrame(tick);
    };
  }, [bounds, start, end]);
  return (
    <dialog
      className="clip-player"
      ref={dialog}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      aria-label="Clip preview"
      onKeyDown={(e) => {
        if (
          !bounds ||
          start === end ||
          e.metaKey ||
          e.ctrlKey ||
          e.altKey ||
          e.target instanceof HTMLInputElement ||
          e.target instanceof HTMLSelectElement
        )
          return;
        switch (e.key.toLowerCase()) {
          case "j":
            goTo(Math.max(start, at - 5000));
            break;
          case "k":
            if (playing) media.current?.pause();
            else play();
            break;
          case "l":
            goTo(Math.min(end, at + 5000));
            break;
          default:
            return;
        }
        e.preventDefault();
      }}
    >
      <header className="row">
        <strong dir="auto">{hit.title}</strong>
        <CaptionButton />
        <button className="end" onClick={close} aria-label="Close clip">
          <X size={18} />
        </button>
      </header>
      {!error && captionTracks.picker}
      {bounds && !error && <LayerControls audio={audio} />}
      <div
        className={"clip-stage" + (audio ? " audio-only" : "")}
        hidden={error}
      >
        <video
          ref={media}
          playsInline
          hidden={audio || error}
          onError={() => fail(true)}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
        />
        {audio && <AudioLines size={58} />}
        {bounds && !error && (
          <PlayingTracks
            api={api}
            media={media}
            video={hit.video_id}
            at={at}
            audio={audio}
          />
        )}
        {captions && bounds && !error && (
          <TimedCaptions
            tracks={captionTracks}
            api={api}
            video={hit.video_id}
            at={at}
            from={start}
            end={end}
          />
        )}
      </div>
      {error ? (
        <p role="alert">
          This clip is unavailable. Refresh search and try again.
        </p>
      ) : (
        <>
          {bounds && start !== end && (
            <div className="row clip-controls">
              <button
                className="primary"
                aria-label={
                  playing
                    ? "Pause clip"
                    : at >= end
                      ? "Replay clip"
                      : "Resume clip"
                }
                onClick={() => (playing ? media.current?.pause() : play())}
              >
                {!playing && at >= end ? (
                  <RotateCcw className="clip-replay" size={18} />
                ) : (
                  <svg
                    className="clip-toggle"
                    aria-hidden="true"
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="currentColor"
                  >
                    {/* Matching vertices let the play triangle split into two pause bars. */}
                    <path
                      d={
                        playing
                          ? "M4 3L10 3L10 21L4 21Z"
                          : "M5 3L13 7.5L13 16.5L5 21Z"
                      }
                    />
                    <path
                      d={
                        playing
                          ? "M14 3L20 3L20 21L14 21Z"
                          : "M12.8 7.4L21 12L21 12L12.8 16.6Z"
                      }
                    />
                  </svg>
                )}
              </button>
              <button
                className="clip-repeat"
                aria-label="Loop clip"
                aria-pressed={looping}
                title="Loop clip · J and L skip 5 seconds, K plays or pauses"
                onClick={() => {
                  repeat.current = !looping;
                  setLooping(!looping);
                }}
              >
                <Repeat size={16} />
              </button>
              <div className="clip-track">
                <div className="clip-rail" aria-hidden="true">
                  <span
                    style={{
                      left: ((from - start) / (end - start)) * 100 + "%",
                      right: ((end - to) / (end - start)) * 100 + "%",
                    }}
                  />
                  {hit.frame_ms != null && from !== to && (
                    <i
                      style={{
                        left: ((anchor - start) / (end - start)) * 100 + "%",
                      }}
                    />
                  )}
                </div>
                <input
                  aria-label="Clip position"
                  aria-valuetext={formatElapsed(at)}
                  type="range"
                  min={start}
                  max={end}
                  step={1}
                  value={at}
                  onChange={(e) => goTo(+e.currentTarget.value)}
                />
              </div>
              <time>{formatElapsed(at)}</time>
            </div>
          )}
          {bounds && (
            <div className="row clip-bounds">
              <div>
                <small>
                  {from === to || hit.frame_ms != null
                    ? "Matched frame"
                    : hit.then && hit.match_end_ms == null
                      ? "Event starts"
                      : "Match"}
                </small>
                <time>
                  {hit.frame_ms != null
                    ? formatElapsed(anchor)
                    : timeSpan(from, to)}
                </time>
              </div>
              <div>
                <small>{full ? "Full recording" : "Playback"}</small>
                <time>{timeSpan(start, end)}</time>
              </div>
              {start !== end && (
                <button className="end" onClick={() => goTo(anchor)}>
                  <SkipForward size={15} /> Jump to match
                </button>
              )}
              {(bounds.start > 0 || bounds.end < duration) && (
                <button
                  onClick={() => {
                    const node = media.current!;
                    const now = node.currentTime * 1000;
                    if (full) {
                      if (bounds.start === bounds.end) node.pause();
                      if (now < bounds.start || now >= bounds.end)
                        goTo(bounds.start);
                    } else if (node.ended || now >= duration) goTo(0);
                    setFull(!full);
                  }}
                >
                  {full ? "Clip only" : "Full recording"}
                </button>
              )}
            </div>
          )}
          {hit.excerpt && <p dir="auto">{hit.excerpt}</p>}
          {bounds && <Rating api={api} hit={hit} channel={channel} />}
          <footer className="row">
            <Link to={"/l/" + id + "/settings"} replace>
              Clip settings
            </Link>
            <Link
              className="end"
              replace
              state={{ fromSearch: location.state?.viewKey }}
              to={
                destination ??
                "/l/" + id + "/video/" + hit.video_id + "/review?at=" + anchor
              }
            >
              Open recording <ExternalLink size={15} />
            </Link>
          </footer>
        </>
      )}
    </dialog>
  );
}

function Rating({ api, hit, channel }: Props & { channel: Channel }) {
  const [key] = useState(() => crypto.randomUUID());
  const [pending, wait] = useState(false);
  const [counts, set] = useState<{ useful: number; miss: number }>();
  const [error, fail] = useState(false);
  async function vote(outcome: "useful" | "miss") {
    wait(true);
    fail(false);
    try {
      const data = await api<Record<Channel, { useful: number; miss: number }>>(
        "/search/feedback",
        post(
          { video_id: hit.video_id, at_ms: matchAt(hit), channel, outcome },
          key,
        ),
      );
      set(data[channel]);
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="row clip-vote">
      {counts ? (
        <small role="status">
          Rating saved · Your {channel} ratings include {counts.useful} useful
          and {counts.miss} missed matches.
        </small>
      ) : (
        <>
          <small>Did this clip match your search?</small>
          <button disabled={pending} onClick={() => vote("useful")}>
            Useful match
          </button>
          <button disabled={pending} onClick={() => vote("miss")}>
            Missed the mark
          </button>
        </>
      )}
      {error && (
        <small role="alert">Rating unavailable. Check access and retry.</small>
      )}
    </div>
  );
}
