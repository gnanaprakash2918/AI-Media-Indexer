import { log } from "../../telemetry";
import "./clip.css";
import { useLayoutEffect, useRef, useState } from "react";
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
  Pause,
  X,
  RotateCcw,
  ExternalLink,
  AudioLines,
} from "lucide-react";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";

type Hit = {
  video_id: string;
  title: string;
  start_ms: number;
  clip_start_ms?: number;
  end_ms: number;
  excerpt?: string;
};
type Channel = "visual" | "transcript" | "combined" | "tracks";
type Props = { api: Client; hit: Hit; channel?: Channel };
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
        state: { ...location.state, viewKey: location.key, preview: key },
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
  onClick,
  to,
  ...link
}: Props & LinkProps) {
  const { open, player } = usePreview({ api, hit, channel }, to);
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
      />
      {player}
    </>
  );
}

export function Clip(props: Props) {
  const { hit } = props;
  const { open, player } = usePreview(props);
  const length = hit.end_ms - (hit.clip_start_ms ?? hit.start_ms);
  if (!(length > 0)) return null;
  return (
    <>
      <button
        className="clip-trigger"
        type="button"
        aria-haspopup="dialog"
        onClick={open}
      >
        <Play size={15} fill="currentColor" />
        Play clip <small>{+(length / 1000).toFixed(2)} s</small>
      </button>
      {player}
    </>
  );
}

function Player({
  api,
  hit,
  channel = "combined",
  close,
  destination,
}: Props & { close: () => void; destination?: LinkProps["to"] }) {
  const { id } = useParams();
  const dialog = useRef<HTMLDialogElement>(null);
  const media = useRef<HTMLVideoElement>(null);
  const start = hit.clip_start_ms ?? hit.start_ms,
    end = hit.end_ms;
  const [at, seek] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [audio, isAudio] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, fail] = useState(false);
  function play() {
    const node = media.current;
    if (!node) return;
    if (node.currentTime * 1000 >= end - 1 || node.currentTime * 1000 < start)
      node.currentTime = start / 1000;
    node.play().catch(() => setPlaying(false));
  }
  useLayoutEffect(() => {
    const node = media.current!,
      modal = dialog.current!;
    modal.showModal();
    log("DEBUG", "preview.open");
    const abort = new AbortController();
    let tick = 0;
    function update() {
      const now = node.currentTime * 1000;
      if (now >= end || node.ended) {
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
    api<{ asset_id: string; duration_ms: number; mime: string }>(
      "/videos/" + hit.video_id + "/playback",
      { signal: abort.signal },
    )
      .then((data) => {
        if (abort.signal.aborted) return;
        if (!id || start < 0 || end > data.duration_ms) throw Error();
        isAudio(data.mime.startsWith("audio/"));
        node.src = "/api/v1/libraries/" + id + "/media/" + data.asset_id;
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => {
      abort.abort();
      node.onplaying = node.ontimeupdate = null;
      cancelAnimationFrame(tick);
      node.pause();
      node.removeAttribute("src");
      node.load();
      modal.close();
      log("DEBUG", "preview.close");
    };
  }, [api, id, hit.video_id, start, end]);
  return (
    <dialog
      className="clip-player"
      ref={dialog}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      aria-label="Clip preview"
    >
      <header className="row">
        <strong dir="auto">{hit.title}</strong>
        <button className="end" onClick={close} aria-label="Close clip">
          <X size={18} />
        </button>
      </header>
      <video
        ref={media}
        playsInline
        hidden={audio || error}
        onError={() => fail(true)}
        onLoadedMetadata={(e) => {
          e.currentTarget.currentTime = start / 1000;
          setReady(true);
          play();
        }}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
      />
      {error ? (
        <p role="alert">
          This clip is unavailable. Refresh search and try again.
        </p>
      ) : (
        <>
          {audio && <AudioLines size={62} />}
          <div className="row clip-controls">
            <button
              className="primary"
              disabled={!ready}
              aria-label={
                playing
                  ? "Pause clip"
                  : at >= end
                    ? "Replay clip"
                    : "Resume clip"
              }
              onClick={() => (playing ? media.current?.pause() : play())}
            >
              {playing ? (
                <Pause size={18} />
              ) : at >= end ? (
                <RotateCcw size={18} />
              ) : (
                <Play size={18} />
              )}
            </button>
            <input
              aria-label="Clip position"
              type="range"
              min={start}
              max={end}
              step={1}
              value={at}
              disabled={!ready}
              onChange={(e) => {
                const ms = +e.currentTarget.value;
                media.current!.currentTime = ms / 1000;
                seek(ms);
              }}
            />
            <time>{formatElapsed(at)}</time>
          </div>
          {hit.excerpt && <p dir="auto">{hit.excerpt}</p>}
          {ready && <Rating api={api} hit={hit} channel={channel} />}
          <footer className="row">
            <small>
              {formatElapsed(start)} – {formatElapsed(end)}
            </small>
            <Link
              className="end"
              replace
              to={
                destination ??
                "/l/" +
                  id +
                  "/video/" +
                  hit.video_id +
                  "/review?at=" +
                  hit.start_ms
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

function Rating({ api, hit, channel }: Required<Props>) {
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
          { video_id: hit.video_id, at_ms: hit.start_ms, channel, outcome },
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
