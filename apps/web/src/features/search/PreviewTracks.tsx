import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { AudioLines, ScanFace } from "lucide-react";
import type { Client } from "../../api/client";
import { useViewState } from "../../app/ViewHistory";
import { RecordingAccess } from "../library/RecordingShelf";
import { TrackBox } from "../review/TrackBox";
import { activeTracks } from "../review/trackSamples";
import type { Slice } from "../review/PlayerTracks";
import type { Box } from "../review/useMaskFrame";
import "./previewTracks.css";

type Read = { data: Promise<Slice>; abort: AbortController; readers: number };
const Layers = createContext<{
  boxes: boolean;
  speakers: boolean;
  toggleBoxes: () => void;
  toggleSpeakers: () => void;
  reads: Map<string, Read>;
} | null>(null);

export function PreviewLayers({ children }: { children: ReactNode }) {
  const { review, generation } = useContext(RecordingAccess);
  const [boxes, setBoxes] = useViewState("preview.boxes", false);
  const [speakers, setSpeakers] = useViewState("preview.speakers", false);
  // Share a bounded window while its posters are on screen. Never persist
  // observations across a change of access or publication.
  const reads = useMemo(() => new Map<string, Read>(), [generation, review]);
  const value = review
    ? {
        boxes,
        speakers,
        reads,
        toggleBoxes: () => setBoxes(!boxes),
        toggleSpeakers: () => setSpeakers(!speakers),
      }
    : null;
  return <Layers.Provider value={value}>{children}</Layers.Provider>;
}

export function LayerControls({ audio = false }: { audio?: boolean }) {
  const prefs = useContext(Layers);
  if (!prefs) return null;
  return (
    <div className="preview-options" role="group" aria-label="Preview overlays">
      {!audio && (
        <button
          type="button"
          role="switch"
          aria-checked={prefs.boxes}
          onClick={prefs.toggleBoxes}
        >
          <ScanFace size={15} aria-hidden /> Face boxes
          <span className="switch-track" aria-hidden />
        </button>
      )}
      <button
        type="button"
        role="switch"
        aria-checked={prefs.speakers}
        onClick={prefs.toggleSpeakers}
      >
        <AudioLines size={15} aria-hidden /> Speaker labels
        <span className="switch-track" aria-hidden />
      </button>
      {prefs.speakers && prefs.boxes && !audio && (
        <small>Voice labels do not identify which face is speaking.</small>
      )}
    </div>
  );
}

type Props = { api: Client; video: string; at: number };

export function TrackLayer({
  api,
  video,
  at,
  aspect,
  live = false,
  hidden = false,
}: Props & {
  aspect: number;
  live?: boolean;
  hidden?: boolean;
}) {
  const prefs = useContext(Layers);
  const reads = prefs?.reads;
  const enabled = prefs?.speakers || (prefs?.boxes && aspect > 0);
  const start = Math.floor(at / 15000) * 15000;
  const path = "/videos/" + video + "/timeline?start_ms=" + start;
  // Opening playback rechecks access independently of the thumbnail.
  const key = (live ? "clip/" : "poster/") + path;
  const [window, setWindow] = useState<{
    key: string;
    read: Read;
    page: Slice;
  }>();
  useEffect(() => {
    if (!reads || !enabled) return;
    let pending = reads.get(key);
    if (!pending) {
      const abort = new AbortController();
      pending = {
        abort,
        readers: 0,
        data: api<Slice>(path, { signal: abort.signal }),
      };
      reads.set(key, pending);
    }
    const read = pending;
    read.readers++;
    let active = true;
    read.data
      .then((page) => {
        if (active) setWindow({ key, read, page });
      })
      .catch(() => {
        if (active) setWindow(undefined);
      });
    return () => {
      active = false;
      if (--read.readers === 0) {
        reads.delete(key);
        read.abort.abort();
      }
    };
  }, [api, reads, enabled, key, path]);
  if (
    !prefs ||
    !enabled ||
    hidden ||
    !window ||
    window.key !== key ||
    reads?.get(key) !== window.read ||
    at < window.page.start_ms ||
    at >= window.page.end_ms
  )
    return null;
  const { active, faces } = activeTracks(window.page, at);
  const voices = active.filter((item) => item.kind === "voice");
  const speakers = [
    ...new Set(
      voices
        .filter((item) => item.state !== "uncertain")
        .map((item) => item.label),
    ),
  ];
  return (
    <>
      {prefs.boxes &&
        aspect > 0 &&
        faces.map(
          ({ item, point }) =>
            item.state !== "uncertain" && (
              <TrackBox
                key={item.fragment_id}
                aspect={aspect}
                label={item.label}
                box={point.box as Box}
              />
            ),
        )}
      {prefs.speakers && voices.length > 0 && (
        <span className="preview-speaker" dir="auto">
          {voices.length > 1
            ? "Overlapping voices"
            : speakers.length
              ? "Voice track"
              : "Unassigned voice"}
          {speakers.length > 0 && (
            <>
              {" "}
              · <bdi>{speakers.join(" + ")}</bdi>
            </>
          )}
        </span>
      )}
    </>
  );
}

export function PlayingTracks({
  media,
  api,
  video,
  at,
  audio,
}: Props & {
  media: RefObject<HTMLVideoElement | null>;
  audio: boolean;
}) {
  const [frame, setFrame] = useState<number>();
  const [seeking, setSeeking] = useState(false);
  useEffect(() => {
    const node = media.current;
    if (!node || audio) return;
    function seek() {
      setSeeking(Boolean(node?.seeking));
      setFrame(undefined);
    }
    node.addEventListener("seeking", seek);
    node.addEventListener("seeked", seek);
    let token = 0;
    const shown: VideoFrameRequestCallback = (_, meta) => {
      setFrame(Math.round(meta.mediaTime * 1000));
      token = node.requestVideoFrameCallback(shown);
    };
    if (node.requestVideoFrameCallback)
      token = node.requestVideoFrameCallback(shown);
    return () => {
      node.removeEventListener("seeking", seek);
      node.removeEventListener("seeked", seek);
      if (token) node.cancelVideoFrameCallback(token);
    };
  }, [media, video, audio]);
  const node = media.current;
  if (!node) return null;
  return (
    <TrackLayer
      live
      api={api}
      video={video}
      at={node.paused ? at : (frame ?? at)}
      hidden={seeking || node.seeking}
      aspect={
        audio || !node.videoHeight ? 0 : node.videoWidth / node.videoHeight
      }
    />
  );
}
