import "./tracks.css";
import { Layers3, Scissors, ScanLine } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AudioLines,
  ScanFace,
  ShieldCheck,
  ArrowUpRight,
  Search,
} from "lucide-react";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { Preview } from "../library/Preview";
import { Clip } from "./Clip";
import type { ToolProps } from "../tools/RecordingTool";

type Kind = "voice" | "face";
type Track = { id: string; label: string; count: number; first_ms: number };
type Source = {
  video_id: string;
  title: string;
  duration_ms: number;
  job: { id: string; state: string } | null;
  tracks: Track[];
};
type Catalog = { available: boolean; items: Source[] };
type Hit = {
  id: string;
  fragment_id: string;
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  label: string;
  kind: Kind | "mask" | "scene" | "ocr";
  overlap: boolean;
  excerpt?: string;
  box?: { xyxy: number[] };
};
export type TrackPage = { items: Hit[]; more: boolean };
const active = ["ready", "retry_wait", "running"];

export function Tracks({ api, root }: ToolProps) {
  const [params, set] = useSearchParams();
  const kind = params.get("kind") === "voice" ? "voice" : "face";
  const source = params.get("source");
  function change(next: Kind, video?: string | null) {
    set(video ? { kind: next, source: video } : { kind: next });
  }
  return (
    <section className="people">
      <header>
        <h1>Faces &amp; voices</h1>
        <p>
          Find appearances and speech turns within a recording. Each label
          belongs to one recording.
        </p>
      </header>
      <div className="row track-tabs">
        <button
          aria-pressed={kind === "face"}
          onClick={() => change("face", source)}
        >
          <ScanFace size={19} />
          Faces
        </button>
        <button
          aria-pressed={kind === "voice"}
          onClick={() => change("voice", source)}
        >
          <AudioLines size={19} />
          Voices
        </button>
      </div>
      <Collection
        key={kind}
        api={api}
        root={root}
        kind={kind}
        source={source}
        choose={(v) => change(kind, v)}
      />
    </section>
  );
}

function Collection({
  api,
  root,
  kind,
  source,
  choose,
}: ToolProps & {
  kind: Kind;
  source: string | null;
  choose: (source: string) => void;
}) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [error, fail] = useState(false);
  const [attempt, refresh] = useState(0);
  const faces = kind === "face";
  useEffect(() => {
    const ac = new AbortController();
    let id: number | undefined;
    async function load() {
      try {
        const result = await api<Catalog>("/tracks/" + kind, {
          signal: ac.signal,
        });
        if (ac.signal.aborted) return;
        setCatalog(result);
        fail(false);
        if (result.items.some((v) => v.job && active.includes(v.job.state)))
          id = window.setTimeout(load, 1600);
      } catch {
        if (!ac.signal.aborted) {
          fail(true);
          setCatalog(undefined);
        }
      }
    }
    load();
    return () => {
      ac.abort();
      clearTimeout(id);
    };
  }, [api, kind, attempt]);
  if (error)
    return (
      <p role="alert">
        Unable to load recordings.{" "}
        <button onClick={() => refresh((n) => n + 1)}>Retry</button>
      </p>
    );
  if (!catalog) return <p role="status">Loading recordings…</p>;
  const selected = source
    ? catalog.items.find((v) => v.video_id === source)
    : catalog.items[0];
  return (
    <>
      <section className="panel source-picker">
        <label>
          Recording
          <select
            value={selected?.video_id ?? ""}
            onChange={(e) => choose(e.target.value)}
          >
            {!selected && (
              <option value="" disabled>
                Choose a recording
              </option>
            )}
            {catalog.items.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.title} · {formatElapsed(v.duration_ms).slice(0, -4)}
              </option>
            ))}
          </select>
        </label>
        <small>
          {faces
            ? "Face tracking · YuNet · 5 samples/s"
            : "Speaker diarization · Pyannote + 3D-Speaker"}
        </small>
        {selected ? (
          <IndexControl
            key={selected.video_id}
            api={api}
            root={root}
            kind={kind}
            source={selected}
            available={catalog.available}
            reload={() => refresh((n) => n + 1)}
          />
        ) : (
          <p role="status">
            {source
              ? "This recording is unavailable or has no matching stream."
              : "No reviewed " +
                (faces ? "videos" : "recordings with sound") +
                " available."}{" "}
            <Link to={root + "/import"}>Ingest media</Link>
          </p>
        )}
      </section>
      {selected && selected.tracks.length > 0 && (
        <Diary
          key={selected.video_id + selected.job?.id + selected.job?.state}
          api={api}
          root={root}
          source={selected}
          kind={kind}
        />
      )}
      <p className="track-note">
        <ShieldCheck size={17} /> Local analysis is limited to reviewed
        non-personal media. Labels reset every five minutes. Face visibility and
        voice similarity cannot establish who is speaking on screen.
      </p>
    </>
  );
}

function IndexControl({
  api,
  root,
  kind,
  source,
  available,
  reload,
}: ToolProps & {
  kind: Kind;
  source: Source;
  available: boolean;
  reload: () => void;
}) {
  const [confirm, show] = useState(false);
  const [busy, wait] = useState(false);
  const [error, fail] = useState(false);
  const { job } = source;
  const action = kind === "face" ? "Index faces" : "Separate voices";
  async function run() {
    fail(false);
    wait(true);
    try {
      await api(
        "/videos/" + source.video_id + "/tracks/" + kind,
        post({ decision: "reviewed_local_nonpersonal" }),
      );
      show(false);
      reload();
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  if (job && [...active, "paused"].includes(job.state))
    return (
      <div role="status" className="row">
        {kind === "face" ? "Face tracking" : "Speaker diarization"} ·{" "}
        {job.state.replace("_", " ")}
        <Link to={root + "/jobs/" + job.id}>
          View job <ArrowUpRight size={15} />
        </Link>
      </div>
    );
  return (
    <>
      <div className="row">
        <span role="status">
          {!job
            ? "Not indexed yet"
            : job.state === "committed"
              ? source.tracks.length
                ? source.tracks.length +
                  " " +
                  (source.tracks.length === 1 ? "track" : "tracks") +
                  " · " +
                  source.tracks.reduce((n, t) => n + t.count, 0) +
                  " clips"
                : kind === "face"
                  ? "No faces detected in sampled frames."
                  : "No speech turns detected."
              : "Last run " + job.state}
        </span>
        {available ? (
          !confirm && (
            <button className="primary end" onClick={() => show(true)}>
              {job?.state === "committed" ? "Run again" : action}
            </button>
          )
        ) : (
          <small>Local model missing. See the model setup guide.</small>
        )}
      </div>
      {confirm && (
        <section className="track-consent">
          <p>
            Only continue if you reviewed this recording and it contains no
            personal data. This analysis saves anonymous{" "}
            {kind === "face"
              ? "face positions and clip intervals"
              : "voice labels and speech intervals"}{" "}
            for local search.
          </p>
          <div className="row">
            <button disabled={busy} className="primary" onClick={run}>
              Approve {kind === "face" ? "face tracking" : "diarization"}
            </button>
            <button disabled={busy} onClick={() => show(false)}>
              Cancel
            </button>
          </div>
          {error && (
            <p role="alert">
              Could not start analysis. Check the recording, permissions and
              models.
            </p>
          )}
        </section>
      )}
    </>
  );
}

function Diary({
  api,
  root,
  source,
  kind,
}: ToolProps & { source: Source; kind: Kind }) {
  const [track, set] = useState("");
  const [page, show] = useState<TrackPage>();
  const [text, write] = useState("");
  const [words, filter] = useState("");
  const [offset, move] = useState(0);
  const [error, fail] = useState(false);
  useEffect(() => {
    const abort = new AbortController();
    show(undefined);
    fail(false);
    api<{ tracks: TrackPage }>("/search", {
      ...post({
        query: kind + (words ? " with " + words : ""),
        limit: 12,
        offset,
        filters: {
          track_id: track || null,
          video_ids: [source.video_id],
          channels: [kind],
        },
      }),
      signal: abort.signal,
    })
      .then((data) => {
        if (!abort.signal.aborted) show(data.tracks);
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => abort.abort();
  }, [api, source.video_id, kind, offset, track, words]);
  return (
    <section>
      <div className="track-choices" aria-label="Track filter">
        <button
          aria-pressed={!track}
          onClick={() => {
            move(0);
            set("");
          }}
        >
          All clips
        </button>
        {source.tracks.map((t) => (
          <button
            key={t.id}
            aria-pressed={track === t.id}
            onClick={() => {
              move(0);
              set(t.id);
            }}
          >
            {kind === "face" ? (
              <ScanFace size={16} />
            ) : (
              <AudioLines size={16} />
            )}
            {t.label}
            <small>
              {t.count} {t.count === 1 ? "clip" : "clips"}
            </small>
          </button>
        ))}
      </div>
      {page && page.items.length > 0 && (
        <div className="clip-scale" aria-label="Position of clips on this page">
          <div>
            {page.items.map((item) => (
              <span
                key={item.fragment_id}
                title={item.label + " " + formatElapsed(item.start_ms)}
                style={{
                  left: (100 * item.start_ms) / source.duration_ms + "%",
                  width:
                    (100 * (item.end_ms - item.start_ms)) / source.duration_ms +
                    "%",
                }}
              />
            ))}
          </div>
          <div className="row">
            <small>00:00:00</small>
            <small className="end">
              {formatElapsed(source.duration_ms).slice(0, -4)}
            </small>
          </div>
        </div>
      )}
      <form
        className="row track-filter"
        onSubmit={(e) => {
          e.preventDefault();
          move(0);
          filter(text.trim());
        }}
      >
        <input
          type="search"
          value={text}
          maxLength={160}
          placeholder="Find words in overlapping captions"
          aria-label="Filter clips by caption"
          onChange={(e) => write(e.target.value)}
        />
        <button>
          <Search size={16} /> Filter
        </button>
        {words && (
          <button
            type="button"
            onClick={() => {
              move(0);
              write("");
              filter("");
            }}
          >
            Clear
          </button>
        )}
      </form>
      {error ? (
        <p role="alert">Unable to load clips.</p>
      ) : page ? (
        <TrackResults api={api} root={root} page={page} />
      ) : (
        <p role="status">Loading clips…</p>
      )}
      {!!page && (offset > 0 || page.more) && (
        <div className="row">
          <button disabled={!offset} onClick={() => move(offset - 12)}>
            Previous clips
          </button>
          <span>Page {offset / 12 + 1}</span>
          <button disabled={!page.more} onClick={() => move(offset + 12)}>
            Next clips
          </button>
        </div>
      )}
    </section>
  );
}

export function TrackResults({
  api,
  root,
  page,
}: ToolProps & { page: TrackPage }) {
  if (!page.items.length)
    return (
      <p role="status">
        No matching indexed clips. Check the recording and track filters.
      </p>
    );
  return (
    <div className="track-results">
      {page.items.map((hit) => (
        <article key={hit.fragment_id} className="panel track-result">
          <Link
            to={
              hit.kind === "mask"
                ? root + "/tracking?source=" + hit.video_id + "&track=" + hit.id
                : root + "/video/" + hit.video_id + "/review?at=" + hit.start_ms
            }
          >
            <Preview
              api={api}
              video={hit.video_id}
              at={hit.start_ms}
              box={hit.box?.xyxy}
            />
            <div className="row">
              {hit.kind === "ocr" ? (
                <ScanLine size={18} />
              ) : hit.kind === "mask" ? (
                <Layers3 size={18} />
              ) : hit.kind === "scene" ? (
                <Scissors size={18} />
              ) : hit.kind === "voice" ? (
                <AudioLines size={18} />
              ) : (
                <ScanFace size={18} />
              )}{" "}
              <b>{hit.label}</b>
              <small className="end">
                {hit.kind === "ocr"
                  ? "On-screen text"
                  : hit.kind === "scene"
                    ? "Scene"
                    : hit.kind === "mask"
                      ? "Open mask"
                      : hit.overlap
                        ? "Overlapping voices"
                        : hit.kind === "face"
                          ? "Visible"
                          : "Speech"}
              </small>
            </div>
            <strong dir="auto">{hit.title}</strong>
            <time>
              {formatElapsed(hit.start_ms)} – {formatElapsed(hit.end_ms)}
            </time>
          </Link>
          {hit.excerpt && (
            <p dir="auto">
              <small>Overlapping caption</small>
              <br />
              {hit.excerpt}
            </p>
          )}
          <Clip api={api} hit={hit} />
        </article>
      ))}
    </div>
  );
}
