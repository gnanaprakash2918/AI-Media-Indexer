import { useViewState } from "../../app/ViewHistory";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { DeleteRecording } from "./DeleteRecording";
import { Recovery, type Recoverable } from "../jobs/Recovery";
import { useReindex } from "./useReindex";
import { Preview } from "./Preview";
import "./library.css";
import { formatElapsed } from "../review/clock";
import {
  Film,
  LayoutGrid,
  List,
  ChevronLeft,
  ChevronRight,
  UploadCloud,
  Search,
  Clock3,
  FileVideo,
  ScanSearch,
  RefreshCw,
} from "lucide-react";
interface Video {
  id: string;
  title: string;
  duration_ms: number;
  preview_asset_id?: string | null;
  frame_count: number;
  clip_count?: number | null;
  can_reindex?: boolean;
  resumable?: Recoverable[];
  cue_count: number;
}

const pageSize = 36;

function formatLabel(title: string) {
  const extension = title.match(/\.(mp4|m4v|mov|mkv|webm|mp3|m4a|wav)$/i);
  return extension ? extension[1].toUpperCase() + " · " : "";
}
type LibraryProps = {
  api: Client;
  snapshot: number;
  root: string;
  canImport?: boolean;
  onDelete?: () => void;
};

export function Home(props: LibraryProps) {
  return (
    <>
      <div className="row dash-heading">
        <h1>Dashboard</h1>
        {props.canImport && (
          <Link className="primary end" to={props.root + "/import"}>
            <UploadCloud size={18} /> Ingest media
          </Link>
        )}
      </div>
      <Recordings {...props} />
    </>
  );
}

export function Recordings({
  api,
  snapshot,
  root,
  canImport,
  onDelete,
  ingest = false,
  onCount,
}: LibraryProps & { ingest?: boolean; onCount?: (count: number) => void }) {
  const [list, setList] = useViewState(
    "Home.list",
    () => localStorage.getItem("layout") !== "grid",
  );
  const [rows, setRows] = useState<Video[]>();
  const { start, busy, error } = useReindex(api, root);
  const [filter, setFilter] = useViewState("Home.filter", "");
  const [evidence, setEvidence] = useViewState("Home.evidence", "");
  const [page, setPage] = useViewState("Home.page", 0);
  const heading = useRef<HTMLHeadingElement>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const cancel = new AbortController();
    setFailed(false);
    api<{ items: Video[] }>("/videos", { signal: cancel.signal })
      .then((r) => {
        if (!cancel.signal.aborted) {
          setRows(r.items);
          onCount?.(r.items.length);
        }
      })
      .catch(() => {
        if (!cancel.signal.aborted) setFailed(true);
      });
    return () => cancel.abort();
  }, [api, attempt, snapshot, onCount]);
  const filtered = useMemo(() => {
    if (!rows || (!filter && !evidence)) return rows;
    const query = filter.toLowerCase();
    return rows.filter((v) => {
      if (evidence === "frames" && !v.frame_count) return false;
      if (evidence === "clips" && !v.clip_count) return false;
      if (evidence === "transcript" && !v.cue_count) return false;
      return !query || v.title.toLowerCase().includes(query);
    });
  }, [rows, filter, evidence]);
  const totals = useMemo(() => {
    let duration = 0,
      frames = 0;
    for (const row of filtered ?? []) {
      duration += row.duration_ms;
      frames += row.frame_count ?? 0;
    }
    return { duration, frames };
  }, [filtered]);
  const count = filtered?.length ?? 0;
  const pages = Math.ceil(count / pageSize);
  const current = Math.min(page, Math.max(0, pages - 1));
  const startAt = current * pageSize;
  useEffect(() => {
    if (filtered && current !== page) setPage(current);
  }, [filtered, current, page, setPage]);
  function turn(next: number) {
    setPage(next);
    heading.current?.focus({ preventScroll: true });
    heading.current?.scrollIntoView({ block: "nearest" });
  }
  const controls = pages > 1 && (
    <div className="recording-pages">
      <span role="status">
        {startAt + 1}–{Math.min(count, startAt + pageSize)} of{" "}
        {count.toLocaleString()}
      </span>
      <button
        aria-label="Previous page"
        disabled={!current}
        onClick={() => turn(current - 1)}
      >
        <ChevronLeft size={17} />
      </button>
      <button
        aria-label="Next page"
        disabled={current + 1 === pages}
        onClick={() => turn(current + 1)}
      >
        <ChevronRight size={17} />
      </button>
    </div>
  );
  return (
    <>
      {!ingest && !failed && rows && rows.length > 0 && (
        <section className="summary" aria-label="Visible recording summary">
          <div>
            <FileVideo />
            <div>
              <small>
                {filter || evidence
                  ? "Matching recordings"
                  : "Total recordings"}
              </small>
              <b>{count.toLocaleString()}</b>
            </div>
          </div>
          <div>
            <Clock3 />
            <div>
              <small>Total duration</small>
              <b>{formatElapsed(totals.duration).slice(0, -4)}</b>
            </div>
          </div>
          <div>
            <ScanSearch />
            <div>
              <small>Indexed video frames</small>
              <b>{totals.frames.toLocaleString()}</b>
            </div>
          </div>
        </section>
      )}
      <div className="row library-tools">
        <h2 ref={heading} tabIndex={-1}>
          {ingest ? "Library recordings" : "Recordings"}
          {ingest && rows && !failed ? " (" + rows.length + ")" : ""}
        </h2>
        <label className="filter end">
          <Search size={16} />
          <input
            type="search"
            aria-label="Filter recordings"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              setPage(0);
            }}
            placeholder="Filter recordings"
          />
        </label>
        <select
          aria-label="Available evidence"
          value={evidence}
          onChange={(e) => {
            setEvidence(e.target.value);
            setPage(0);
          }}
        >
          <option value="">All evidence</option>
          <option value="frames">Video frames</option>
          <option value="clips">Video clips</option>
          <option value="transcript">Transcript</option>
        </select>
        <div className="views" role="group" aria-label="Recording layout">
          <button
            aria-label="Grid view"
            aria-pressed={!list}
            onClick={() => setList(false)}
          >
            <LayoutGrid size={17} />
          </button>
          <button
            aria-label="List view"
            aria-pressed={list}
            onClick={() => setList(true)}
          >
            <List size={17} />
          </button>
        </div>
      </div>
      {failed ? (
        <p role="alert">
          Library unavailable{" "}
          <button onClick={() => setAttempt((a) => a + 1)}>Retry</button>
        </p>
      ) : !filtered ? (
        <p role="status">Loading recordings…</p>
      ) : filtered.length === 0 ? (
        <div className="empty-library">
          <Film size={40} />
          <h2>
            {filter || evidence
              ? "No matching recordings"
              : "No recordings yet"}
          </h2>
          {filter || evidence ? (
            <button
              onClick={() => {
                setFilter("");
                setEvidence("");
                setPage(0);
              }}
            >
              Clear filter
            </button>
          ) : canImport ? (
            <>
              <p>
                Add an audio or video recording to start your library. Subtitles
                are optional.
              </p>
              <small>Choose Ingest media to start.</small>
            </>
          ) : (
            <p>Reviewed recordings will appear here.</p>
          )}
        </div>
      ) : (
        <>
          {controls ||
            ((filter || evidence) && <p role="status">{count} shown</p>)}
          {error && <p role="alert">{error}</p>}
          <div className={list ? "recordings rows" : "recordings cards"}>
            {filtered.slice(startAt, startAt + pageSize).map((v) => (
              <div key={v.id} className="recording-slot">
                <div className="recording-entry">
                  <Link
                    className="recording"
                    to={root + "/video/" + v.id + "/review"}
                  >
                    <Preview
                      api={api}
                      video={v.id}
                      asset={v.preview_asset_id}
                      at={Math.floor(v.duration_ms / 2)}
                    />
                    <div className="info">
                      <h2 dir="auto">{v.title}</h2>
                      <small>
                        {formatLabel(v.title)}
                        {v.frame_count ?? 0} frames ·{" "}
                        {v.clip_count != null &&
                          v.clip_count.toLocaleString() + " clips · "}
                        {v.cue_count ?? 0} cues
                      </small>
                    </div>
                    <small className="timecode">
                      {formatElapsed(v.duration_ms).slice(0, -4)}
                    </small>
                    <span className="indexed">
                      <ScanSearch size={15} />
                      {v.frame_count
                        ? "Visual search"
                        : v.cue_count
                          ? "Transcript"
                          : "Playback"}
                    </span>
                    <ChevronRight size={17} />
                  </Link>
                  {v.can_reindex && (
                    <button
                      type="button"
                      className="reindex-video"
                      aria-label={"Reindex video " + v.title}
                      title="Reindex video and keep transcript corrections"
                      disabled={!!busy}
                      onClick={() => start(v.id, "all")}
                    >
                      <RefreshCw size={15} />
                      <span>{busy === v.id ? "Starting…" : "Reindex"}</span>
                    </button>
                  )}
                  {onDelete && (
                    <DeleteRecording api={api} recording={v} done={onDelete} />
                  )}
                </div>
                <Recovery
                  api={api}
                  root={root}
                  jobs={v.resumable}
                  title={v.title}
                />
              </div>
            ))}
          </div>
          {controls}
        </>
      )}
    </>
  );
}
