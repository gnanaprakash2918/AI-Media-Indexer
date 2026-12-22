import { useViewState } from "../../app/ViewHistory";
import { useEffect, useState } from "react";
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
  frame_count: number;
  clip_count?: number | null;
  can_reindex?: boolean;
  resumable?: Recoverable[];
  cue_count: number;
}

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
  const filtered = rows?.filter((v) =>
    v.title.toLowerCase().includes(filter.toLowerCase()),
  );
  return (
    <>
      {!ingest && rows && rows.length > 0 && (
        <section className="summary" aria-label="Visible recording summary">
          <div>
            <FileVideo />
            <div>
              <small>Recordings shown</small>
              <b>{rows.length}</b>
            </div>
          </div>
          <div>
            <Clock3 />
            <div>
              <small>Total duration</small>
              <b>
                {formatElapsed(
                  rows.reduce((sum, r) => sum + r.duration_ms, 0),
                ).slice(0, -4)}
              </b>
            </div>
          </div>
          <div>
            <ScanSearch />
            <div>
              <small>Indexed video frames</small>
              <b>
                {rows
                  .reduce((sum, r) => sum + (r.frame_count ?? 0), 0)
                  .toLocaleString()}
              </b>
            </div>
          </div>
        </section>
      )}
      <div className="row library-tools">
        <h2>
          {ingest ? "Library recordings" : "Recordings"}
          {ingest && rows && !failed ? " (" + rows.length + ")" : ""}
        </h2>
        <label className="filter end">
          <Search size={16} />
          <input
            type="search"
            aria-label="Filter recordings"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter recordings"
          />
        </label>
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
        <p>Loading recordings…</p>
      ) : filtered.length === 0 ? (
        <div className="empty-library">
          <Film size={40} />
          <h2>{filter ? "No matching recordings" : "No recordings yet"}</h2>
          {filter ? (
            <button onClick={() => setFilter("")}>Clear filter</button>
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
          {filter && <p role="status">{filtered.length} shown</p>}
          {error && <p role="alert">{error}</p>}
          <div className={list ? "recordings rows" : "recordings cards"}>
            {filtered.map((v) => (
              <div key={v.id} className="recording-slot">
                <div className="recording-entry">
                  <Link
                    className="recording"
                    to={root + "/video/" + v.id + "/review"}
                  >
                    <Preview
                      api={api}
                      video={v.id}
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
        </>
      )}
    </>
  );
}
