import { useViewState } from "../../app/ViewHistory";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { DeleteRecording } from "./DeleteRecording";
import { Recovery, type Recoverable } from "../jobs/Recovery";
import { useReindex } from "./useReindex";
import { useRecordingLabel } from "./useRecordingLabel";
import { Preview } from "./Preview";
import { LibrarySummary } from "./LibrarySummary";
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
  Captions,
  ArrowDownWideNarrow,
  CirclePlay,
  X,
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
const byName = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

function countLabel(value: number, unit: string) {
  return value.toLocaleString() + " " + unit + (value === 1 ? "" : "s");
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
        <Link
          className="find-moments end"
          to={props.root + "/search"}
          aria-label="Find moments"
          title="Find moments"
        >
          <Search size={17} aria-hidden />
          <span>Find moments</span>
        </Link>
        {props.canImport && (
          <Link className="primary" to={props.root + "/import"}>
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
  const [list, setList] = useViewState("Home.list", () => {
    try {
      return localStorage.getItem("layout") !== "grid";
    } catch {
      return true;
    }
  });
  function chooseLayout(nextList: boolean) {
    setList(nextList);
    try {
      // Only explicit choices change the default. Back restores its own layout.
      localStorage.setItem("layout", nextList ? "list" : "grid");
    } catch {
      // The current view still works when browser preferences are blocked.
    }
  }
  const [rows, setRows] = useState<Video[]>();
  const label = useRecordingLabel(rows);
  const { start, busy, error } = useReindex(api, root);
  const [filter, setFilter] = useViewState("Home.filter", "");
  const filterInput = useRef<HTMLInputElement>(null);
  const [sort, setSort] = useViewState("Home.sort", "");
  const [evidence, setEvidence] = useViewState("Home.evidence", "");
  const [resumeOnly, setResumeOnly] = useViewState("Home.resumeOnly", false);
  const recoverable = useMemo(
    () => rows?.filter((row) => row.resumable?.length) ?? [],
    [rows],
  );
  const filtering = !!(filter || evidence || resumeOnly);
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
    const candidates = resumeOnly && rows ? recoverable : rows;
    if (!candidates || (!filter && !evidence)) return candidates;
    const query = filter.toLowerCase();
    return candidates.filter((v) => {
      if (evidence === "frames" && !v.frame_count) return false;
      if (evidence === "clips" && !v.clip_count) return false;
      if (evidence === "transcript" && !v.cue_count) return false;
      return !query || v.title.toLowerCase().includes(query);
    });
  }, [rows, filter, evidence, resumeOnly, recoverable]);
  const ordered = useMemo(() => {
    if (!filtered || !sort) return filtered;
    return [...filtered].sort((a, b) => {
      if (sort === "name") return byName.compare(a.title, b.title);
      return sort === "longest"
        ? b.duration_ms - a.duration_ms
        : a.duration_ms - b.duration_ms;
    });
  }, [filtered, sort]);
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
  function clearFilters() {
    setFilter("");
    setEvidence("");
    setResumeOnly(false);
    setPage(0);
    filterInput.current?.focus();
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
      {!ingest && !failed && (
        <LibrarySummary
          count={rows ? count : undefined}
          filtering={filtering}
          {...totals}
        />
      )}
      <div className="row library-tools">
        <h2 ref={heading} tabIndex={-1}>
          {ingest ? "Library recordings" : "Recordings"}
          {ingest && rows && !failed ? " (" + rows.length + ")" : ""}
        </h2>
        {(resumeOnly || recoverable.length > 0) && (
          <button
            aria-pressed={resumeOnly}
            onClick={() => {
              setResumeOnly(!resumeOnly);
              setPage(0);
            }}
          >
            Can resume ({recoverable.length.toLocaleString()})
          </button>
        )}
        <div className="catalog-controls end">
          <label className="filter">
            <Search size={17} aria-hidden />
            <input
              ref={filterInput}
              type="search"
              dir="auto"
              aria-label="Filter recordings"
              value={filter}
              onChange={(e) => {
                setFilter(e.target.value);
                setPage(0);
              }}
              placeholder="Filter by filename"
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
          <label className="recording-sort">
            <ArrowDownWideNarrow size={17} aria-hidden />
            <select
              aria-label="Sort recordings"
              value={sort}
              onChange={(e) => {
                setSort(e.target.value);
                setPage(0);
              }}
            >
              <option value="">Sort by</option>
              <option value="name">Name A–Z</option>
              <option value="longest">Longest</option>
              <option value="shortest">Shortest</option>
            </select>
          </label>
          <div className="views" role="group" aria-label="Recording layout">
            <button
              aria-label="Grid view"
              title="Grid view"
              aria-pressed={!list}
              onClick={() => chooseLayout(false)}
            >
              <LayoutGrid size={17} />
            </button>
            <button
              aria-label="List view"
              title="List view"
              aria-pressed={list}
              onClick={() => chooseLayout(true)}
            >
              <List size={17} />
            </button>
          </div>
        </div>
      </div>
      {filtering && !failed && rows && (
        <div className="filter-feedback">
          <span role="status">{countLabel(count, "recording")} shown</span>
          <button onClick={clearFilters}>
            <X size={15} aria-hidden /> Clear filter
          </button>
        </div>
      )}
      {failed ? (
        <p className="row connection" role="alert">
          Couldn’t load recordings.
          <button onClick={() => setAttempt((a) => a + 1)}>Retry</button>
        </p>
      ) : !ordered ? (
        <p role="status">Loading recordings…</p>
      ) : ordered.length === 0 ? (
        <div className="empty-library">
          {filtering ? (
            <ScanSearch size={36} aria-hidden />
          ) : (
            <Film size={36} aria-hidden />
          )}
          <h2>{filtering ? "No matching recordings" : "No recordings yet"}</h2>
          {filtering ? (
            <p>Try a shorter filename or choose another evidence type.</p>
          ) : canImport ? (
            ingest ? (
              <p>Choose an audio or video file above to get started.</p>
            ) : (
              <p>
                Add audio or video to start building your library. You can
                include subtitles with each recording.
              </p>
            )
          ) : (
            <p>Reviewed recordings will appear here.</p>
          )}
        </div>
      ) : (
        <>
          {controls}
          {error && <p role="alert">{error}</p>}
          <div className={list ? "recordings rows" : "recordings cards"}>
            {ordered.slice(startAt, startAt + pageSize).map((v) => (
              <div key={v.id} className="recording-slot">
                <div className="recording-entry">
                  <Link
                    className="recording"
                    aria-describedby={"evidence-" + v.id}
                    to={root + "/video/" + v.id + "/review"}
                  >
                    <Preview
                      api={api}
                      video={v.id}
                      asset={v.preview_asset_id}
                      at={Math.floor(v.duration_ms / 2)}
                    />
                    <div className="info">
                      <h3 dir="auto">{label(v)}</h3>
                      <small>
                        {formatLabel(v.title)}
                        {countLabel(v.frame_count ?? 0, "frame")} ·{" "}
                        {v.clip_count != null &&
                          countLabel(v.clip_count, "clip") + " · "}
                        {countLabel(v.cue_count ?? 0, "cue")}
                      </small>
                    </div>
                    <small className="timecode">
                      {formatElapsed(v.duration_ms).slice(0, -4)}
                    </small>
                  </Link>
                  <div className="indexed" id={"evidence-" + v.id}>
                    {!!(v.frame_count || v.clip_count) && (
                      <span className="visual-label">
                        <ScanSearch size={14} aria-hidden />
                        Visual search
                      </span>
                    )}
                    {!!v.cue_count && (
                      <span className="transcript-label">
                        <Captions size={14} aria-hidden />
                        Transcript
                      </span>
                    )}
                    {!v.frame_count && !v.clip_count && !v.cue_count && (
                      <span>
                        <CirclePlay size={14} aria-hidden />
                        Playback
                      </span>
                    )}
                  </div>
                  {(v.can_reindex || onDelete) && (
                    <div className="recording-actions">
                      {v.can_reindex && (
                        <button
                          type="button"
                          className="reindex-video"
                          aria-label={"Reindex video " + label(v)}
                          title="Reindex video and keep transcript corrections"
                          disabled={!!busy}
                          onClick={() => start(v.id, "all")}
                        >
                          <RefreshCw size={16} aria-hidden />
                          <span>{busy === v.id ? "Starting…" : "Reindex"}</span>
                        </button>
                      )}
                      {onDelete && (
                        <DeleteRecording
                          api={api}
                          recording={v}
                          label={label(v)}
                          done={onDelete}
                        />
                      )}
                    </div>
                  )}
                </div>
                <Recovery
                  api={api}
                  root={root}
                  jobs={v.resumable}
                  title={label(v)}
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
