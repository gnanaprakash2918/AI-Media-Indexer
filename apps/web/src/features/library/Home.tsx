import { useViewState } from "../../app/ViewHistory";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { DeleteRecording } from "./DeleteRecording";
import type { components } from "../../api/generated";
import { Recovery } from "../jobs/Recovery";
import { useReindex } from "./useReindex";
import { useRecordingLabel } from "./useRecordingLabel";
import { Preview } from "./Preview";
import { LibrarySummary } from "./LibrarySummary";
import { StudioScene } from "../../app/StudioScene";
import { MediaFan } from "./MediaFan";
import ReplayIcon from "@hugeicons/core-free-icons/ReplayIcon";
import "./library.css";
import { formatElapsed } from "../review/clock";
import GridViewIcon from "@hugeicons/core-free-icons/GridViewIcon";
import ListViewIcon from "@hugeicons/core-free-icons/ListViewIcon";
import ArrowLeft01Icon from "@hugeicons/core-free-icons/ArrowLeft01Icon";
import ArrowRight01Icon from "@hugeicons/core-free-icons/ArrowRight01Icon";
import CloudUploadIcon from "@hugeicons/core-free-icons/CloudUploadIcon";
import Search01Icon from "@hugeicons/core-free-icons/Search01Icon";
import SubtitleIcon from "@hugeicons/core-free-icons/SubtitleIcon";
import SortByDown01Icon from "@hugeicons/core-free-icons/SortByDown01Icon";
import PlayCircleIcon from "@hugeicons/core-free-icons/PlayCircleIcon";
import Cancel01Icon from "@hugeicons/core-free-icons/Cancel01Icon";
import ScanSearchIcon from "@hugeicons/core-free-icons/ScanSearchIcon";
import RefreshCwIcon from "@hugeicons/core-free-icons/RefreshCwIcon";
import { Icon } from "../../app/Icon";

type Video = components["schemas"]["CatalogVideo"];

function LoadingRecordings({ list }: { list: boolean }) {
  const [show, setShow] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setShow(true), 180);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div role="status" aria-label="Loading recordings">
      {show && (
        <div
          className={"catalog-skeleton " + (list ? "rows" : "cards")}
          aria-hidden="true"
        >
          {[0, 1, 2, 3].map((i) => (
            <div className="recording-slot" key={i}>
              <div className="recording">
                <div className="preview" />
                <div className="info" />
                <div className="timecode" />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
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
      <DashboardHeader root={props.root} canImport={props.canImport} />
      <Recordings {...props} />
    </>
  );
}

function DashboardHeader({
  root,
  canImport,
}: Pick<LibraryProps, "root" | "canImport">) {
  const [take, replay] = useState(0);
  return (
    <div className="dash-heading">
      <StudioScene key={take} />
      <h1>Dashboard</h1>
      <div className="row">
        {canImport && (
          <Link className="primary" to={root + "/import"}>
            <Icon icon={CloudUploadIcon} size={19} /> Ingest media
          </Link>
        )}
        <Link
          className="find-moments"
          to={root + "/search"}
          aria-label="Find moments"
          title="Find moments"
        >
          <Icon icon={Search01Icon} size={17} />
          <span>Find moments</span>
        </Link>
      </div>
      <button
        type="button"
        className="replay-scene"
        aria-label="Replay landscape animation"
        title="Replay landscape animation"
        onClick={() => replay((n) => n + 1)}
      >
        <Icon icon={ReplayIcon} size={18} />
      </button>
    </div>
  );
}

// Keep the actual preview (and its decoded frame) as the shared element. A
// second layout change measures the current position before canceling the move.
function usePosterLayout(list: boolean) {
  const catalog = useRef<HTMLDivElement>(null);
  const before = useRef(new Map<HTMLElement, DOMRect>());
  function capture() {
    before.current.clear();
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    for (const poster of catalog.current?.querySelectorAll<HTMLElement>(
      ".recording .preview",
    ) ?? []) {
      const rect = poster.getBoundingClientRect();
      if (rect.bottom > 0 && rect.top < innerHeight && rect.width)
        before.current.set(poster, rect);
    }
  }
  useLayoutEffect(() => {
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    const moves: Animation[] = [];
    for (const [poster, from] of before.current) {
      if (!poster.isConnected || motion.matches) continue;
      const to = poster.getBoundingClientRect();
      if (!to.width || to.top >= innerHeight || to.bottom <= 0) continue;
      const x = from.left - to.left,
        y = from.top - to.top;
      const scale = from.width / to.width;
      moves.push(
        poster.animate(
          [
            { transform: `translate(${x}px,${y}px) scale(${scale})` },
            { transform: "none" },
          ],
          {
            id: "recording-poster",
            duration: 290,
            delay: Math.min(moves.length, 4) * 23,
            fill: "backwards",
            easing: "cubic-bezier(.2,.8,.2,1)",
          },
        ),
      );
    }
    before.current.clear();
    if (!moves.length) return;
    const stop = () => {
      window.removeEventListener("resize", stop);
      motion.removeEventListener("change", stop);
      for (const move of moves.splice(0)) move.cancel();
    };
    window.addEventListener("resize", stop);
    motion.addEventListener("change", stop);
    void Promise.allSettled(moves.map((move) => move.finished)).then(stop);
    return stop;
  }, [list]);
  return { catalog, capture };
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
  const { catalog, capture } = usePosterLayout(list);
  function chooseLayout(nextList: boolean) {
    if (nextList === list) return;
    capture();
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
        ? (b.duration_ms ?? 0) - (a.duration_ms ?? 0)
        : (a.duration_ms ?? 0) - (b.duration_ms ?? 0);
    });
  }, [filtered, sort]);
  const totals = useMemo(() => {
    let duration = 0,
      frames = 0;
    for (const row of filtered ?? []) {
      duration += row.duration_ms ?? 0;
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
        <Icon icon={ArrowLeft01Icon} size={17} />
      </button>
      <button
        aria-label="Next page"
        disabled={current + 1 === pages}
        onClick={() => turn(current + 1)}
      >
        <Icon icon={ArrowRight01Icon} size={17} />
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
            <Icon icon={Search01Icon} size={17} />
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
            <Icon icon={SortByDown01Icon} size={17} />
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
              <Icon icon={GridViewIcon} size={17} />
            </button>
            <button
              aria-label="List view"
              title="List view"
              aria-pressed={list}
              onClick={() => chooseLayout(true)}
            >
              <Icon icon={ListViewIcon} size={17} />
            </button>
          </div>
        </div>
      </div>
      {filtering && !failed && rows && (
        <div className="filter-feedback">
          <span role="status">{countLabel(count, "recording")} shown</span>
          <button onClick={clearFilters}>
            <Icon icon={Cancel01Icon} size={15} /> Clear filter
          </button>
        </div>
      )}
      {failed ? (
        <p className="row connection" role="alert">
          Couldn’t load recordings.
          <button onClick={() => setAttempt((a) => a + 1)}>Retry</button>
        </p>
      ) : !ordered ? (
        <LoadingRecordings list={list} />
      ) : ordered.length === 0 ? (
        <div className="empty-library">
          {filtering ? <Icon icon={ScanSearchIcon} size={36} /> : <MediaFan />}
          <h2>{filtering ? "No matching recordings" : "No recordings yet"}</h2>
          {filtering ? (
            <p>Try a shorter filename or choose another evidence type.</p>
          ) : canImport ? (
            ingest ? (
              <p>Choose an audio or video file above to get started.</p>
            ) : (
              <>
                <p>Upload audio or video with optional subtitles.</p>
                <Link to={root + "/import"} className="primary">
                  <Icon icon={CloudUploadIcon} size={18} /> Add your first
                  recording
                </Link>
              </>
            )
          ) : (
            <p>Reviewed recordings will appear here.</p>
          )}
        </div>
      ) : (
        <>
          {controls}
          {error && <p role="alert">{error}</p>}
          <div
            ref={catalog}
            className={list ? "recordings rows" : "recordings cards"}
          >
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
                      audioFile={/\.(wav|mp3|m4a)$/i.test(v.title)}
                      asset={v.preview_asset_id}
                      at={Math.floor((v.duration_ms ?? 0) / 2)}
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
                      {v.duration_ms == null
                        ? "Unknown duration"
                        : formatElapsed(v.duration_ms).slice(0, -4)}
                    </small>
                  </Link>
                  <div className="indexed" id={"evidence-" + v.id}>
                    {!!(v.frame_count || v.clip_count) && (
                      <span className="visual-label">
                        <Icon icon={ScanSearchIcon} size={14} />
                        Visual search
                      </span>
                    )}
                    {!!v.cue_count && (
                      <span className="transcript-label">
                        <Icon icon={SubtitleIcon} size={14} />
                        Transcript
                      </span>
                    )}
                    {!v.frame_count && !v.clip_count && !v.cue_count && (
                      <span>
                        <Icon icon={PlayCircleIcon} size={14} />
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
                          <Icon icon={RefreshCwIcon} size={16} />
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
