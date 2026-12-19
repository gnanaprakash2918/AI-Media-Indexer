import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import {
  Film,
  LayoutGrid,
  List,
  ArrowUpRight,
  Plus,
  Subtitles,
} from "lucide-react";
interface Video {
  id: string;
  title: string;
  duration_ms: number;
}
export function Home({
  api,
  root,
  canImport,
}: {
  api: Client;
  root: string;
  canImport: boolean;
}) {
  const [list, setList] = useState(false);
  const [rows, setRows] = useState<Video[]>();
  const [filter, setFilter] = useState("");
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const cancel = new AbortController();
    setFailed(false);
    api<{ items: Video[] }>("/videos", { signal: cancel.signal })
      .then((r) => setRows(r.items))
      .catch(() => {
        if (!cancel.signal.aborted) setFailed(true);
      });
    return () => cancel.abort();
  }, [api, attempt]);
  const filtered = rows?.filter((v) =>
    v.title.toLowerCase().includes(filter.toLowerCase()),
  );
  return (
    <>
      <div className="row library-tools">
        <h1>Recordings</h1>
        <input
          type="search"
          className="end"
          aria-label="Filter recordings"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter recordings"
        />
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
                Import your generated MP4 and SRT, then review the recording to
                make it searchable.
              </p>
              <Link className="primary" to={root + "/import"}>
                <Plus size={17} />
                Add a recording
              </Link>
            </>
          ) : (
            <p>Reviewed recordings will appear here.</p>
          )}
        </div>
      ) : (
        <>
          <p role="status">{filtered.length} shown · Supplied subtitles</p>
          <div className={list ? "recordings rows" : "recordings cards"}>
            {filtered.map((v) => (
              <Link
                className="recording"
                key={v.id}
                to={root + "/video/" + v.id + "/review"}
              >
                <div className="poster">
                  <Film size={32} />
                  <small className="timecode">
                    {formatElapsed(v.duration_ms)}
                  </small>
                </div>
                <div className="info">
                  <h2 dir="auto">{v.title}</h2>
                  <small>
                    <Subtitles size={15} /> Searchable through{" "}
                    {formatElapsed(v.duration_ms)}
                  </small>
                </div>
                <ArrowUpRight size={18} />
              </Link>
            ))}
          </div>
        </>
      )}
    </>
  );
}
