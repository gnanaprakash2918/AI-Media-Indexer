import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { Film } from "lucide-react";
interface Video {
  id: string;
  title: string;
  duration_ms: number;
}
export function Home({ api, root }: { api: Client; root: string }) {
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
      <div className="row">
        <h1>Recordings</h1>
        <input
          type="search"
          className="end"
          aria-label="Filter recordings"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter recordings"
        />
      </div>
      {failed ? (
        <p role="alert">
          Library unavailable{" "}
          <button onClick={() => setAttempt((a) => a + 1)}>Retry</button>
        </p>
      ) : !filtered ? (
        <p>Loading recordings…</p>
      ) : filtered.length === 0 ? (
        <p>No recordings found</p>
      ) : (
        <div className="cards">
          {filtered.map((v) => (
            <Link
              className="panel card"
              key={v.id}
              to={root + "/video/" + v.id + "/review"}
            >
              <div className="poster">
                <Film size={42} />
              </div>
              <h2 dir="auto">{v.title}</h2>
              <small>{formatElapsed(v.duration_ms)} · Subtitles</small>
              <div>
                <small>Searchable through {formatElapsed(v.duration_ms)}</small>
              </div>
            </Link>
          ))}
        </div>
      )}
    </>
  );
}
