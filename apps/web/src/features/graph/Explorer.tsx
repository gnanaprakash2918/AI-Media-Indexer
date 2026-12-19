import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
interface Edge {
  id: string;
  video_id: string;
  title: string;
  start_ms: number;
  text: string;
}
export function Explorer({ api, root }: { api: Client; root: string }) {
  const [rows, setRows] = useState<Edge[]>();
  const [query, setQuery] = useState("");
  const [error, setError] = useState(false);
  useEffect(() => {
    const cancel = new AbortController();
    api<{ items: Edge[] }>("/graph/evidence", { signal: cancel.signal })
      .then((data) => setRows(data.items))
      .catch(() => {
        if (!cancel.signal.aborted) setError(true);
      });
    return () => cancel.abort();
  }, [api]);
  return (
    <>
      <h1>Evidence graph</h1>
      <input
        type="search"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        aria-label="Filter evidence"
        placeholder="Filter evidence"
      />
      {error && <p role="alert">Evidence unavailable</p>}
      {rows?.length === 0 && <p>No approved paths</p>}
      {rows
        ?.filter((r) => r.text.toLowerCase().includes(query.toLowerCase()))
        .map((r) => (
          <article key={r.id} className="panel card">
            <div className="row">
              <b>{r.title}</b>
              <span>contains</span>
              <span dir="auto">{r.text}</span>
              <Link
                className="end accent"
                to={root + "/video/" + r.video_id + "/review?at=" + r.start_ms}
              >
                Open citation · {formatElapsed(r.start_ms)}
              </Link>
            </div>
          </article>
        ))}
    </>
  );
}
