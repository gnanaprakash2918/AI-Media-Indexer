import { RecordingShelf } from "../library/RecordingShelf";
import { useEffect, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import "./tools.css";
export interface Video {
  id: string;
  title: string;
  duration_ms: number;
}
export interface ToolProps {
  api: Client;
  root: string;
}
export interface Selected extends ToolProps {
  video: Video;
}
export function RecordingTool({
  api,
  root,
  title,
  children,
}: { title: string; children: (video: Video) => ReactNode } & ToolProps) {
  const [params, change] = useSearchParams();
  const [videos, set] = useState<Video[]>();
  const [error, fail] = useState(false);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const ac = new AbortController();
    fail(false);
    api<{ items: Video[] }>("/videos", { signal: ac.signal })
      .then((r) => set(r.items))
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [api, attempt]);
  const source = params.get("source");
  const video = source ? videos?.find((v) => v.id === source) : videos?.[0];
  return (
    <section className="tool">
      <div className="row tool-heading">
        <h1>{title}</h1>
        {videos && videos.length > 0 && (
          <select
            className="end"
            aria-label="Source recording"
            value={video?.id ?? ""}
            onChange={(e) => change({ source: e.target.value })}
          >
            {!video && <option value="">Choose a recording</option>}
            {videos.map((v) => (
              <option key={v.id} value={v.id}>
                {v.title} · {formatElapsed(v.duration_ms).slice(0, -4)} ·{" "}
                {v.id.slice(0, 6)}
              </option>
            ))}
          </select>
        )}
      </div>
      {videos && (
        <RecordingShelf
          api={api}
          root={root}
          items={videos}
          source={video?.id}
        />
      )}
      {error ? (
        <p role="alert">
          Could not load recordings{" "}
          <button onClick={() => retry((n) => n + 1)}>Retry</button>
        </p>
      ) : !videos ? (
        <p>Loading recordings…</p>
      ) : video ? (
        <div key={video.id}>{children(video)}</div>
      ) : (
        <div className="panel card">
          <h2>{source ? "Recording unavailable" : "No recordings yet"}</h2>
          <Link className="accent" to={root + "/import"}>
            Ingest media
          </Link>
        </div>
      )}
    </section>
  );
}

export function useLoad<T>(api: Client, path: string) {
  const [value, set] = useState<T>();
  const [error, fail] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    fail(false);
    set(undefined);
    api<T>(path, { signal: ac.signal })
      .then(set)
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [api, path]);
  return { value, error };
}
export interface Manifest {
  alternate_language?: string | null;
  asset_id: string;
  frame_count: number;
  mime: string;
  local_retrieval: boolean;
}
export function moment(root: string, video: string, ms: number) {
  return root + "/video/" + video + "/review?at=" + ms;
}
