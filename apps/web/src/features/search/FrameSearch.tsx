import { useViewState } from "../../app/ViewHistory";
import { Clip, ClipLink } from "./Clip";
import { EvidenceScore, type Explanation } from "./EvidenceScore";
import { useState, useEffect, useRef } from "react";
import { Search } from "lucide-react";
import { post, type Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";

export interface VisualResult {
  frame_count: number;
  video_count?: number;
  unindexed_video_count?: number;
  items: {
    title: string;
    start_ms: number;
    clip_start_ms: number;
    end_ms: number;
    video_id: string;
    score: number;
    explanation?: Explanation;
  }[];
}
export function FrameSearch({
  api,
  root,
  initial = "",
  video,
}: {
  api: Client;
  root: string;
  initial?: string;
  video?: string;
}) {
  const [query, setQuery] = useViewState("FrameSearch.query" + video, () =>
    initial.replace(/["“”]/g, "").slice(0, 160),
  );
  const [submitted, remember] = useViewState(
    "frameSearch.submitted" + video,
    false,
  );
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    if (submitted) void search();
    return () => active.current?.abort();
  }, []);
  const [result, setResult] = useState<VisualResult>();
  const [pending, wait] = useState(false);
  const [error, warn] = useState(false);
  async function search() {
    const ac = (active.current = new AbortController());
    remember(true);
    wait(true);
    warn(false);
    setResult(undefined);
    try {
      setResult(
        await api<VisualResult>("/search/frames", {
          ...post({ query, video_id: video || null }),
          signal: ac.signal,
        }),
      );
    } catch {
      if (!ac.signal.aborted) {
        remember(false);
        warn(true);
      }
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          search();
        }}
      >
        <div className="search-field">
          <input
            aria-label="Describe a scene"
            placeholder="Describe a scene, object or setting"
            maxLength={160}
            value={query}
            onChange={(e) => {
              remember(false);
              setQuery(e.target.value);
              setResult(undefined);
            }}
            disabled={pending}
          />
          <button
            className="primary"
            aria-label="Search frames"
            disabled={!query.trim() || pending}
          >
            <Search size={20} />
          </button>
        </div>
        <p>
          SigLIP 2 compares your description with indexed frames. Open a result
          to verify it in context.
        </p>
        {pending && <p role="status">Comparing visual embeddings locally…</p>}
        {error && (
          <p role="alert">
            Frame search unavailable. Check the local encoder in Settings or try
            a shorter description.
          </p>
        )}
      </form>
      {result && (
        <>
          <p role="status">
            {result.frame_count
              ? result.frame_count + " frames searched · Closest matches"
              : "No indexed frames yet. Open a recording and select Index video frames."}
          </p>
          <div className="cards">
            {result.items.map((r) => (
              <article
                className="panel card"
                key={r.video_id + ":" + r.start_ms}
              >
                <ClipLink
                  hit={r}
                  api={api}
                  channel="visual"
                  to={
                    root + "/video/" + r.video_id + "/review?at=" + r.start_ms
                  }
                >
                  <Preview api={api} video={r.video_id} at={r.start_ms} />
                  <h2 style={{ marginTop: 12 }}>{r.title}</h2>
                  <time>{formatElapsed(r.start_ms)}</time>{" "}
                  {!r.explanation && (
                    <small>· Similarity {r.score.toFixed(3)}</small>
                  )}
                </ClipLink>
                <EvidenceScore info={r.explanation} />
                <Clip api={api} hit={r} channel="visual" />
              </article>
            ))}
          </div>
        </>
      )}
    </>
  );
}
