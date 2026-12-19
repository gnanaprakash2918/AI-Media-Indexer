import { Clip } from "../search/Clip";
import { useState } from "react";
import { ArrowUp, MessagesSquare, ScanSearch } from "lucide-react";
import { Link } from "react-router-dom";
import { post } from "../../api/client";
import { moment, type ToolProps } from "./RecordingTool";
import { formatElapsed } from "../review/clock";
import type { VisualResult } from "../search/FrameSearch";
type Hit = {
  title: string;
  video_id: string;
  start_ms: number;
  end_ms: number;
  clip_start_ms?: number;
  excerpt?: string;
  score?: number;
  label?: string;
};
export type Turn = {
  question: string;
  visual: boolean;
  hits: Hit[];
  message: string;
};
export function Ask({
  api,
  root,
  memory,
}: ToolProps & { memory: { current: Turn[] } }) {
  const [history, set] = useState(memory.current);
  const [visual, choose] = useState(false);
  const [question, write] = useState("");
  const [busy, wait] = useState(false);
  const [error, fail] = useState(false);
  async function submit() {
    const query = question.trim();
    if (!query || busy) return;
    wait(true);
    fail(false);
    try {
      let hits: Hit[] = [];
      let message = "";
      if (visual) {
        const data = await api<VisualResult>("/search/frames", post({ query }));
        hits = data.items.slice(0, 4);
        message = data.frame_count
          ? "Closest visual matches from " +
            data.frame_count +
            " indexed frames"
          : "No indexed frames in this library.";
      } else {
        const data = await api<{
          items: (Hit & { id: string })[];
          citations: { id: string }[];
          state: string;
          tracks?: { items: Hit[] };
          retrieval?: { visual?: VisualResult };
        }>("/search", post({ query, mode: "fast", limit: 5 }));
        hits = data.items.filter((item) =>
          data.citations.some((c) => c.id === item.id),
        );
        message = hits.length
          ? "Found in the transcript"
          : data.state === "insufficient_evidence"
            ? 'I can look up a phrase and its time. Try When was "Blue Lantern" mentioned?'
            : "No supporting transcript found.";
        if (data.tracks) {
          hits = data.tracks.items;
          message = hits.length
            ? "Matching clips with recording-specific track labels. Captions are time overlaps."
            : "No matching indexed clips. Check Faces & voices.";
        }
        if (data.retrieval?.visual?.items.length) {
          hits = [...data.retrieval.visual.items.slice(0, 3), ...hits];
          message =
            "Visual suggestions from " +
            data.retrieval.visual.frame_count +
            " indexed frames" +
            (hits.some((h) => h.excerpt)
              ? " and matching transcript excerpts."
              : ".");
        }
      }
      memory.current = [
        { question: query, visual, hits, message },
        ...history,
      ].slice(0, 16);
      set(memory.current);
      write("");
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  return (
    <section className="tool ask">
      <div className="row tool-heading">
        <h1>Ask AI</h1>
        {history.length > 0 && (
          <button
            className="end"
            disabled={busy}
            onClick={() => {
              memory.current = [];
              set([]);
            }}
          >
            Clear history
          </button>
        )}
      </div>
      <div className="panel card">
        <div className="row">
          <button
            aria-pressed={!visual}
            onClick={() => choose(false)}
            disabled={busy}
          >
            <MessagesSquare size={18} />
            All media
          </button>
          <button
            aria-pressed={visual}
            onClick={() => choose(true)}
            disabled={busy}
          >
            <ScanSearch size={18} />
            Visual matches
          </button>
        </div>
        <p>
          {visual
            ? "Describe a scene to find similar frames with SigLIP 2."
            : "Describe a scene or ask when a phrase occurs. Each result links to its source."}
        </p>
        <form
          className="row tool-query"
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          <input
            dir="auto"
            aria-label="Question"
            value={question}
            maxLength={visual ? 160 : 4096}
            disabled={busy}
            onChange={(e) => write(e.target.value)}
            placeholder={
              visual
                ? "A train crossing a bridge"
                : 'When was "Blue Lantern" mentioned?'
            }
          />
          <button
            className="primary"
            aria-label="Ask"
            disabled={!question.trim() || busy}
          >
            <ArrowUp size={19} />
          </button>
        </form>
        {error && (
          <p role="alert">Unable to check the library. Try a shorter query.</p>
        )}
        {busy && <p role="status">Checking your library…</p>}
      </div>
      {history.map((turn, i) => (
        <article key={i} className="panel card">
          <h2 dir="auto">{turn.question}</h2>
          <p>{turn.message}</p>
          {turn.hits.map((hit, n) => (
            <div key={n}>
              <Link
                className="evidence-link"
                to={moment(root, hit.video_id, hit.start_ms)}
              >
                <time>{formatElapsed(hit.start_ms)}</time>
                <div>
                  <b dir="auto">{hit.label ?? hit.excerpt ?? hit.title}</b>
                  <small>
                    {hit.label || hit.excerpt
                      ? hit.title
                      : "Similarity " + hit.score?.toFixed(3)}
                  </small>
                </div>
              </Link>
              <Clip api={api} hit={hit} />
            </div>
          ))}
        </article>
      ))}
    </section>
  );
}
