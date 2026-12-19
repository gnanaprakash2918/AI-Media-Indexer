import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Search } from "lucide-react";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
interface Hit {
  edited: boolean;
  id: string;
  title: string;
  excerpt: string;
  start_ms: number;
  end_ms: number;
  video_id: string;
  language: string;
}
interface Result {
  items: Hit[];
  state: string;
}
export function SearchPage({ api, root }: { api: Client; root: string }) {
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("");
  const [mode, setMode] = useState("fast");
  const [response, setResponse] = useState<Result>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(new AbortController());
  useEffect(() => () => request.current.abort(), []);
  async function submit() {
    if (!query.trim()) return;
    request.current.abort();
    const controller = (request.current = new AbortController());
    setPending(true);
    setError("");
    setResponse(undefined);
    try {
      const data = await api<Result>("/search", {
        ...post({ query, mode, filters: language ? { language } : {} }),
        signal: controller.signal,
      });
      if (!controller.signal.aborted) setResponse(data);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }
  return (
    <>
      <h1>Search moments</h1>
      <form
        className="panel card stack"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <textarea
          dir="auto"
          role="searchbox"
          aria-label="Search subtitles"
          placeholder="Search words or a quoted phrase"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="row">
          <select
            aria-label="Mode"
            value={mode}
            onChange={(e) => setMode(e.target.value)}
          >
            <option value="fast">Fast</option>
            <option value="exhaustive">All indexed records</option>
          </select>
          <select
            aria-label="Subtitle language"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          >
            <option value="">All languages</option>
            <option value="und">Unspecified</option>
            <option value="en">English</option>
            <option value="ta">தமிழ்</option>
            <option value="ar">العربية</option>
          </select>
          <small>
            {/^".+"$/s.test(query.trim()) ? "Exact phrase" : "All terms"}
          </small>
          <button className="primary end" disabled={!query.trim()}>
            <Search size={16} />
            Find moments
          </button>
        </div>
      </form>
      {pending && <p role="status">Searching…</p>}
      {error && <p role="alert">{error}</p>}
      {response && (
        <>
          <p role="status">
            {response.items.length
              ? response.state === "partial"
                ? "Partial results"
                : response.items.length + " moments"
              : "No indexed moment matched"}
          </p>
          {response.items.map((hit) => (
            <article className="panel card" key={hit.id}>
              <div className="row">
                <h2 dir="auto">{hit.title}</h2>
                <time className="timecode">
                  {formatElapsed(hit.start_ms)} – {formatElapsed(hit.end_ms)}
                </time>
                <Link
                  className="primary end"
                  to={
                    root +
                    "/video/" +
                    hit.video_id +
                    "/review?at=" +
                    hit.start_ms
                  }
                >
                  Play moment
                </Link>
              </div>
              <p dir="auto" lang={hit.language}>
                {hit.excerpt}
              </p>
              <details>
                <summary>Why this matched</summary>
                <p>
                  {hit.edited ? "Reviewed edit of SRT sidecar" : "SRT sidecar"}{" "}
                  · {hit.language} · Cue timing
                </p>
              </details>
            </article>
          ))}
        </>
      )}
    </>
  );
}
