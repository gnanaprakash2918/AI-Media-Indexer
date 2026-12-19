import "./search.css";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Search, Captions, ArrowUpRight, Play, FileText } from "lucide-react";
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
export interface SearchState {
  query: string;
  language: string;
  mode: string;
  scroll: number;
}
interface Result {
  answer?: {
    state: "supported" | "insufficient";
    claims: { text: string; citation_ids: string[] }[];
  };
  citations: { id: string; method: string; uncertainty_ms: number }[];
  items: Hit[];
  state: string;
}
export function SearchPage({
  api,
  root,
  memory,
}: {
  api: Client;
  root: string;
  memory: { current: SearchState | null };
}) {
  const [query, setQuery] = useState(memory.current?.query ?? "");
  const [language, setLanguage] = useState(memory.current?.language ?? "");
  const [mode, setMode] = useState(memory.current?.mode ?? "fast");
  const [response, setResponse] = useState<Result>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(new AbortController());
  useEffect(() => {
    if (memory.current) void submit(memory.current.scroll);
    return () => request.current.abort();
  }, []);
  function reset() {
    request.current.abort();
    memory.current = null;
    setResponse(undefined);
    setPending(false);
    setError("");
  }
  const claim = response?.answer?.claims[0];
  const evidence =
    claim &&
    response?.items.find(
      (hit) =>
        claim.citation_ids.includes(hit.id) &&
        hit.excerpt === claim.text &&
        response.citations.some((c) => c.id === hit.id),
    );
  const link = (hit: Hit) =>
    root + "/video/" + hit.video_id + "/review?at=" + hit.start_ms;
  function remember() {
    if (memory.current) memory.current.scroll = window.scrollY;
  }
  async function submit(scroll = 0) {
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
      if (!controller.signal.aborted) {
        setResponse(data);
        memory.current = { query, language, mode, scroll };
        if (scroll)
          requestAnimationFrame(() => {
            if (!controller.signal.aborted) window.scrollTo(0, scroll);
          });
      }
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }
  return (
    <div className="search-page">
      <h1>Search moments</h1>
      <p>Search indexed subtitles or ask when a phrase appears.</p>
      <form
        className="panel stack composer"
        onChange={reset}
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <textarea
          dir="auto"
          role="searchbox"
          aria-label="Search subtitles"
          placeholder={'When do the subtitles mention "Blue Lantern"?'}
          maxLength={4096}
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
        <div className="row filters">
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
            {/^".+"$/s.test(query.trim())
              ? "Exact phrase"
              : query.trim().endsWith("?")
                ? "Question"
                : "All terms"}
          </small>
          <button className="primary end" disabled={pending || !query.trim()}>
            <Search size={16} />
            Find moments
          </button>
        </div>
      </form>
      {!response && !pending && !error && (
        <div className="row examples">
          <span>Try</span>
          {[
            '"Blue Lantern"',
            'When do the subtitles mention "Blue Lantern"?',
          ].map((sample) => (
            <button
              key={sample}
              onClick={() => {
                reset();
                setQuery(sample);
              }}
            >
              {sample}
              <ArrowUpRight size={15} />
            </button>
          ))}
        </div>
      )}
      {pending && <p role="status">Searching…</p>}
      {error && <p role="alert">{error}</p>}
      {response && (
        <>
          {evidence && (
            <section className="answer" aria-label="Subtitle evidence">
              <h2 className="row">
                <Captions size={20} />
                Subtitle evidence
              </h2>
              <p>
                The indexed subtitle reads <q dir="auto">{evidence.excerpt}</q>.
              </p>
              <Link className="citation" onClick={remember} to={link(evidence)}>
                <Play size={15} /> {evidence.title}{" "}
                <time className="timecode">
                  {formatElapsed(evidence.start_ms)}
                </time>
              </Link>
              <small>
                This is the start of the subtitle cue. Speech timing is
                unverified.
              </small>
            </section>
          )}
          <p role="status">
            {response.items.length
              ? response.state === "partial"
                ? "Partial results"
                : response.items.length +
                  (response.items.length === 1 ? " moment" : " moments")
              : response.state === "insufficient_evidence"
                ? "Subtitles alone cannot establish that. Try a quoted phrase or ask when the subtitles mention it."
                : "No indexed moment matched. Try fewer terms or another language."}
          </p>
          {response.items.map((hit) => (
            <article className="panel card" key={hit.id}>
              <div className="row">
                <FileText size={18} />
                <h2 dir="auto">{hit.title}</h2>
                <time className="timecode">
                  {formatElapsed(hit.start_ms)} – {formatElapsed(hit.end_ms)}
                </time>
                <Link className="primary end" onClick={remember} to={link(hit)}>
                  <Play size={15} />
                  Play moment
                </Link>
              </div>
              <p className="excerpt" dir="auto" lang={hit.language}>
                {hit.excerpt}
              </p>
              <details>
                <summary>Why this matched</summary>
                <p>
                  {hit.edited ? "Reviewed edit of SRT sidecar" : "SRT sidecar"}{" "}
                  · {hit.language} · Cue timing ·{" "}
                  {response.citations.find((c) => c.id === hit.id)?.method}
                </p>
              </details>
            </article>
          ))}
        </>
      )}
    </div>
  );
}
