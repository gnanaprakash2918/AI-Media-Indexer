import React, { useEffect, useRef, useState } from "react";
import { api, fmtTimecode } from "../api/client";
import type { SearchHit, SearchResponse } from "../types";

interface SearchPageProps {
  videoTitleById: Record<string, string>;
  onOpenClip: (videoId: string, startMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

const EXAMPLE_QUERIES = ['"give it back"', "person in red jacket", "alarm before door"];

export const SearchPage: React.FC<SearchPageProps> = ({ videoTitleById, onOpenClip, onNotify }) => {
  const [query, setQuery] = useState("");
  const [verify, setVerify] = useState(false);
  const [usePlanner, setUsePlanner] = useState(false);
  const [showInspector, setShowInspector] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [saved, setSaved] = useState<Array<{ id: string; name: string; query: string }>>([]);
  const [verdicts, setVerdicts] = useState<Record<string, "correct" | "wrong">>({});
  const streamCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    void api
      .listSavedSearches()
      .then(setSaved)
      .catch(() => {});
    return () => {
      streamCleanupRef.current?.();
    };
  }, []);

  const runSearch = async (qStr = query) => {
    const clean = qStr.trim();
    if (!clean) return;
    streamCleanupRef.current?.();
    streamCleanupRef.current = null;
    setError("");
    setLoading(true);
    try {
      if (verify) {
        streamCleanupRef.current = api.streamSearch(
          clean,
          { verify: true, use_planner: usePlanner },
          (data) => setResult(data),
          () => setLoading(false),
          (errMsg) => setError(errMsg)
        );
      } else {
        const res = await api.search(clean, { verify: false, use_planner: usePlanner });
        setResult(res);
        setLoading(false);
      }
    } catch (err) {
      setLoading(false);
      const msg = err instanceof Error ? err.message : "Search failed";
      setError(msg);
      onNotify(msg, "error");
    }
  };

  const handleSave = async () => {
    const clean = query.trim();
    if (!clean) return;
    try {
      await api.saveSearch(clean.slice(0, 48), clean);
      setSaved(await api.listSavedSearches());
      onNotify("Search saved", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not save search", "error");
    }
  };

  const handleDeleteSaved = async (id: string) => {
    try {
      await api.deleteSavedSearch(id);
      setSaved((prev) => prev.filter((s) => s.id !== id));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not remove saved search", "error");
    }
  };

  const handleFeedback = async (hit: SearchHit, verdict: "correct" | "wrong") => {
    const key = `${hit.video_id}:${hit.start_ms}`;
    try {
      await api.feedback(hit.video_id, verdict, hit.event_id, result?.query || "");
      setVerdicts((prev) => ({ ...prev, [key]: verdict }));
      onNotify(`Marked result ${verdict === "correct" ? "relevant" : "not relevant"}`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Feedback failed", "error");
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <header className="page-header">
        <h1>Search Moments</h1>
        <p>Find exact quotes, visual actions, tracked people, on-screen text, or temporal sequences.</p>
      </header>

      <form
        className="surface-card"
        onSubmit={(e) => {
          e.preventDefault();
          void runSearch();
        }}
        style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}
      >
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <label htmlFor="search-box" className="visually-hidden">
            Search video moments
          </label>
          <input
            id="search-box"
            className="input"
            required
            style={{ flex: "1 1 260px" }}
            placeholder='Search quotes ("give it back"), visual actions, OCR, Tamil, or "A before B"...'
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.nativeEvent.isComposing || e.keyCode === 229)) {
                e.preventDefault();
              }
            }}
          />
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Searching..." : "Search"}
          </button>
          <button type="button" className="btn" onClick={() => void handleSave()} disabled={!query.trim()}>
            Save
          </button>
        </div>

        <details>
          <summary style={{ cursor: "pointer", fontSize: "0.85rem", color: "var(--text-secondary)" }}>
            Advanced options & saved searches
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem", marginTop: "0.6rem" }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem", fontSize: "0.85rem" }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input type="checkbox" checked={verify} onChange={(e) => setVerify(e.target.checked)} />
                Visual frame verification (slower, higher precision)
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input type="checkbox" checked={usePlanner} onChange={(e) => setUsePlanner(e.target.checked)} />
                AI query decomposition
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input type="checkbox" checked={showInspector} onChange={(e) => setShowInspector(e.target.checked)} />
                Show pipeline inspector metrics
              </label>
            </div>
            {saved.length > 0 && (
              <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                {saved.map((s) => (
                  <span key={s.id} className="pill">
                    <button
                      type="button"
                      style={{ border: 0, background: "transparent", color: "inherit", font: "inherit", cursor: "pointer", padding: 0 }}
                      onClick={() => {
                        setQuery(s.query);
                        void runSearch(s.query);
                      }}
                    >
                      {s.name}
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete saved search ${s.name}`}
                      style={{ border: 0, background: "transparent", color: "var(--text-secondary)", cursor: "pointer", padding: 0 }}
                      onClick={() => void handleDeleteSaved(s.id)}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>
        </details>
      </form>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => void runSearch()}>
            Retry
          </button>
        </div>
      )}

      {!result && !loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <span style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
            Try an example search:
          </span>
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
            {EXAMPLE_QUERIES.map((ex) => (
              <button
                key={ex}
                type="button"
                className="btn"
                onClick={() => {
                  setQuery(ex);
                  void runSearch(ex);
                }}
              >
                {ex}
              </button>
            ))}
          </div>
        </div>
      )}

      {loading && !result && (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <div className="skeleton" style={{ width: "45%" }} />
          <div className="skeleton" style={{ width: "80%" }} />
          <div className="skeleton" style={{ width: "65%" }} />
        </div>
      )}

      {result && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center", fontSize: "0.85rem" }}>
            <span className="pill tabular">{result.total} results</span>
            <span className="pill tabular">{result.latency_ms} ms</span>
            {result.coverage_status !== "complete" && (
              <span className="pill pill-warning">
                Library indexing: {result.coverage_status.replaceAll("_", " ")}
              </span>
            )}
            {result.exact_count !== null && <span className="pill">Exact count: {result.exact_count}</span>}
            {showInspector && (
              <>
                <span className="pill">route: {result.route_kind}</span>
                <span className="pill">status: {result.answer_status}</span>
              </>
            )}
          </div>

          {result.hits.length === 0 ? (
            <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
              {result.answer_status === "not_indexed_yet"
                ? "Videos are still being indexed. Check Sources & Jobs for progress."
                : "No matching moments found in the indexed library. Try broader visual terms or check People & Speakers."}
            </div>
          ) : (
            result.hits.map((hit, i) => {
              const title = videoTitleById[hit.video_id] || "Indexed Video";
              const key = `${hit.video_id}:${hit.start_ms}`;
              const verdict = verdicts[key];
              return (
                <article key={`${key}-${i}`} className="surface-card deferred-item search-hit-card">
                  {hit.event_id ? (
                    <img
                      src={`/api/media/${hit.video_id}/keyframes/${hit.event_id}`}
                      alt={`Keyframe from ${title} at ${fmtTimecode(hit.start_ms)}`}
                      loading="lazy"
                      style={{ width: 156, height: 88, objectFit: "cover", borderRadius: 8, background: "var(--bg-rail)" }}
                    />
                  ) : (
                    <div style={{ width: 156, height: 88, borderRadius: 8, background: "var(--bg-rail)", display: "grid", placeItems: "center", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                      Timeline span
                    </div>
                  )}

                  <div style={{ minWidth: 0 }}>
                    <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", marginBottom: "0.3rem", alignItems: "center" }}>
                      <strong>{title}</strong>
                      <span className="pill tabular">
                        {fmtTimecode(hit.start_ms)} – {fmtTimecode(hit.end_ms)}
                      </span>
                      {hit.speakers.map((sp) => (
                        <span key={sp} className="pill" style={{ borderColor: "var(--accent)" }}>
                          Speaker: {sp}
                        </span>
                      ))}
                      {hit.entity_boxes.map((eb) => (
                        <span key={eb.track_id} className="pill" style={{ borderColor: eb.color || "#ef4444" }}>
                          {eb.name || eb.track_id}
                        </span>
                      ))}
                      {showInspector && (
                        <span className="pill tabular">score {hit.score.toFixed(3)} · {hit.matched_modalities.join(", ")}</span>
                      )}
                    </div>
                    <p style={{ margin: 0 }}>{hit.snippet || "(Visual / audio match)"}</p>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                    <button type="button" className="btn btn-primary" onClick={() => onOpenClip(hit.video_id, hit.start_ms)}>
                      Play
                    </button>
                    <div style={{ display: "flex", gap: "0.35rem" }}>
                      <button
                        type="button"
                        className="btn"
                        aria-label="Mark result relevant"
                        aria-pressed={verdict === "correct"}
                        onClick={() => void handleFeedback(hit, "correct")}
                      >
                        Relevant
                      </button>
                      <button
                        type="button"
                        className="btn"
                        aria-label="Mark result not relevant"
                        aria-pressed={verdict === "wrong"}
                        onClick={() => void handleFeedback(hit, "wrong")}
                      >
                        Wrong
                      </button>
                    </div>
                  </div>
                </article>
              );
            })
          )}
        </div>
      )}
    </div>
  );
};
