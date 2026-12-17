import React, { useCallback, useEffect, useState } from "react";
import { api, fmtTimecode } from "../api/client";
import type { VideoSummary } from "../types";

interface LibraryGraphPageProps {
  videos: VideoSummary[];
  onOpenClip: (videoId: string, startMs: number) => void;
}

export const LibraryGraphPage: React.FC<LibraryGraphPageProps> = ({ videos, onOpenClip }) => {
  const [selectedId, setSelectedId] = useState(videos[0]?.id || "");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [hierarchy, setHierarchy] = useState<{
    global_summary: string;
    themes: string[];
    chapters: Array<{ id: string; title: string; summary: string; start_ms: number; end_ms: number }>;
    scenes: Array<{ id: string; title: string; summary: string; start_ms: number; end_ms: number }>;
  } | null>(null);
  const [graph, setGraph] = useState<{
    nodes: Array<{ id: string; name: string; color: string }>;
    edges: Array<{ source: string; target: string; co_occurrence_count: number; shared_duration_ms: number }>;
  } | null>(null);
  const [cctv, setCctv] = useState<
    Array<{ id: string; rule_type: string; track_id: string; start_ms: number; end_ms: number; wall_clock_start: string | null }>
  >([]);

  const activeId = selectedId || videos[0]?.id || "";

  const loadData = useCallback(async (vid: string) => {
    setLoading(true);
    setError("");
    try {
      const [h, g, c] = await Promise.all([
        api.hierarchy(vid),
        api.socialGraph(vid),
        api.cctvEvents(vid),
      ]);
      setHierarchy(h);
      setGraph(g);
      setCctv(c.events);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load hierarchy & graph");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeId) void loadData(activeId);
  }, [activeId, loadData]);

  if (!videos.length) {
    return (
      <div>
        <header className="page-header">
          <h1>Timeline & Graph</h1>
          <p>Browse video summaries, chapters, scenes, co-occurring people, and CCTV alerts.</p>
        </header>
        <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
          No videos indexed yet. Upload media in Sources & Jobs first.
        </div>
      </div>
    );
  }

  const nodeById = (id: string) => graph?.nodes.find((n) => n.id === id);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <header className="page-header">
        <h1>Timeline & Graph</h1>
        <p>Browse global summaries, chapters, scenes, co-occurring people, and CCTV alerts.</p>
      </header>

      <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
        <label htmlFor="lib-video" style={{ fontWeight: 600 }}>
          Video:
        </label>
        <select
          id="lib-video"
          className="select"
          style={{ maxWidth: 360 }}
          value={activeId}
          onChange={(e) => setSelectedId(e.target.value)}
        >
          {videos.map((v) => (
            <option key={v.id} value={v.id}>
              {v.title}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => void loadData(activeId)}>
            Retry
          </button>
        </div>
      )}

      {loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <div className="skeleton" style={{ width: "45%" }} />
          <div className="skeleton" style={{ width: "85%" }} />
        </div>
      )}

      {hierarchy && !loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.75rem" }}>
          <h2>Video Summary & Structure</h2>
          <p style={{ margin: 0, maxWidth: "70ch" }}>
            {hierarchy.global_summary || "Hierarchy summary has not completed for this video yet."}
          </p>
          {hierarchy.themes.length > 0 && (
            <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
              {hierarchy.themes.map((t) => (
                <span key={t} className="pill">
                  {t}
                </span>
              ))}
            </div>
          )}

          {hierarchy.chapters.length > 0 && (
            <div style={{ display: "grid", gap: "0.45rem" }}>
              <strong>Chapters ({hierarchy.chapters.length})</strong>
              {hierarchy.chapters.map((ch) => (
                <div
                  key={ch.id}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    gap: "0.75rem",
                    padding: "0.5rem",
                    borderRadius: 8,
                    border: "1px solid var(--border-color)",
                  }}
                >
                  <div>
                    <strong>{ch.title}</strong>
                    <div style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>{ch.summary}</div>
                  </div>
                  <button type="button" className="btn tabular" onClick={() => onOpenClip(activeId, ch.start_ms)}>
                    {fmtTimecode(ch.start_ms)} – {fmtTimecode(ch.end_ms)}
                  </button>
                </div>
              ))}
            </div>
          )}

          {hierarchy.scenes.length > 0 && (
            <div style={{ display: "grid", gap: "0.5rem" }}>
              <strong>Scenes ({hierarchy.scenes.length})</strong>
              {hierarchy.scenes.map((sc) => (
                <div
                  key={sc.id}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    gap: "0.75rem",
                    padding: "0.5rem",
                    borderRadius: 8,
                    background: "var(--bg-rail)",
                  }}
                >
                  <div>
                    <strong>{sc.title}</strong>
                    <div style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>{sc.summary}</div>
                  </div>
                  <button type="button" className="btn tabular" onClick={() => onOpenClip(activeId, sc.start_ms)}>
                    {fmtTimecode(sc.start_ms)}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {graph && !loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.5rem" }}>
          <h2>Social Co-Occurrence Graph</h2>
          {graph.edges.length === 0 ? (
            <span style={{ color: "var(--text-secondary)" }}>No co-occurring entity edges recorded yet.</span>
          ) : (
            graph.edges.map((ed, i) => {
              const src = nodeById(ed.source);
              const dst = nodeById(ed.target);
              return (
                <div key={i} style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
                  <span className="pill" style={{ borderColor: src?.color || "var(--border-color)" }}>
                    {src?.name || ed.source.slice(0, 8)}
                  </span>
                  <span>↔</span>
                  <span className="pill" style={{ borderColor: dst?.color || "var(--border-color)" }}>
                    {dst?.name || ed.target.slice(0, 8)}
                  </span>
                  <span className="tabular" style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                    {ed.co_occurrence_count} co-appearances · {Math.round(ed.shared_duration_ms / 1000)}s shared
                  </span>
                </div>
              );
            })
          )}
        </div>
      )}

      {cctv.length > 0 && !loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.5rem" }}>
          <h2>CCTV Analytics Alerts</h2>
          {cctv.map((al) => (
            <div key={al.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span>
                <strong>{al.rule_type}</strong> · {al.track_id}{" "}
                {al.wall_clock_start ? `(${al.wall_clock_start})` : ""}
              </span>
              <button type="button" className="btn tabular" onClick={() => onOpenClip(activeId, al.start_ms)}>
                {fmtTimecode(al.start_ms)}
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
