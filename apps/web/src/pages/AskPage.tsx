import React, { useState } from "react";
import { api, fmtTimecode } from "../api/client";

interface AskPageProps {
  videoTitleById: Record<string, string>;
  onOpenClip: (videoId: string, startMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const AskPage: React.FC<AskPageProps> = ({ videoTitleById, onOpenClip, onNotify }) => {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<"vrag" | "haven">("vrag");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [answer, setAnswer] = useState<{
    mode: string;
    model: string;
    answer: string;
    citations: Array<{ video_id: string; start_ms: number; end_ms: number; label?: string }>;
    steps?: Array<{ step: number; thought: string; tool: string; observation: Record<string, unknown> }>;
  } | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.askAgent(question.trim(), mode);
      setAnswer(res);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Agent request failed";
      setError(msg);
      onNotify(msg, "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <header className="page-header">
        <h1>Ask AI</h1>
        <p>Ask natural-language questions across your library with cited timestamp evidence.</p>
      </header>

      <form className="surface-card" onSubmit={handleSubmit} style={{ display: "grid", gap: "0.75rem" }}>
        <fieldset style={{ border: 0, padding: 0, margin: 0, display: "flex", gap: "1rem", flexWrap: "wrap" }}>
          <legend className="visually-hidden">Reasoning mode</legend>
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
            <input type="radio" name="ask-mode" value="vrag" checked={mode === "vrag"} onChange={() => setMode("vrag")} />
            Fast Q&A (direct clips)
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
            <input type="radio" name="ask-mode" value="haven" checked={mode === "haven"} onChange={() => setMode("haven")} />
            Deep Investigation (multi-step reasoning)
          </label>
        </fieldset>

        <label htmlFor="ask-input" className="visually-hidden">
          Question
        </label>
        <textarea
          id="ask-input"
          className="textarea"
          rows={3}
          required
          placeholder="Ask about events, spoken topics, or entity timelines (Enter to send, Shift+Enter for newline)..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <div>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Analyzing evidence..." : "Ask"}
          </button>
        </div>
      </form>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <div className="skeleton" style={{ width: "40%" }} />
          <div className="skeleton" style={{ width: "85%" }} />
        </div>
      )}

      {answer && !loading && (
        <div className="surface-card" style={{ display: "grid", gap: "0.85rem" }}>
          <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
            <span className="pill">{answer.mode === "vrag" ? "Fast Q&A" : "Deep Investigation"}</span>
            <span className="pill">{answer.model}</span>
          </div>
          <p style={{ margin: 0, whiteSpace: "pre-wrap", maxWidth: "70ch" }}>{answer.answer}</p>

          {answer.citations.length > 0 && (
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              {answer.citations.map((c, idx) => {
                const title = videoTitleById[c.video_id] || "Video";
                return (
                  <button
                    key={`${c.video_id}-${c.start_ms}-${idx}`}
                    type="button"
                    className="btn tabular"
                    onClick={() => onOpenClip(c.video_id, c.start_ms)}
                  >
                    {title} · {fmtTimecode(c.start_ms)} – {fmtTimecode(c.end_ms)} {c.label ? `· ${c.label}` : ""}
                  </button>
                );
              })}
            </div>
          )}

          {answer.steps && answer.steps.length > 0 && (
            <details>
              <summary style={{ cursor: "pointer", fontWeight: 600 }}>
                Reasoning Trace ({answer.steps.length} steps)
              </summary>
              <div style={{ display: "grid", gap: "0.5rem", marginTop: "0.6rem" }}>
                {answer.steps.map((st) => (
                  <div key={st.step} style={{ padding: "0.5rem", borderRadius: 8, background: "var(--bg-rail)", fontSize: "0.85rem" }}>
                    <strong>
                      Step {st.step}: {st.tool}
                    </strong>
                    <div style={{ color: "var(--text-secondary)" }}>{st.thought}</div>
                  </div>
                ))}
              </div>
            </details>
          )}
        </div>
      )}
    </div>
  );
};
