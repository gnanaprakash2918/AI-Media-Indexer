import React, { useEffect, useId, useRef, useState } from "react";
import { fetchAgentStatus, queryHavenAgent } from "../api/client";
import { AgentIcon, SparkleIcon, TimestampIcon } from "../components/Icons";
import type { AgentCitationItem, AgentStepItem, VideoSummary } from "../types";

interface AgentMessage {
  role: "user" | "assistant";
  content: string;
  citations?: AgentCitationItem[];
  steps?: AgentStepItem[];
  iterations?: number;
  visualConfirmed?: boolean;
}

export interface AgentPageProps {
  libraryId: string;
  videos: VideoSummary[];
  onOpenVideo: (videoId: string, startMs: number, endMs: number) => void;
}

export const AgentPage: React.FC<AgentPageProps> = ({
  libraryId,
  videos,
  onOpenVideo,
}) => {
  const [selectedVideoId, setSelectedVideoId] = useState<string>("");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<AgentMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [agentInfo, setAgentInfo] = useState<{ status: string; model: string } | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const promptInputId = useId();
  const videoFilterId = useId();

  useEffect(() => {
    fetchAgentStatus()
      .then((res) => setAgentInfo({ status: res.status, model: res.model }))
      .catch(() => setAgentInfo({ status: "offline", model: "unconfigured" }));
  }, []);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || !libraryId || loading) return;

    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setInput("");
    setLoading(true);
    try {
      const res = await queryHavenAgent(libraryId, q, selectedVideoId || null);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          citations: res.citations,
          steps: res.steps,
          iterations: res.iterations,
          visualConfirmed: res.visual_confirmed,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Agent error: ${err instanceof Error ? err.message : String(err)}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-container agent-page-layout">
      <div className="page-header">
        <div>
          <h1 className="page-title">HAVEN 7-Tool Agent</h1>
          <p className="page-subtitle">
            Multi-hop Think-Act-Observe reasoning across scenes, entities, transcripts, and proxy frames.
          </p>
        </div>
        <div className="page-actions">
          <label htmlFor={videoFilterId} className="visually-hidden">
            Scope to video
          </label>
          <select
            id={videoFilterId}
            className="video-select"
            value={selectedVideoId}
            onChange={(e) => setSelectedVideoId(e.target.value)}
          >
            <option value="">All library videos</option>
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.title || v.video_id.slice(0, 8)}
              </option>
            ))}
          </select>
          <span className="status-chip status-ok">
            <AgentIcon size={14} />
            <span>
              {agentInfo?.status ?? "ready"} · {agentInfo?.model ?? "HAVEN"}
            </span>
          </span>
        </div>
      </div>

      <section className="agent-chat-panel" aria-label="Agent conversation">
        <div className="agent-messages" ref={scrollRef}>
          {messages.length === 0 && (
            <div className="empty-state agent-welcome">
              <div className="welcome-icon-wrap">
                <SparkleIcon size={28} />
              </div>
              <p className="welcome-lead">
                Ask multi-hop questions across long videos — HAVEN starts from{" "}
                <code>global_summary</code> and drills down via scene browse, two-stage entity
                lookup, and visual confirmation.
              </p>
              <div className="sample-prompts">
                <button
                  type="button"
                  className="btn-xs"
                  onClick={() => setInput("What recurring objects appear across scenes?")}
                >
                  Recurring objects
                </button>
                <button
                  type="button"
                  className="btn-xs"
                  onClick={() => setInput("What happens right before the speaker mentions latency?")}
                >
                  Causal timeline check
                </button>
              </div>
            </div>
          )}

          {messages.map((msg, idx) => (
            <article
              key={idx}
              className={`agent-msg ${msg.role === "user" ? "agent-msg-user" : "agent-msg-bot"}`}
            >
              <div className="agent-msg-meta">
                <strong>{msg.role === "user" ? "You" : "HAVEN Agent"}</strong>
                {msg.iterations !== undefined && (
                  <span className="muted-meta">
                    {msg.iterations} step{msg.iterations === 1 ? "" : "s"}
                    {msg.visualConfirmed ? " · Visually confirmed" : ""}
                  </span>
                )}
              </div>
              <p className="agent-msg-body">{msg.content}</p>

              {msg.citations && msg.citations.length > 0 && (
                <div className="citation-row" aria-label="Timestamp citations">
                  {msg.citations.map((cit, cIdx) => (
                    <button
                      key={`${idx}-${cIdx}`}
                      type="button"
                      className="citation-btn"
                      onClick={() =>
                        onOpenVideo(cit.video_id || selectedVideoId, cit.start_ms, cit.end_ms)
                      }
                    >
                      <TimestampIcon size={13} />
                      <span>{cit.label || cit.timecode}</span>
                    </button>
                  ))}
                </div>
              )}

              {msg.steps && msg.steps.length > 0 && (
                <details className="agent-trace-details">
                  <summary>Tool Reasoning Trace ({msg.steps.length})</summary>
                  <ol className="agent-trace-list">
                    {msg.steps.map((st) => (
                      <li key={st.step}>
                        <code>{st.tool}</code> — {st.thought}
                      </li>
                    ))}
                  </ol>
                </details>
              )}
            </article>
          ))}
          {loading && <div className="muted-meta">Thinking and inspecting timeline…</div>}
        </div>

        <form className="agent-input-bar" onSubmit={handleSubmit}>
          <label htmlFor={promptInputId} className="visually-hidden">
            Ask a multi-hop question about the video library
          </label>
          <input
            id={promptInputId}
            type="text"
            className="search-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a multi-hop video reasoning question…"
            disabled={loading || !libraryId}
          />
          <button type="submit" className="primary-btn" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </section>
    </div>
  );
};
