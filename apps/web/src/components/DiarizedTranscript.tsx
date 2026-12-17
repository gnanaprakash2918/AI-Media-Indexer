import React, { useMemo, useState } from "react";
import { fmtTimecode } from "../api/client";
import type { TranscriptLine } from "../types";

interface DiarizedTranscriptProps {
  lines: TranscriptLine[];
  currentMs: number;
  onSeek: (ms: number) => void;
  onAssignSpeaker?: (speakerId: string) => void;
}

export const DiarizedTranscript: React.FC<DiarizedTranscriptProps> = ({
  lines,
  currentMs,
  onSeek,
  onAssignSpeaker,
}) => {
  const [filter, setFilter] = useState("");

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return lines;
    return lines.filter(
      (l) =>
        l.text.toLowerCase().includes(q) ||
        (l.speaker_name || l.speaker_id || "").toLowerCase().includes(q)
    );
  }, [lines, filter]);

  if (!lines.length) {
    return (
      <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
        No diarized speech turns found for this media yet.
      </div>
    );
  }

  return (
    <div
      className="surface-card"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "0.55rem",
        maxHeight: "520px",
        overflowY: "auto",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
        <h2 style={{ margin: 0 }}>Diarized Transcript</h2>
        <input
          type="search"
          className="input"
          style={{ maxWidth: 190, padding: "0.3rem 0.55rem", fontSize: "0.82rem" }}
          placeholder="Filter speaker or text..."
          aria-label="Filter transcript by speaker or text"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
      </div>

      {filtered.map((line) => {
        const isActive = currentMs >= line.start_ms && currentMs <= line.end_ms;
        const speakerLabel = line.speaker_name || line.speaker_id || "Speaker";
        const badgeColor = line.color || "#3b82f6";
        const canAssign = Boolean(line.speaker_id && onAssignSpeaker);

        return (
          <div
            key={line.id}
            className="deferred-item"
            aria-current={isActive ? "true" : undefined}
            style={{
              display: "grid",
              gridTemplateColumns: "auto minmax(0, 1fr)",
              gap: "0.65rem",
              padding: "0.5rem 0.65rem",
              borderRadius: 8,
              border: `1px solid ${isActive ? "var(--accent)" : "var(--border-color)"}`,
              background: isActive ? "color-mix(in srgb, var(--accent) 8%, var(--bg-surface))" : "transparent",
            }}
          >
            <button
              type="button"
              className="btn tabular"
              style={{ padding: "0.2rem 0.45rem", fontSize: "0.78rem", alignSelf: "start" }}
              onClick={() => onSeek(line.start_ms)}
              aria-label={`Jump video to ${fmtTimecode(line.start_ms)}`}
            >
              {fmtTimecode(line.start_ms)}
            </button>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", marginBottom: "0.2rem" }}>
                {canAssign ? (
                  <button
                    type="button"
                    className="pill"
                    style={{ borderColor: badgeColor, cursor: "pointer" }}
                    onClick={() => onAssignSpeaker!(line.speaker_id!)}
                    aria-label={`Assign name to ${speakerLabel}`}
                  >
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: badgeColor,
                        display: "inline-block",
                      }}
                    />
                    {speakerLabel}
                  </button>
                ) : (
                  <span className="pill" style={{ borderColor: badgeColor }}>
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: badgeColor,
                        display: "inline-block",
                      }}
                    />
                    {speakerLabel}
                  </span>
                )}
                <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)", textTransform: "uppercase" }}>
                  {line.language}
                </span>
              </div>
              <p style={{ margin: 0, fontSize: "0.88rem", maxWidth: "65ch" }}>{line.text}</p>
            </div>
          </div>
        );
      })}
    </div>
  );
};
