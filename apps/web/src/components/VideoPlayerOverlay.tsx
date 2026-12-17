import React, { useEffect, useMemo, useRef, useState } from "react";
import { fmtTimecode } from "../api/client";
import type { NamedEntityBox } from "../types";

export interface SeekRequest {
  ms: number;
  nonce: number;
}

interface VideoPlayerOverlayProps {
  videoId: string;
  durationMs: number;
  seekRequest?: SeekRequest | null;
  overlays: NamedEntityBox[];
  events: Array<{ id: string; start_ms: number; end_ms: number; caption: string }>;
  onTimeUpdateMs?: (ms: number) => void;
  onQuickNameTrack?: (entityId: string, currentName: string, currentColor: string) => void;
}

function contrastTextColor(hex: string): string {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return "#ffffff";
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return lum > 0.55 ? "#0f172a" : "#ffffff";
}

export const VideoPlayerOverlay: React.FC<VideoPlayerOverlayProps> = ({
  videoId,
  durationMs,
  seekRequest,
  overlays,
  events,
  onTimeUpdateMs,
  onQuickNameTrack,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const pendingSeekRef = useRef<number | null>(null);

  const [currentMs, setCurrentMs] = useState(seekRequest?.ms ?? 0);
  const [entityFilter, setEntityFilter] = useState("");
  const [namedOnly, setNamedOnly] = useState(false);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number }>({ w: 16, h: 9 });
  const [stageDims, setStageDims] = useState<{ w: number; h: number }>({ w: 16, h: 9 });

  const applySeek = (ms: number) => {
    const v = videoRef.current;
    const clamped = Math.max(0, ms);
    setCurrentMs(clamped);
    onTimeUpdateMs?.(clamped);
    if (!v) return;
    if (v.readyState >= 1) {
      v.currentTime = clamped / 1000;
      pendingSeekRef.current = null;
    } else {
      pendingSeekRef.current = clamped;
    }
  };

  useEffect(() => {
    if (seekRequest) {
      applySeek(seekRequest.ms);
    } else {
      applySeek(0);
    }
  }, [seekRequest?.nonce, seekRequest?.ms, videoId]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const cr = entries[0]?.contentRect;
      if (cr && cr.width > 0 && cr.height > 0) {
        setStageDims({ w: cr.width, h: cr.height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Compute rendered video content rectangle so bounding boxes align on non-16:9 media
  const contentRect = useMemo(() => {
    const sw = stageDims.w;
    const sh = stageDims.h;
    const vw = videoDims.w || 16;
    const vh = videoDims.h || 9;
    const stageRatio = sw / sh;
    const videoRatio = vw / vh;
    if (Math.abs(stageRatio - videoRatio) < 0.01) {
      return { left: 0, top: 0, width: sw, height: sh };
    }
    if (videoRatio > stageRatio) {
      const h = sw / videoRatio;
      return { left: 0, top: (sh - h) / 2, width: sw, height: h };
    }
    const w = sh * videoRatio;
    return { left: (sw - w) / 2, top: 0, width: w, height: sh };
  }, [stageDims, videoDims]);

  const activeBoxes = useMemo(() => {
    const q = entityFilter.trim().toLowerCase();
    const nearby = overlays.filter((o) => {
      const fms = o.frame_ms ?? 0;
      if (Math.abs(fms - currentMs) > 650) return false;
      if (namedOnly && (!o.name || o.name.startsWith("Person trk_"))) return false;
      if (q && !(o.name || "").toLowerCase().includes(q) && !o.label.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
    const best = new Map<string, NamedEntityBox>();
    for (const item of nearby) {
      const prev = best.get(item.track_id);
      if (!prev || Math.abs((item.frame_ms ?? 0) - currentMs) < Math.abs((prev.frame_ms ?? 0) - currentMs)) {
        best.set(item.track_id, item);
      }
    }
    return Array.from(best.values());
  }, [overlays, currentMs, entityFilter, namedOnly]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    if (
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLButtonElement ||
      target instanceof HTMLVideoElement
    ) {
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    if (e.key === "k" || e.key === " ") {
      e.preventDefault();
      v.paused ? void v.play() : v.pause();
    } else if (e.key === "j" || e.key === "ArrowLeft") {
      e.preventDefault();
      applySeek(Math.max(0, currentMs - 5000));
    } else if (e.key === "l" || e.key === "ArrowRight") {
      e.preventDefault();
      applySeek(currentMs + 5000);
    }
  };

  return (
    <div onKeyDown={handleKeyDown} tabIndex={0} aria-label="Video player region">
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.5rem",
          alignItems: "center",
          marginBottom: "0.625rem",
        }}
      >
        <label htmlFor="track-filter" className="visually-hidden">
          Filter tracked people by name
        </label>
        <input
          id="track-filter"
          type="search"
          className="input"
          style={{ maxWidth: 260 }}
          placeholder="Track person by name..."
          value={entityFilter}
          onChange={(e) => setEntityFilter(e.target.value)}
        />
        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
          <input type="checkbox" checked={namedOnly} onChange={(e) => setNamedOnly(e.target.checked)} />
          Named only
        </label>
        <span className="pill tabular" style={{ marginInlineStart: "auto" }}>
          {fmtTimecode(currentMs)} / {fmtTimecode(durationMs)}
        </span>
      </div>

      <div
        ref={stageRef}
        style={{
          position: "relative",
          background: "#000",
          borderRadius: 10,
          overflow: "hidden",
          aspectRatio: "16 / 9",
        }}
      >
        <video
          ref={videoRef}
          src={`/api/media/${videoId}/stream`}
          controls
          preload="metadata"
          style={{ width: "100%", height: "100%", display: "block" }}
          onLoadedMetadata={(e) => {
            const v = e.currentTarget;
            if (v.videoWidth > 0 && v.videoHeight > 0) {
              setVideoDims({ w: v.videoWidth, h: v.videoHeight });
            }
            if (pendingSeekRef.current !== null) {
              v.currentTime = pendingSeekRef.current / 1000;
              pendingSeekRef.current = null;
            }
          }}
          onTimeUpdate={(e) => {
            const ms = Math.round(e.currentTarget.currentTime * 1000);
            setCurrentMs(ms);
            onTimeUpdateMs?.(ms);
          }}
        />
        <svg
          viewBox="0 0 1000 1000"
          preserveAspectRatio="none"
          aria-hidden="true"
          style={{
            position: "absolute",
            left: contentRect.left,
            top: contentRect.top,
            width: contentRect.width,
            height: contentRect.height,
            pointerEvents: "none",
          }}
        >
          {activeBoxes.map((b) => {
            const x = b.box.x1 * 1000;
            const y = b.box.y1 * 1000;
            const w = Math.max(8, (b.box.x2 - b.box.x1) * 1000);
            const h = Math.max(8, (b.box.y2 - b.box.y1) * 1000);
            const strokeColor = b.color || "#ef4444";
            const label = b.name || b.track_id;
            const labelW = Math.min(340, Math.max(90, label.length * 11 + 16));
            const labelX = Math.min(1000 - labelW, Math.max(0, x));
            const labelY = y >= 32 ? y - 30 : Math.min(970, y + 4);
            return (
              <g key={b.track_id}>
                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={4}
                  rx={4}
                />
                <rect x={labelX} y={labelY} width={labelW} height={28} fill={strokeColor} rx={4} />
                <text
                  x={labelX + 8}
                  y={labelY + 20}
                  fill={contrastTextColor(strokeColor)}
                  fontSize={18}
                  fontWeight={700}
                >
                  {label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Keyboard-accessible tracked entities bar */}
      {activeBoxes.length > 0 && (
        <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", marginTop: "0.5rem", alignItems: "center" }}>
          <span style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>In frame:</span>
          {activeBoxes.map((b) => {
            const label = b.name || b.track_id;
            const color = b.color || "#ef4444";
            return b.entity_id && onQuickNameTrack ? (
              <button
                key={b.track_id}
                type="button"
                className="pill"
                style={{ borderColor: color, cursor: "pointer" }}
                onClick={() => onQuickNameTrack(b.entity_id!, label, color)}
                aria-label={`Name or recolor ${label}`}
              >
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: color }} />
                {label}
              </button>
            ) : (
              <span key={b.track_id} className="pill" style={{ borderColor: color }}>
                {label}
              </span>
            );
          })}
        </div>
      )}

      {/* Interactive Event Timeline Heatmap */}
      {durationMs > 0 && events.length > 0 && (
        <div
          role="group"
          aria-label="Event timeline markers"
          style={{
            position: "relative",
            height: 28,
            marginTop: "0.5rem",
            background: "var(--bg-rail)",
            border: "1px solid var(--border-color)",
            borderRadius: 6,
            overflow: "hidden",
          }}
        >
          {events.map((ev) => {
            const leftPct = (ev.start_ms / durationMs) * 100;
            const widthPct = Math.max(1.2, ((ev.end_ms - ev.start_ms) / durationMs) * 100);
            const active = currentMs >= ev.start_ms && currentMs < ev.end_ms;
            return (
              <button
                key={ev.id}
                type="button"
                aria-label={`Jump to ${fmtTimecode(ev.start_ms)}: ${ev.caption || "Event"}`}
                title={`${fmtTimecode(ev.start_ms)} - ${ev.caption || "Event"}`}
                onClick={() => applySeek(ev.start_ms)}
                style={{
                  position: "absolute",
                  left: `${leftPct}%`,
                  width: `${widthPct}%`,
                  top: 0,
                  bottom: 0,
                  border: 0,
                  borderInlineEnd: "1px solid var(--bg-canvas)",
                  background: active ? "var(--accent)" : "color-mix(in srgb, var(--accent) 34%, transparent)",
                  cursor: "pointer",
                  padding: 0,
                }}
              />
            );
          })}
        </div>
      )}

      <div style={{ marginTop: "0.4rem", fontSize: "0.78rem", color: "var(--text-secondary)" }}>
        Shortcuts (when player region focused): <kbd>K</kbd>/<kbd>Space</kbd> play/pause · <kbd>J</kbd>/<kbd>←</kbd> -5s · <kbd>L</kbd>/<kbd>→</kbd> +5s
      </div>
    </div>
  );
};
