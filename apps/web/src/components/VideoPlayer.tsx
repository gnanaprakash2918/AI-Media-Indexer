import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  apiUrl,
  fetchSpritesVtt,
  fetchVideoOverlays,
  fetchVideoTimeline,
} from "../api/client";
import type {
  NormBoxTuple,
  OcrBoxItem,
  OverlayResponse,
  SearchHit,
  SpriteCue,
  TrackBoxItem,
  VideoTimelineResponse,
} from "../types";
import { formatMsToTimecode, parseSpritesVtt } from "../utils/timecode";

export interface VideoPlayerProps {
  libraryId: string;
  videoId: string;
  targetStartMs: number;
  targetEndMs: number;
  /** Optional explicit seek override (e.g. clicking an evidence line or transcript segment). */
  explicitSeekMs?: number | null;
  searchHits?: SearchHit[];
  onSeekTimestamp?: (ms: number) => void;
  onNextHit?: () => void;
  onPrevHit?: () => void;
  onNudgeBounds?: (startMs: number, endMs: number) => void;
  onApprove?: (startMs: number, endMs: number) => void;
  onReject?: (startMs: number, endMs: number) => void;
  feedbackNotice?: string | null;
}

const PRE_ROLL_MS = 3000;
const POST_ROLL_MS = 2000;
const NUDGE_STEP_MS = 500;
const J_L_STEP_MS = 5000;

interface ContentRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function computeObjectContainRect(
  containerW: number,
  containerH: number,
  videoW: number,
  videoH: number
): ContentRect {
  if (containerW <= 0 || containerH <= 0) return { x: 0, y: 0, w: 0, h: 0 };
  if (videoW <= 0 || videoH <= 0) return { x: 0, y: 0, w: containerW, h: containerH };
  const scale = Math.min(containerW / videoW, containerH / videoH);
  const w = videoW * scale;
  const h = videoH * scale;
  return {
    x: (containerW - w) / 2,
    y: (containerH - h) / 2,
    w,
    h,
  };
}

function interpolateTrackBox(tb: TrackBoxItem, tMs: number): NormBoxTuple {
  const traj = tb.trajectory;
  if (!traj || traj.length === 0) return tb.bbox;
  if (traj.length === 1 || tMs <= traj[0].t_ms) return traj[0].bbox;
  if (tMs >= traj[traj.length - 1].t_ms) return traj[traj.length - 1].bbox;
  for (let i = 0; i < traj.length - 1; i++) {
    const a = traj[i];
    const b = traj[i + 1];
    if (a.t_ms <= tMs && tMs <= b.t_ms) {
      const dt = b.t_ms - a.t_ms;
      if (dt <= 0 || dt > 3000) {
        return tMs - a.t_ms <= b.t_ms - tMs ? a.bbox : b.bbox;
      }
      const alpha = (tMs - a.t_ms) / dt;
      return [
        a.bbox[0] + alpha * (b.bbox[0] - a.bbox[0]),
        a.bbox[1] + alpha * (b.bbox[1] - a.bbox[1]),
        a.bbox[2] + alpha * (b.bbox[2] - a.bbox[2]),
        a.bbox[3] + alpha * (b.bbox[3] - a.bbox[3]),
      ];
    }
  }
  return tb.bbox;
}

export const VideoPlayer: React.FC<VideoPlayerProps> = ({
  libraryId,
  videoId,
  targetStartMs,
  targetEndMs,
  explicitSeekMs,
  searchHits = [],
  onNextHit,
  onPrevHit,
  onNudgeBounds,
  onApprove,
  onReject,
  feedbackNotice,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const heatmapRef = useRef<HTMLDivElement | null>(null);

  const [timeline, setTimeline] = useState<VideoTimelineResponse | null>(null);
  const [overlays, setOverlays] = useState<OverlayResponse | null>(null);
  const [spriteCues, setSpriteCues] = useState<SpriteCue[]>([]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [currentMs, setCurrentMs] = useState(targetStartMs);
  const [videoDurationMs, setVideoDurationMs] = useState(0);
  const [showTracks, setShowTracks] = useState(true);
  const [showOcr, setShowOcr] = useState(true);
  const [showSpeaker, setShowSpeaker] = useState(true);

  const [nudgedStartMs, setNudgedStartMs] = useState(targetStartMs);
  const [nudgedEndMs, setNudgedEndMs] = useState(targetEndMs);
  const [activeSpeaker, setActiveSpeaker] = useState<string | null>(null);
  const [drawnBoxCount, setDrawnBoxCount] = useState(0);
  const [hoverInfo, setHoverInfo] = useState<{
    ms: number;
    pct: number;
    cue: SpriteCue | null;
  } | null>(null);

  useEffect(() => {
    setNudgedStartMs(targetStartMs);
    setNudgedEndMs(Math.max(targetStartMs + 1, targetEndMs));
  }, [targetStartMs, targetEndMs, videoId]);

  const effectiveDurationMs = Math.max(
    videoDurationMs,
    timeline?.duration_ms ?? 0,
    targetEndMs + POST_ROLL_MS,
    1000
  );

  const playFromMs = Math.max(0, targetStartMs - PRE_ROLL_MS);
  const playUntilMs = Math.min(effectiveDurationMs, targetEndMs + POST_ROLL_MS);

  const proxyUrl = useMemo(
    () => apiUrl(`/libraries/${libraryId}/videos/${videoId}/proxy`),
    [libraryId, videoId]
  );

  useEffect(() => {
    let cancelled = false;
    setTimeline(null);
    setOverlays(null);
    setSpriteCues([]);

    fetchVideoTimeline(libraryId, videoId)
      .then((tl) => {
        if (!cancelled) {
          setTimeline(tl);
          if (tl.duration_ms > 0) setVideoDurationMs(tl.duration_ms);
        }
      })
      .catch(() => {
        if (!cancelled) setTimeline(null);
      });

    fetchVideoOverlays(libraryId, videoId, { step_ms: 500 })
      .then((ov) => {
        if (!cancelled) setOverlays(ov);
      })
      .catch(() => {
        if (!cancelled) setOverlays(null);
      });

    fetchSpritesVtt(libraryId, videoId)
      .then((vtt) => {
        if (!cancelled && vtt) setSpriteCues(parseSpritesVtt(vtt));
      })
      .catch(() => {
        if (!cancelled) setSpriteCues([]);
      });

    return () => {
      cancelled = true;
    };
  }, [libraryId, videoId]);

  const seekToMs = useCallback(
    (ms: number, autoPlay?: boolean) => {
      const vid = videoRef.current;
      const clamped = Math.max(0, Math.min(effectiveDurationMs, ms));
      setCurrentMs(clamped);
      if (!vid) return;
      vid.currentTime = clamped / 1000;
      if (autoPlay) {
        vid.play().catch(() => {
          // Browser autoplay may require user gesture or mute; fallback to muted play attempt
          vid.muted = true;
          vid.play().catch(() => undefined);
        });
      }
    },
    [effectiveDurationMs]
  );

  // Auto-seek & auto-play [start - 3s, end + 2s] when target changes
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    const initialMs =
      explicitSeekMs !== undefined && explicitSeekMs !== null
        ? explicitSeekMs
        : Math.max(0, targetStartMs - PRE_ROLL_MS);

    const startPlayback = () => {
      vid.currentTime = initialMs / 1000;
      setCurrentMs(initialMs);
      vid.play().catch(() => {
        vid.muted = true;
        vid.play().catch(() => undefined);
      });
    };

    if (vid.readyState >= 1) {
      startPlayback();
    } else {
      const onLoaded = () => {
        startPlayback();
      };
      vid.addEventListener("loadedmetadata", onLoaded, { once: true });
      return () => vid.removeEventListener("loadedmetadata", onLoaded);
    }
    return undefined;
  }, [videoId, targetStartMs, targetEndMs, explicitSeekMs]);

  // Draw synchronized bounding boxes & active speaker HUD on canvas
  const drawOverlayAtMs = useCallback(
    (tMs: number) => {
      const canvas = canvasRef.current;
      const vid = videoRef.current;
      const stage = stageRef.current;
      if (!canvas || !vid || !stage) return;

      const cssW = stage.clientWidth;
      const cssH = stage.clientHeight;
      if (cssW <= 0 || cssH <= 0) return;

      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cssW, cssH);

      const contentRect = computeObjectContainRect(
        cssW,
        cssH,
        vid.videoWidth || timeline?.width || 640,
        vid.videoHeight || timeline?.height || 360
      );

      let drawn = 0;

      if (overlays) {
        if (showTracks) {
          for (const tb of overlays.track_boxes) {
            if (tMs < tb.start_ms || tMs >= Math.max(tb.start_ms + 1, tb.end_ms)) {
              continue;
            }
            const [x1, y1, x2, y2] = interpolateTrackBox(tb, tMs);
            const px = contentRect.x + x1 * contentRect.w;
            const py = contentRect.y + y1 * contentRect.h;
            const pw = Math.max(2, (x2 - x1) * contentRect.w);
            const ph = Math.max(2, (y2 - y1) * contentRect.h);

            const color = tb.kind === "face" ? "#34d399" : "#fbbf24";
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.strokeRect(px, py, pw, ph);

            const tag = tb.confidence != null ? `${tb.label} ${(tb.confidence * 100).toFixed(0)}%` : tb.label;
            ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
            const tw = ctx.measureText(tag).width + 8;
            const ly = Math.max(contentRect.y, py - 18);
            ctx.fillStyle = "rgba(10, 14, 22, 0.84)";
            ctx.fillRect(px, ly, tw, 17);
            ctx.fillStyle = color;
            ctx.fillText(tag, px + 4, ly + 12);
            drawn++;
          }
        }

        if (showOcr) {
          const activeOcr: OcrBoxItem[] = overlays.ocr_boxes.filter(
            (ob) => tMs >= ob.start_ms && tMs < Math.max(ob.start_ms + 1, ob.end_ms)
          );
          for (const ob of activeOcr) {
            const [x1, y1, x2, y2] = ob.bbox;
            const px = contentRect.x + x1 * contentRect.w;
            const py = contentRect.y + y1 * contentRect.h;
            const pw = Math.max(2, (x2 - x1) * contentRect.w);
            const ph = Math.max(2, (y2 - y1) * contentRect.h);

            ctx.strokeStyle = "#a78bfa";
            ctx.lineWidth = 2;
            ctx.strokeRect(px, py, pw, ph);

            const label = ob.text ? `OCR: ${ob.text}` : "OCR";
            ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
            const tw = ctx.measureText(label).width + 8;
            const ly = Math.max(contentRect.y, py - 18);
            ctx.fillStyle = "rgba(18, 12, 34, 0.85)";
            ctx.fillRect(px, ly, tw, 17);
            ctx.fillStyle = "#ddd6fe";
            ctx.fillText(label, px + 4, ly + 12);
            drawn++;
          }
        }

        const activeSpk = overlays.speakers.find(
          (sp) => tMs >= sp.start_ms && tMs < Math.max(sp.start_ms + 1, sp.end_ms)
        );
        const spkName = activeSpk?.display_name ?? null;
        setActiveSpeaker((prev) => (prev === spkName ? prev : spkName));

        if (showSpeaker && spkName) {
          const badge = `Speaker: ${spkName}`;
          ctx.font = "600 12px Inter, system-ui, sans-serif";
          const bw = ctx.measureText(badge).width + 16;
          const bx = contentRect.x + 10;
          const by = contentRect.y + 10;
          ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
          ctx.fillRect(bx, by, bw, 24);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1;
          ctx.strokeRect(bx, by, bw, 24);
          ctx.fillStyle = "#e0f2fe";
          ctx.fillText(badge, bx + 8, by + 16);
        }
      }

      setDrawnBoxCount((prev) => (prev === drawn ? prev : drawn));
      ctx.restore();
    },
    [overlays, showOcr, showSpeaker, showTracks, timeline?.height, timeline?.width]
  );

  // Frame-accurate sync via requestVideoFrameCallback + rAF fallback
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;

    let rafId = 0;
    let rvfcId: number | null = null;
    const anyVid = vid as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    };

    const handleFrameMs = (tMs: number) => {
      setCurrentMs(tMs);
      drawOverlayAtMs(tMs);

      if (!vid.paused && tMs >= playUntilMs) {
        if (loopEnabled) {
          vid.currentTime = playFromMs / 1000;
        } else {
          vid.pause();
        }
      }
    };

    if (typeof anyVid.requestVideoFrameCallback === "function") {
      const onVideoFrame = (_now: number, meta: { mediaTime: number }) => {
        const ms = Math.round(meta.mediaTime * 1000);
        handleFrameMs(ms);
        rvfcId = anyVid.requestVideoFrameCallback!(onVideoFrame);
      };
      rvfcId = anyVid.requestVideoFrameCallback(onVideoFrame);
    }

    const tickRaf = () => {
      handleFrameMs(Math.round(vid.currentTime * 1000));
      if (!vid.paused) {
        rafId = requestAnimationFrame(tickRaf);
      }
    };

    const onPlay = () => {
      setIsPlaying(true);
      rafId = requestAnimationFrame(tickRaf);
    };
    const onPause = () => {
      setIsPlaying(false);
      cancelAnimationFrame(rafId);
      handleFrameMs(Math.round(vid.currentTime * 1000));
    };
    const onSeeked = () => {
      handleFrameMs(Math.round(vid.currentTime * 1000));
    };
    const onTimeUpdate = () => {
      handleFrameMs(Math.round(vid.currentTime * 1000));
    };
    const onLoadedMeta = () => {
      if (Number.isFinite(vid.duration) && vid.duration > 0) {
        setVideoDurationMs(Math.round(vid.duration * 1000));
      }
      handleFrameMs(Math.round(vid.currentTime * 1000));
    };

    vid.addEventListener("play", onPlay);
    vid.addEventListener("pause", onPause);
    vid.addEventListener("seeked", onSeeked);
    vid.addEventListener("timeupdate", onTimeUpdate);
    vid.addEventListener("loadedmetadata", onLoadedMeta);

    const resizeObserver = new ResizeObserver(() => {
      drawOverlayAtMs(Math.round(vid.currentTime * 1000));
    });
    if (stageRef.current) resizeObserver.observe(stageRef.current);

    drawOverlayAtMs(Math.round(vid.currentTime * 1000));

    return () => {
      cancelAnimationFrame(rafId);
      if (rvfcId !== null && typeof anyVid.cancelVideoFrameCallback === "function") {
        anyVid.cancelVideoFrameCallback(rvfcId);
      }
      vid.removeEventListener("play", onPlay);
      vid.removeEventListener("pause", onPause);
      vid.removeEventListener("seeked", onSeeked);
      vid.removeEventListener("timeupdate", onTimeUpdate);
      vid.removeEventListener("loadedmetadata", onLoadedMeta);
      resizeObserver.disconnect();
    };
  }, [drawOverlayAtMs, loopEnabled, playFromMs, playUntilMs]);

  // Keyboard hotkeys: J/K/L, N/P, [ / ]
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }

      const key = e.key.toLowerCase();
      const vid = videoRef.current;

      if (key === "j") {
        e.preventDefault();
        if (vid) seekToMs(Math.round(vid.currentTime * 1000) - J_L_STEP_MS);
      } else if (key === "k") {
        e.preventDefault();
        if (vid) {
          if (vid.paused) vid.play().catch(() => undefined);
          else vid.pause();
        }
      } else if (key === "l") {
        e.preventDefault();
        if (vid) seekToMs(Math.round(vid.currentTime * 1000) + J_L_STEP_MS);
      } else if (key === "n") {
        e.preventDefault();
        onNextHit?.();
      } else if (key === "p") {
        e.preventDefault();
        onPrevHit?.();
      } else if (e.key === "[" || e.key === "{") {
        e.preventDefault();
        const cur = vid ? Math.round(vid.currentTime * 1000) : currentMs;
        const nextStart = e.shiftKey
          ? Math.max(0, nudgedStartMs - NUDGE_STEP_MS)
          : Math.min(nudgedEndMs - 100, cur);
        setNudgedStartMs(nextStart);
        onNudgeBounds?.(nextStart, nudgedEndMs);
      } else if (e.key === "]" || e.key === "}") {
        e.preventDefault();
        const cur = vid ? Math.round(vid.currentTime * 1000) : currentMs;
        const nextEnd = e.shiftKey
          ? Math.min(effectiveDurationMs, nudgedEndMs + NUDGE_STEP_MS)
          : Math.max(nudgedStartMs + 100, cur);
        setNudgedEndMs(nextEnd);
        onNudgeBounds?.(nudgedStartMs, nextEnd);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    currentMs,
    effectiveDurationMs,
    nudgedEndMs,
    nudgedStartMs,
    onNextHit,
    onNudgeBounds,
    onPrevHit,
    seekToMs,
  ]);

  // Whole-video relevance heatmap buckets (80 bins)
  const heatmapBins = useMemo(() => {
    const binCount = 80;
    const bins = new Array<number>(binCount).fill(0.08);
    const dur = effectiveDurationMs;
    const relevantSpans: Array<{ start_ms: number; end_ms: number; score: number }> = [];

    for (const h of searchHits) {
      if (h.media_id === videoId) {
        relevantSpans.push({
          start_ms: h.span.start_ms,
          end_ms: h.span.end_ms,
          score: Math.max(0.25, Math.min(1.0, h.score)),
        });
      }
    }
    if (relevantSpans.length === 0 && timeline) {
      for (const ev of timeline.events) {
        if (!ev.is_idle) {
          relevantSpans.push({
            start_ms: ev.start_ms,
            end_ms: ev.end_ms,
            score: 0.45,
          });
        }
      }
    }
    relevantSpans.push({ start_ms: targetStartMs, end_ms: targetEndMs, score: 1.0 });

    for (const sp of relevantSpans) {
      const i0 = Math.max(0, Math.floor((sp.start_ms / dur) * binCount));
      const i1 = Math.min(binCount - 1, Math.floor((sp.end_ms / dur) * binCount));
      for (let i = i0; i <= i1; i++) {
        bins[i] = Math.max(bins[i], sp.score);
      }
    }
    return bins;
  }, [effectiveDurationMs, searchHits, targetEndMs, targetStartMs, timeline, videoId]);

  const handleHeatmapMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = heatmapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ms = Math.round(ratio * effectiveDurationMs);
    const cue =
      spriteCues.find((c) => ms >= c.start_ms && ms < c.end_ms) ??
      spriteCues[spriteCues.length - 1] ??
      null;
    setHoverInfo({ ms, pct: ratio * 100, cue });
  };

  const handleHeatmapClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = heatmapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    seekToMs(Math.round(ratio * effectiveDurationMs));
  };

  const fps = timeline?.fps || 30;
  const currentFrameIdx = Math.round((currentMs / 1000) * fps);

  return (
    <section className="player-panel" data-testid="video-player">
      <div className="player-topbar">
        <div>
          <h2 className="player-title">{timeline?.title || `Video ${videoId.slice(0, 8)}`}</h2>
          <div className="player-clock-row">
            <span className="clock-readout" data-testid="player-clock-ms" data-ms={currentMs}>
              {formatMsToTimecode(currentMs)}
            </span>
            <span className="frame-pill" data-testid="player-frame-idx">
              Frame #{currentFrameIdx} ({fps} fps)
            </span>
            <span className="window-pill">
              Window: {formatMsToTimecode(playFromMs)} – {formatMsToTimecode(playUntilMs)}
            </span>
            {activeSpeaker && (
              <span className="speaker-pill" data-testid="active-speaker-pill">
                Speaker: {activeSpeaker}
              </span>
            )}
          </div>
        </div>

        <div className="player-toggles">
          <button
            type="button"
            className={`toggle-btn ${loopEnabled ? "toggle-on" : ""}`}
            data-testid="loop-toggle"
            onClick={() => setLoopEnabled((v) => !v)}
          >
            {loopEnabled ? "Loop Window: ON" : "Play Once"}
          </button>
          <button
            type="button"
            className="toggle-btn"
            onClick={() => seekToMs(targetStartMs, false)}
          >
            Seek Hit Start ({formatMsToTimecode(targetStartMs)})
          </button>
        </div>
      </div>

      <div
        ref={stageRef}
        className="video-stage"
        data-testid="video-stage"
        data-drawn-boxes={drawnBoxCount}
      >
        <video
          ref={videoRef}
          src={proxyUrl}
          data-testid="proxy-video"
          className="video-element"
          playsInline
          preload="auto"
          controls={false}
          crossOrigin="anonymous"
        />
        <canvas ref={canvasRef} data-testid="overlay-canvas" className="overlay-canvas" />
      </div>

      {/* Whole-video relevance heatmap + hover sprite previews */}
      <div className="heatmap-section">
        <div
          ref={heatmapRef}
          className="heatmap-bar"
          data-testid="relevance-heatmap"
          onMouseMove={handleHeatmapMove}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={handleHeatmapClick}
        >
          <div className="heatmap-bins">
            {heatmapBins.map((val, i) => (
              <div
                key={i}
                className="heatmap-bin"
                style={{
                  height: `${Math.max(18, Math.round(val * 100))}%`,
                  opacity: 0.35 + val * 0.65,
                }}
              />
            ))}
          </div>

          <div
            className="heatmap-preroll"
            style={{
              left: `${(playFromMs / effectiveDurationMs) * 100}%`,
              width: `${Math.max(0.5, ((playUntilMs - playFromMs) / effectiveDurationMs) * 100)}%`,
            }}
          />
          <div
            className="heatmap-target"
            style={{
              left: `${(nudgedStartMs / effectiveDurationMs) * 100}%`,
              width: `${Math.max(0.5, ((nudgedEndMs - nudgedStartMs) / effectiveDurationMs) * 100)}%`,
            }}
          />
          <div
            className="heatmap-playhead"
            style={{ left: `${Math.min(100, (currentMs / effectiveDurationMs) * 100)}%` }}
          />

          {hoverInfo && (
            <div
              className="sprite-tooltip"
              style={{ left: `clamp(72px, ${hoverInfo.pct}%, calc(100% - 72px))` }}
            >
              {hoverInfo.cue && (
                <div
                  className="sprite-preview"
                  style={{
                    width: `${hoverInfo.cue.w}px`,
                    height: `${hoverInfo.cue.h}px`,
                    backgroundImage: `url("${apiUrl(`/libraries/${libraryId}/videos/${videoId}/sprites/${hoverInfo.cue.sheet}`)}")`,
                    backgroundPosition: `-${hoverInfo.cue.x}px -${hoverInfo.cue.y}px`,
                  }}
                />
              )}
              <div className="sprite-ts">{formatMsToTimecode(hoverInfo.ms)}</div>
            </div>
          )}
        </div>
      </div>

      {/* Transport + Overlay Toggles + Boundary Nudge & Feedback Bar */}
      <div className="controls-bar">
        <div className="transport-group">
          <button
            type="button"
            className="ctrl-btn"
            onClick={() => seekToMs(currentMs - J_L_STEP_MS)}
            title="Rewind 5s (J)"
          >
            -5s (J)
          </button>
          <button
            type="button"
            className="ctrl-btn ctrl-primary"
            data-testid="play-pause-btn"
            onClick={() => {
              const vid = videoRef.current;
              if (!vid) return;
              if (vid.paused) vid.play().catch(() => undefined);
              else vid.pause();
            }}
            title="Play / Pause (K)"
          >
            {isPlaying ? "Pause (K)" : "Play (K)"}
          </button>
          <button
            type="button"
            className="ctrl-btn"
            onClick={() => seekToMs(currentMs + J_L_STEP_MS)}
            title="Forward 5s (L)"
          >
            +5s (L)
          </button>
          {onPrevHit && (
            <button type="button" className="ctrl-btn" onClick={onPrevHit} title="Previous Hit (P)">
              Prev (P)
            </button>
          )}
          {onNextHit && (
            <button type="button" className="ctrl-btn" onClick={onNextHit} title="Next Hit (N)">
              Next (N)
            </button>
          )}
        </div>

        <div className="layer-group">
          <label className="layer-check">
            <input type="checkbox" checked={showTracks} onChange={(e) => setShowTracks(e.target.checked)} />
            Tracks
          </label>
          <label className="layer-check">
            <input type="checkbox" checked={showOcr} onChange={(e) => setShowOcr(e.target.checked)} />
            OCR
          </label>
          <label className="layer-check">
            <input type="checkbox" checked={showSpeaker} onChange={(e) => setShowSpeaker(e.target.checked)} />
            Speaker
          </label>
        </div>
      </div>

      <div className="nudge-feedback-bar">
        <div className="bounds-group">
          <span className="bounds-label">Hit Bounds:</span>
          <button
            type="button"
            className="btn-xs"
            onClick={() => {
              const s = Math.max(0, nudgedStartMs - NUDGE_STEP_MS);
              setNudgedStartMs(s);
            }}
          >
            -0.5s
          </button>
          <button
            type="button"
            className="btn-xs"
            title="Set Start to Playhead ([)"
            onClick={() => setNudgedStartMs(Math.min(nudgedEndMs - 100, currentMs))}
          >
            [ {formatMsToTimecode(nudgedStartMs)}
          </button>
          <span className="bounds-sep">→</span>
          <button
            type="button"
            className="btn-xs"
            title="Set End to Playhead (])"
            onClick={() => setNudgedEndMs(Math.max(nudgedStartMs + 100, currentMs))}
          >
            {formatMsToTimecode(nudgedEndMs)} ]
          </button>
          <button
            type="button"
            className="btn-xs"
            onClick={() => {
              const e = Math.min(effectiveDurationMs, nudgedEndMs + NUDGE_STEP_MS);
              setNudgedEndMs(e);
            }}
          >
            +0.5s
          </button>
        </div>

        <div className="feedback-btns">
          <button
            type="button"
            className="btn-fb btn-approve"
            data-testid="btn-approve"
            onClick={() => onApprove?.(nudgedStartMs, nudgedEndMs)}
          >
            Approve
          </button>
          <button
            type="button"
            className="btn-fb btn-nudge"
            data-testid="btn-save-nudge"
            onClick={() => onNudgeBounds?.(nudgedStartMs, nudgedEndMs)}
          >
            Save Nudged Bounds
          </button>
          <button
            type="button"
            className="btn-fb btn-reject"
            data-testid="btn-reject"
            onClick={() => onReject?.(nudgedStartMs, nudgedEndMs)}
          >
            Reject
          </button>
        </div>
      </div>

      {feedbackNotice && <div className="feedback-toast">{feedbackNotice}</div>}

      {/* Synced Click-to-Seek Transcript */}
      <div className="transcript-panel" data-testid="synced-transcript">
        <div className="sub-heading">Synced Transcript (Click to Seek)</div>
        {timeline && timeline.transcript_segments.length > 0 ? (
          <div className="transcript-list">
            {timeline.transcript_segments.map((seg) => {
              const active = currentMs >= seg.start_ms && currentMs < seg.end_ms;
              return (
                <button
                  key={seg.id}
                  type="button"
                  data-active={active ? "true" : "false"}
                  className={`transcript-row ${active ? "transcript-active" : ""}`}
                  onClick={() => seekToMs(seg.start_ms, true)}
                >
                  <span className="tr-ts">{formatMsToTimecode(seg.start_ms)}</span>
                  {seg.speaker_label && <span className="tr-spk">{seg.speaker_label}</span>}
                  <span className="tr-txt">{seg.text}</span>
                </button>
              );
            })}
          </div>
        ) : (
          <div className="transcript-empty">No transcript segments for this asset.</div>
        )}
      </div>

      <div className="hotkey-legend">
        Hotkeys: <kbd>J</kbd> -5s · <kbd>K</kbd> Play/Pause · <kbd>L</kbd> +5s · <kbd>N</kbd>/<kbd>P</kbd> Next/Prev Hit · <kbd>[</kbd>/<kbd>]</kbd> Set In/Out (<kbd>Shift</kbd> ±0.5s)
      </div>
    </section>
  );
};
