import React, { useEffect, useMemo, useState } from "react";
import { apiUrl, fetchEventContext } from "../api/client";
import type {
  EventContextResponse,
  EvidenceLineItem,
  NormBoxTuple,
  OcrBoxItem,
  RelatedMomentItem,
  SearchHit,
  TrackBoxItem,
} from "../types";
import { formatMsToTimecode } from "../utils/timecode";

export interface ResultCardProps {
  libraryId: string;
  hit: SearchHit;
  index: number;
  selected: boolean;
  feedbackStatus?: "approve" | "reject" | "nudge" | null;
  onSelect: (hit: SearchHit, seekMs?: number) => void;
  onSelectRelated: (moment: RelatedMomentItem) => void;
  onQuickFeedback?: (hit: SearchHit, action: "approve" | "reject") => void;
}

interface DrawnBox {
  id: string;
  bbox: NormBoxTuple;
  label: string;
  color: string;
}

const contextCache = new Map<string, EventContextResponse>();

const MODALITY_COLORS: Record<string, string> = {
  vision: "chip-vision",
  text: "chip-text",
  speech: "chip-speech",
  ocr: "chip-ocr",
  audio: "chip-audio",
  entity: "chip-entity",
  reranker: "chip-reranker",
};

export const ResultCard: React.FC<ResultCardProps> = ({
  libraryId,
  hit,
  index,
  selected,
  feedbackStatus,
  onSelect,
  onSelectRelated,
  onQuickFeedback,
}) => {
  const cacheKey = hit.event_id ? `${libraryId}:${hit.media_id}:${hit.event_id}` : null;
  const [context, setContext] = useState<EventContextResponse | null>(() =>
    cacheKey ? contextCache.get(cacheKey) ?? null : null
  );
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
    if (!hit.event_id || !cacheKey) {
      setContext(null);
      return;
    }
    const cached = contextCache.get(cacheKey);
    if (cached) {
      setContext(cached);
      return;
    }
    let cancelled = false;
    fetchEventContext(libraryId, hit.media_id, hit.event_id)
      .then((res) => {
        contextCache.set(cacheKey, res);
        if (!cancelled) setContext(res);
      })
      .catch(() => {
        if (!cancelled) setContext(null);
      });
    return () => {
      cancelled = true;
    };
  }, [cacheKey, hit.event_id, hit.media_id, libraryId]);

  const thumbnailUrl = useMemo(() => {
    if (context?.thumbnail_url) return apiUrl(context.thumbnail_url);
    if (hit.event_id) {
      return apiUrl(`/libraries/${libraryId}/videos/${hit.media_id}/events/${hit.event_id}/keyframe`);
    }
    return apiUrl(
      `/libraries/${libraryId}/videos/${hit.media_id}/thumbnail?t_ms=${Math.max(0, Math.round(hit.span.start_ms))}`
    );
  }, [context?.thumbnail_url, hit.event_id, hit.media_id, hit.span.start_ms, libraryId]);

  const drawnBoxes = useMemo<DrawnBox[]>(() => {
    const out: DrawnBox[] = [];
    if (context) {
      context.ocr_boxes.slice(0, 3).forEach((ob: OcrBoxItem) => {
        out.push({
          id: `ocr:${ob.id}`,
          bbox: ob.bbox,
          label: ob.text ? `OCR: ${ob.text}` : "OCR",
          color: "#a78bfa",
        });
      });
      context.track_boxes.slice(0, 3).forEach((tb: TrackBoxItem) => {
        out.push({
          id: `trk:${tb.id}`,
          bbox: tb.bbox,
          label: `${tb.kind}: ${tb.label}`,
          color: tb.kind === "face" ? "#34d399" : "#fbbf24",
        });
      });
      if (out.length === 0 && context.best_box) {
        out.push({
          id: "best",
          bbox: context.best_box,
          label: "Focus",
          color: "#38bdf8",
        });
      }
    }
    return out;
  }, [context]);

  const modalityEntries = useMemo(() => {
    const scores = hit.metadata?.modality_scores ?? {};
    return Object.entries(scores)
      .filter(([, val]) => typeof val === "number" && val > 0)
      .sort((a, b) => b[1] - a[1]);
  }, [hit.metadata?.modality_scores]);

  const evidenceLines = useMemo<EvidenceLineItem[]>(() => {
    if (context && context.evidence_lines.length > 0) {
      return context.evidence_lines.slice(0, 4);
    }
    if (hit.snippet) {
      return [
        {
          timestamp_ms: hit.span.start_ms,
          end_ms: hit.span.end_ms,
          modality: hit.metadata?.level || "event",
          text: hit.snippet,
        },
      ];
    }
    return [];
  }, [context, hit.metadata?.level, hit.snippet, hit.span.end_ms, hit.span.start_ms]);

  const relatedMoments = useMemo<RelatedMomentItem[]>(() => {
    return context?.related_moments?.slice(0, 3) ?? [];
  }, [context]);

  const badge = hit.metadata?.verification_badge;
  const unchecked = hit.metadata?.unchecked_constraints ?? [];

  return (
    <article
      data-testid={`result-card-${index}`}
      data-selected={selected ? "true" : "false"}
      data-start-ms={hit.span.start_ms}
      data-end-ms={hit.span.end_ms}
      className={`result-card ${selected ? "result-card-selected" : ""}`}
      onClick={() => onSelect(hit)}
    >
      <div className="result-card-top">
        <div className="result-thumb-wrap">
          {!imgError ? (
            <img
              src={thumbnailUrl}
              alt={hit.snippet || `Hit ${index + 1}`}
              className="result-thumb-img"
              loading="lazy"
              onError={() => setImgError(true)}
            />
          ) : (
            <div className="result-thumb-fallback">No frame</div>
          )}

          {drawnBoxes.length > 0 && (
            <svg
              className="result-thumb-overlay"
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              aria-label="Detected bounding boxes"
            >
              {drawnBoxes.map((b) => {
                const [x1, y1, x2, y2] = b.bbox;
                return (
                  <g key={b.id} data-testid="result-card-box" data-bbox={b.bbox.join(",")}>
                    <rect
                      x={x1}
                      y={y1}
                      width={Math.max(0.005, x2 - x1)}
                      height={Math.max(0.005, y2 - y1)}
                      fill="none"
                      stroke={b.color}
                      strokeWidth={0.015}
                    />
                  </g>
                );
              })}
            </svg>
          )}
          <span className="result-rank-pill">#{index + 1}</span>
        </div>

        <div className="result-body">
          <div className="result-header-row">
            <span className="timecode-range" data-testid={`result-range-${index}`}>
              {formatMsToTimecode(hit.span.start_ms)} – {formatMsToTimecode(hit.span.end_ms)}
            </span>
            <span className="score-pill">{(hit.score * 100).toFixed(1)}%</span>
            {badge && (
              <span className={`verify-badge verify-${badge}`} title={hit.metadata?.verification_reason || badge}>
                {badge}
              </span>
            )}
            {feedbackStatus && (
              <span className={`fb-badge fb-${feedbackStatus}`}>{feedbackStatus}</span>
            )}
          </div>

          <p className="result-snippet">{hit.snippet || "Matched timeline segment"}</p>

          <div className="modality-chips">
            {modalityEntries.map(([mod, val]) => (
              <span key={mod} className={`mod-chip ${MODALITY_COLORS[mod] || "chip-default"}`}>
                {mod} {(val * 100).toFixed(0)}%
              </span>
            ))}
            {unchecked.map((c) => (
              <span key={`un_${c}`} className="mod-chip chip-warn" title="Modality unavailable on asset">
                no {c}
              </span>
            ))}
          </div>
        </div>
      </div>

      {evidenceLines.length > 0 && (
        <div className="evidence-list">
          <div className="sub-heading">Timed Evidence</div>
          {evidenceLines.map((ev, evIdx) => (
            <button
              key={`${ev.timestamp_ms}-${ev.modality}-${evIdx}`}
              type="button"
              className="evidence-line-btn"
              onClick={(e) => {
                e.stopPropagation();
                onSelect(hit, ev.timestamp_ms);
              }}
            >
              <span className="ev-ts">{formatMsToTimecode(ev.timestamp_ms)}</span>
              <span className="ev-mod">{ev.speaker ? `${ev.modality}:${ev.speaker}` : ev.modality}</span>
              <span className="ev-txt">{ev.text}</span>
            </button>
          ))}
        </div>
      )}

      {relatedMoments.length > 0 && (
        <div className="related-moments">
          <div className="sub-heading">Related Moments</div>
          <div className="related-list">
            {relatedMoments.map((rm) => (
              <button
                key={rm.event_id}
                type="button"
                className="related-chip"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectRelated(rm);
                }}
              >
                <span className="rel-kind">{rm.link_type}</span>
                <span className="rel-ts">{formatMsToTimecode(rm.start_ms)}</span>
                <span className="rel-txt">{rm.snippet || rm.evidence || "Jump"}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {onQuickFeedback && (
        <div className="card-actions" onClick={(e) => e.stopPropagation()}>
          <button
            type="button"
            className="btn-xs btn-approve"
            onClick={() => onQuickFeedback(hit, "approve")}
          >
            Approve
          </button>
          <button
            type="button"
            className="btn-xs btn-reject"
            onClick={() => onQuickFeedback(hit, "reject")}
          >
            Reject
          </button>
        </div>
      )}
    </article>
  );
};
