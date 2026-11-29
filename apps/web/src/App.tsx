import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchLibraries,
  fetchLibraryVideos,
  streamSearch,
  submitFeedback,
} from "./api/client";
import { ResultCard } from "./components/ResultCard";
import { VideoPlayer } from "./components/VideoPlayer";
import type {
  LibrarySummary,
  RelatedMomentItem,
  SearchHit,
  SearchStage,
  VideoSummary,
} from "./types";
import { buildDeepLinkSearch, parseDeepLink } from "./utils/timecode";

function hitKey(hit: SearchHit, idx: number): string {
  return `${hit.media_id}:${hit.event_id ?? idx}:${hit.span.start_ms}:${hit.span.end_ms}`;
}

export const App: React.FC = () => {
  const initialDeepLink = useRef(parseDeepLink(window.location.search));

  const [libraries, setLibraries] = useState<LibrarySummary[]>([]);
  const [selectedLibraryId, setSelectedLibraryId] = useState<string>(
    initialDeepLink.current.libraryId ?? ""
  );
  const [videos, setVideos] = useState<VideoSummary[]>([]);

  const [query, setQuery] = useState<string>(initialDeepLink.current.query ?? "");
  const [searchStage, setSearchStage] = useState<SearchStage>("idle");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [refusalReason, setRefusalReason] = useState<string | null>(null);
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);

  const [activePlayerTarget, setActivePlayerTarget] = useState<{
    videoId: string;
    startMs: number;
    endMs: number;
    explicitSeekMs?: number | null;
    eventId?: string | null;
  } | null>(() => {
    const dl = initialDeepLink.current;
    if (dl.videoId && dl.startMs !== null) {
      return {
        videoId: dl.videoId,
        startMs: dl.startMs,
        endMs: dl.endMs ?? dl.startMs + 4000,
        explicitSeekMs: null,
        eventId: null,
      };
    }
    return null;
  });

  const [feedbackMap, setFeedbackMap] = useState<Record<string, "approve" | "reject" | "nudge">>({});
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const streamCancelRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    fetchLibraries()
      .then((libs) => {
        setLibraries(libs);
        if (!selectedLibraryId && libs.length > 0) {
          setSelectedLibraryId(libs[0].id);
        }
      })
      .catch(() => setLibraries([]));
  }, [selectedLibraryId]);

  useEffect(() => {
    if (!selectedLibraryId) return;
    fetchLibraryVideos(selectedLibraryId)
      .then((vids) => {
        setVideos(vids);
        if (!activePlayerTarget && vids.length > 0 && hits.length === 0) {
          const first = vids[0];
          setActivePlayerTarget({
            videoId: first.video_id,
            startMs: 0,
            endMs: Math.min(first.duration_ms || 4000, 4000),
            explicitSeekMs: 0,
            eventId: null,
          });
        }
      })
      .catch(() => setVideos([]));
  }, [selectedLibraryId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Sync URL query parameters for deep-linking (?v=<id>&t=<start>-<end>)
  useEffect(() => {
    if (!activePlayerTarget) return;
    const nextSearch = buildDeepLinkSearch({
      libraryId: selectedLibraryId || null,
      videoId: activePlayerTarget.videoId,
      startMs: activePlayerTarget.startMs,
      endMs: activePlayerTarget.endMs,
      query,
    });
    if (nextSearch && window.location.search !== nextSearch) {
      window.history.replaceState(null, "", `${window.location.pathname}${nextSearch}`);
    }
  }, [activePlayerTarget, query, selectedLibraryId]);

  // Listen to browser back/forward popstate
  useEffect(() => {
    const onPopState = () => {
      const dl = parseDeepLink(window.location.search);
      if (dl.libraryId) setSelectedLibraryId(dl.libraryId);
      if (dl.query !== null) setQuery(dl.query);
      if (dl.videoId && dl.startMs !== null) {
        setActivePlayerTarget({
          videoId: dl.videoId,
          startMs: dl.startMs,
          endMs: dl.endMs ?? dl.startMs + 4000,
          explicitSeekMs: null,
          eventId: null,
        });
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const runSearch = useCallback(
    (qText: string) => {
      const trimmed = qText.trim();
      if (!trimmed || !selectedLibraryId) return;

      streamCancelRef.current?.();
      setSearchStage("searching");
      setElapsedMs(null);
      setRefusalReason(null);

      streamCancelRef.current = streamSearch(
        selectedLibraryId,
        trimmed,
        {
          onPage1: (payload) => {
            setSearchStage("page_1");
            setElapsedMs(payload.elapsed_ms);
            setHits(payload.hits);
            if (payload.hits.length > 0) {
              setSelectedIdx(0);
              const top = payload.hits[0];
              setActivePlayerTarget({
                videoId: top.media_id,
                startMs: top.span.start_ms,
                endMs: top.span.end_ms,
                explicitSeekMs: null,
                eventId: top.event_id,
              });
            }
          },
          onReranked: (payload) => {
            setSearchStage("reranked");
            setElapsedMs(payload.elapsed_ms);
            setHits(payload.hits);
          },
          onVerified: (payload) => {
            setSearchStage("verified");
            setElapsedMs(payload.elapsed_ms);
            setRefusalReason(payload.refusal_reason);
            if (payload.hits.length > 0) {
              setHits((prev) => {
                // Keep verified top hits at front while preserving remaining reranked tail
                const verifiedIds = new Set(
                  payload.hits.map((h) => `${h.media_id}:${h.span.start_ms}:${h.span.end_ms}`)
                );
                const tail = prev.filter(
                  (h) => !verifiedIds.has(`${h.media_id}:${h.span.start_ms}:${h.span.end_ms}`)
                );
                return [...payload.hits, ...tail];
              });
            }
          },
          onError: () => {
            setSearchStage("error");
          },
        },
        { limit: 20, enableVlmVerify: true }
      );
    },
    [selectedLibraryId]
  );

  // Auto-run search if URL had ?q=...
  const autoSearchedRef = useRef(false);
  useEffect(() => {
    if (!autoSearchedRef.current && selectedLibraryId && initialDeepLink.current.query) {
      autoSearchedRef.current = true;
      runSearch(initialDeepLink.current.query);
    }
  }, [runSearch, selectedLibraryId]);

  const handleSelectHit = useCallback((hit: SearchHit, idx: number, seekMs?: number) => {
    setSelectedIdx(idx);
    setActivePlayerTarget({
      videoId: hit.media_id,
      startMs: hit.span.start_ms,
      endMs: hit.span.end_ms,
      explicitSeekMs: seekMs ?? null,
      eventId: hit.event_id,
    });
  }, []);

  const handleSelectRelated = useCallback((moment: RelatedMomentItem) => {
    setActivePlayerTarget({
      videoId: moment.video_id,
      startMs: moment.start_ms,
      endMs: moment.end_ms,
      explicitSeekMs: null,
      eventId: moment.event_id,
    });
  }, []);

  const handleNextHit = useCallback(() => {
    if (hits.length === 0) return;
    const next = (selectedIdx + 1) % hits.length;
    handleSelectHit(hits[next], next);
  }, [handleSelectHit, hits, selectedIdx]);

  const handlePrevHit = useCallback(() => {
    if (hits.length === 0) return;
    const prev = (selectedIdx - 1 + hits.length) % hits.length;
    handleSelectHit(hits[prev], prev);
  }, [handleSelectHit, hits, selectedIdx]);

  const handleFeedback = useCallback(
    async (
      action: "approve" | "reject" | "nudge",
      startMs: number,
      endMs: number,
      hitOverride?: SearchHit
    ) => {
      if (!selectedLibraryId) return;
      const targetHit = hitOverride ?? hits[selectedIdx];
      const videoId = targetHit?.media_id ?? activePlayerTarget?.videoId;
      const eventId = targetHit?.event_id ?? activePlayerTarget?.eventId ?? null;
      if (!videoId) return;

      const origStart = targetHit?.span.start_ms ?? startMs;
      const origEnd = targetHit?.span.end_ms ?? endMs;

      try {
        const res = await submitFeedback({
          library_id: selectedLibraryId,
          video_id: videoId,
          event_id: eventId,
          query_text: query.trim() || undefined,
          action,
          start_ms: origStart,
          end_ms: origEnd,
          nudged_start_ms: action === "nudge" ? startMs : undefined,
          nudged_end_ms: action === "nudge" ? endMs : undefined,
          modalities: Object.keys(targetHit?.metadata?.modality_scores ?? {}),
          promote_to_eval: action !== "reject",
        });

        if (targetHit) {
          const key = hitKey(targetHit, selectedIdx);
          setFeedbackMap((prev) => ({ ...prev, [key]: action }));
        }
        setFeedbackNotice(
          res.promoted_eval_query_id
            ? `Saved (${action}) & promoted to eval_queries (${res.promoted_eval_query_id.slice(0, 8)})`
            : `Saved feedback (${action})`
        );
      } catch (err) {
        setFeedbackNotice(
          `Feedback failed: ${err instanceof Error ? err.message : String(err)}`
        );
      }
    },
    [activePlayerTarget, hits, query, selectedIdx, selectedLibraryId]
  );

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-dot" />
          <h1>AI Media Indexer</h1>
          <span className="brand-sub">Single-Clock Review Studio</span>
        </div>

        <form
          className="search-form"
          onSubmit={(e) => {
            e.preventDefault();
            runSearch(query);
          }}
        >
          <select
            aria-label="Library"
            className="lib-select"
            value={selectedLibraryId}
            onChange={(e) => setSelectedLibraryId(e.target.value)}
          >
            {libraries.length === 0 && <option value="">No libraries</option>}
            {libraries.map((lib) => (
              <option key={lib.id} value={lib.id}>
                {lib.name}
              </option>
            ))}
          </select>

          <input
            type="search"
            className="search-input"
            data-testid="search-input"
            placeholder='Search speech, visuals, OCR, entities (e.g. "00:00:02.000" or Dr. Priya)...'
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button type="submit" className="search-btn" data-testid="search-submit">
            Search
          </button>
        </form>

        <div className="stage-status" data-testid="search-stage">
          <span className={`stage-pill stage-${searchStage}`}>{searchStage}</span>
          {elapsedMs !== null && <span className="elapsed-pill">{elapsedMs.toFixed(0)} ms</span>}
        </div>
      </header>

      <main className="workspace-grid">
        <aside className="results-pane">
          <div className="pane-header">
            <h2>Results ({hits.length})</h2>
            {videos.length > 0 && (
              <select
                aria-label="Quick open video"
                className="video-select"
                value={activePlayerTarget?.videoId ?? ""}
                onChange={(e) => {
                  const vid = videos.find((v) => v.video_id === e.target.value);
                  if (vid) {
                    setActivePlayerTarget({
                      videoId: vid.video_id,
                      startMs: 0,
                      endMs: Math.min(vid.duration_ms || 4000, 4000),
                      explicitSeekMs: 0,
                      eventId: null,
                    });
                  }
                }}
              >
                {videos.map((v) => (
                  <option key={v.video_id} value={v.video_id}>
                    {v.title || v.video_id.slice(0, 8)}
                  </option>
                ))}
              </select>
            )}
          </div>

          {refusalReason && (
            <div className="refusal-banner" role="alert">
              {refusalReason}
            </div>
          )}

          <div className="results-list" data-testid="results-list">
            {hits.length === 0 && searchStage === "idle" && (
              <div className="empty-state">
                Run a multimodal query or open a deep link <code>?v=&lt;id&gt;&amp;t=&lt;start&gt;-&lt;end&gt;</code>.
              </div>
            )}
            {hits.length === 0 && searchStage === "verified" && !refusalReason && (
              <div className="empty-state">No matching moments found.</div>
            )}
            {hits.map((hit, idx) => (
              <ResultCard
                key={hitKey(hit, idx)}
                libraryId={selectedLibraryId}
                hit={hit}
                index={idx}
                selected={idx === selectedIdx && activePlayerTarget?.videoId === hit.media_id}
                feedbackStatus={feedbackMap[hitKey(hit, idx)] ?? null}
                onSelect={(h, seekMs) => handleSelectHit(h, idx, seekMs)}
                onSelectRelated={handleSelectRelated}
                onQuickFeedback={(h, act) =>
                  handleFeedback(act, h.span.start_ms, h.span.end_ms, h)
                }
              />
            ))}
          </div>
        </aside>

        <div className="player-pane">
          {selectedLibraryId && activePlayerTarget ? (
            <VideoPlayer
              libraryId={selectedLibraryId}
              videoId={activePlayerTarget.videoId}
              targetStartMs={activePlayerTarget.startMs}
              targetEndMs={activePlayerTarget.endMs}
              explicitSeekMs={activePlayerTarget.explicitSeekMs}
              searchHits={hits}
              onNextHit={hits.length > 1 ? handleNextHit : undefined}
              onPrevHit={hits.length > 1 ? handlePrevHit : undefined}
              onApprove={(s, e) => handleFeedback("approve", s, e)}
              onReject={(s, e) => handleFeedback("reject", s, e)}
              onNudgeBounds={(s, e) => handleFeedback("nudge", s, e)}
              feedbackNotice={feedbackNotice}
            />
          ) : (
            <div className="player-placeholder">
              Select a library and search result or video to launch the single-clock review player.
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
