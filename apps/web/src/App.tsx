import React, { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  fetchLibraries,
  fetchLibraryVideos,
  streamSearch,
  submitFeedback,
} from "./api/client";
import {
  AgentIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  DashboardIcon,
  FacesIcon,
  IngestIcon,
  MenuIcon,
  MoonIcon,
  SearchIcon,
  SettingsIcon,
  SunIcon,
  VoicesIcon,
} from "./components/Icons";
import { NavigationDrawer, type NavItem } from "./components/NavigationDrawer";
import { ResultCard } from "./components/ResultCard";
import { ToastRegion, type ToastItem } from "./components/ToastRegion";
import { VideoPlayer } from "./components/VideoPlayer";
import { AgentPage } from "./pages/AgentPage";
import { DashboardPage } from "./pages/DashboardPage";
import { FacesPage } from "./pages/FacesPage";
import { IngestPage } from "./pages/IngestPage";
import { SettingsPage } from "./pages/SettingsPage";
import { VoicesPage } from "./pages/VoicesPage";
import type {
  LibrarySummary,
  RelatedMomentItem,
  SearchHit,
  SearchStage,
  VideoSummary,
} from "./types";
import {
  applyColorScheme,
  readStoredColorScheme,
  resolveEffectiveScheme,
  toggleTwoStateColorScheme,
  type ColorSchemePreference,
} from "./utils/theme";
import {
  buildDeepLinkSearch,
  parseDeepLink,
  type PageId,
} from "./utils/timecode";

const NAV_ITEMS: NavItem[] = [
  { id: "dashboard", label: "Dashboard", icon: <DashboardIcon size={18} /> },
  { id: "search", label: "Search & Review", icon: <SearchIcon size={18} /> },
  { id: "ingest", label: "Ingest", icon: <IngestIcon size={18} /> },
  { id: "faces", label: "Faces", icon: <FacesIcon size={18} /> },
  { id: "voices", label: "Voices", icon: <VoicesIcon size={18} /> },
  { id: "agent", label: "Agent", icon: <AgentIcon size={18} /> },
  { id: "settings", label: "Settings", icon: <SettingsIcon size={18} /> },
];

const PAGE_TITLES: Record<PageId, string> = {
  dashboard: "Dashboard | AI Media Indexer",
  search: "Search & Review | AI Media Indexer",
  ingest: "Ingest | AI Media Indexer",
  faces: "Faces | AI Media Indexer",
  voices: "Voices | AI Media Indexer",
  agent: "HAVEN Agent | AI Media Indexer",
  settings: "Settings | AI Media Indexer",
};

function hitKey(hit: SearchHit, idx: number): string {
  return `${hit.media_id}:${hit.event_id ?? idx}:${hit.span.start_ms}:${hit.span.end_ms}`;
}

export const App: React.FC = () => {
  const initialDeepLink = useRef(parseDeepLink(window.location.search));

  const [activePage, setActivePage] = useState<PageId>(
    () => initialDeepLink.current.page ?? "search"
  );
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const mobileMenuBtnRef = useRef<HTMLButtonElement | null>(null);

  const [colorScheme, setColorScheme] = useState<ColorSchemePreference>(() =>
    readStoredColorScheme()
  );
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

  const [feedbackMap, setFeedbackMap] = useState<
    Record<string, "approve" | "reject" | "nudge">
  >({});
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const streamCancelRef = useRef<(() => void) | null>(null);
  const libSelectId = useId();
  const quickVideoId = useId();

  const pushToast = useCallback(
    (message: string, tone: "info" | "success" | "error" = "info") => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
    },
    []
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Update document title on view switch + listen for cross-tab color-scheme storage changes
  useEffect(() => {
    document.title = PAGE_TITLES[activePage];
  }, [activePage]);

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === "color-scheme") {
        const next = readStoredColorScheme();
        setColorScheme(next);
        applyColorScheme(next);
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const handleSetColorScheme = useCallback((next: ColorSchemePreference) => {
    applyColorScheme(next);
    setColorScheme(next);
  }, []);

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

  // Sync URL query parameters for deep-linking (?page=&lib=&v=<id>&t=<start>-<end>)
  useEffect(() => {
    const nextSearch = buildDeepLinkSearch({
      page: activePage,
      libraryId: selectedLibraryId || null,
      videoId: activePlayerTarget?.videoId ?? null,
      startMs: activePlayerTarget?.startMs ?? null,
      endMs: activePlayerTarget?.endMs ?? null,
      query,
    });
    if (window.location.search !== nextSearch) {
      window.history.replaceState(null, "", `${window.location.pathname}${nextSearch}`);
    }
  }, [activePage, activePlayerTarget, query, selectedLibraryId]);

  // Listen to browser back/forward popstate
  useEffect(() => {
    const onPopState = () => {
      const dl = parseDeepLink(window.location.search);
      if (dl.page) setActivePage(dl.page);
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

  const openVideoAt = useCallback((videoId: string, startMs = 0, endMs?: number) => {
    setActivePlayerTarget({
      videoId,
      startMs,
      endMs: endMs ?? startMs + 4000,
      explicitSeekMs: startMs,
      eventId: null,
    });
    setActivePage("search");
  }, []);

  const runSearch = useCallback(
    (qText: string) => {
      const trimmed = qText.trim();
      if (!trimmed || !selectedLibraryId) return;

      streamCancelRef.current?.();
      setActivePage("search");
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
            pushToast("Search stream connection failed", "error");
          },
        },
        { limit: 20, enableVlmVerify: true }
      );
    },
    [pushToast, selectedLibraryId]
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
        const msg = res.promoted_eval_query_id
          ? `Saved (${action}) & promoted to eval_queries (${res.promoted_eval_query_id.slice(0, 8)})`
          : `Saved feedback (${action})`;
        setFeedbackNotice(msg);
        pushToast(msg, "success");
      } catch (err) {
        const msg = `Feedback failed: ${err instanceof Error ? err.message : String(err)}`;
        setFeedbackNotice(msg);
        pushToast(msg, "error");
      }
    },
    [activePlayerTarget, hits, pushToast, query, selectedIdx, selectedLibraryId]
  );

  const activeLibrary = libraries.find((l) => l.id === selectedLibraryId) ?? null;
  const effectiveScheme = resolveEffectiveScheme(colorScheme);

  return (
    <div className={`studio-layout ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      {/* Persistent Desktop Sidebar Navigation */}
      <aside className="desktop-sidebar" aria-label="Workspace navigation">
        <div className="sidebar-brand">
          <div className="brand-title-wrap">
            <span className="brand-dot" aria-hidden="true" />
            {!sidebarCollapsed && <span className="brand-wordmark">MediaSearch AI</span>}
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-expanded={!sidebarCollapsed}
            onClick={() => setSidebarCollapsed((c) => !c)}
          >
            {sidebarCollapsed ? <ChevronRightIcon size={16} /> : <ChevronLeftIcon size={16} />}
          </button>
        </div>

        <nav aria-label="Primary" className="sidebar-nav">
          <ul className="nav-list">
            {NAV_ITEMS.map((item) => {
              const active = item.id === activePage;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    className={`nav-link-btn ${active ? "active" : ""}`}
                    aria-current={active ? "page" : undefined}
                    onClick={() => setActivePage(item.id)}
                  >
                    <span className="nav-icon-slot">{item.icon}</span>
                    {!sidebarCollapsed && <span className="nav-label">{item.label}</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        <div className="sidebar-footer">
          <button
            type="button"
            className="ctrl-btn theme-quick-btn"
            aria-label={
              effectiveScheme === "dark" ? "Switch to light theme" : "Switch to dark theme"
            }
            onClick={() => setColorScheme((cur) => toggleTwoStateColorScheme(cur))}
          >
            {effectiveScheme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
            {!sidebarCollapsed && (
              <span>{effectiveScheme === "dark" ? "Light Mode" : "Dark Mode"}</span>
            )}
          </button>
        </div>
      </aside>

      {/* Mobile Modal Navigation Drawer (<dialog> + scroll-snap swipe) */}
      <NavigationDrawer
        open={mobileDrawerOpen}
        items={NAV_ITEMS}
        activePage={activePage}
        onSelectPage={setActivePage}
        onOpenStateChange={setMobileDrawerOpen}
        triggerRef={mobileMenuBtnRef}
      />

      <div className="studio-main-column">
        <header className="app-header">
          <div className="header-left">
            <button
              ref={mobileMenuBtnRef}
              type="button"
              id="drawer-open"
              className="icon-btn mobile-menu-btn"
              aria-label="Open navigation menu"
              aria-expanded={mobileDrawerOpen}
              aria-controls="mobile-nav-drawer"
              onClick={() => setMobileDrawerOpen(true)}
            >
              <MenuIcon size={18} />
            </button>

            <label htmlFor={libSelectId} className="visually-hidden">
              Select active library
            </label>
            <select
              id={libSelectId}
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
          </div>

          <search className="header-search-wrap">
            <form
              className="search-pill-form"
              onSubmit={(e) => {
                e.preventDefault();
                runSearch(query);
              }}
            >
              <span className="search-leading-icon">
                <SearchIcon size={16} />
              </span>
              <label htmlFor="global-search-input" className="visually-hidden">
                Search indexed videos
              </label>
              <input
                id="global-search-input"
                type="search"
                className="search-pill-input"
                data-testid="search-input"
                placeholder='Search speech, visuals, OCR, entities (e.g. "00:00:02.000" or Dr. Priya)…'
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button type="submit" className="search-btn" data-testid="search-submit">
                Search
              </button>
            </form>
          </search>

          {activePage === "search" && (
            <div className="stage-status" data-testid="search-stage">
              <span className={`stage-pill stage-${searchStage}`}>{searchStage}</span>
              {elapsedMs !== null && (
                <span className="elapsed-pill">{elapsedMs.toFixed(0)} ms</span>
              )}
            </div>
          )}
        </header>

        <main id="main-content" tabIndex={-1} className="main-viewport">
          {activePage === "dashboard" && (
            <DashboardPage
              libraryId={selectedLibraryId}
              videos={videos}
              onNavigate={setActivePage}
              onOpenVideo={openVideoAt}
            />
          )}

          {activePage === "search" && (
            <div className="search-review-wrapper">
              <div className="search-page-titlebar">
                <h1 className="page-title">Search & Single-Clock Review</h1>
              </div>

              <div className="workspace-grid">
                <aside className="results-pane" aria-label="Search results">
                  <div className="pane-header">
                    <h2>Results ({hits.length})</h2>
                    {videos.length > 0 && (
                      <div>
                        <label htmlFor={quickVideoId} className="visually-hidden">
                          Quick open video
                        </label>
                        <select
                          id={quickVideoId}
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
                      </div>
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
                        Run a multimodal query or open a deep link{" "}
                        <code>?v=&lt;id&gt;&amp;t=&lt;start&gt;-&lt;end&gt;</code>.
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
                        selected={
                          idx === selectedIdx && activePlayerTarget?.videoId === hit.media_id
                        }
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

                <section className="player-pane" aria-label="Single-clock video player">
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
                      Select a library and search result or video to launch the single-clock
                      review player.
                    </div>
                  )}
                </section>
              </div>
            </div>
          )}

          {activePage === "ingest" && (
            <IngestPage
              libraryId={selectedLibraryId}
              onLibraryCreated={(lib) => {
                setLibraries((prev) =>
                  prev.some((x) => x.id === lib.id) ? prev : [...prev, lib]
                );
                setSelectedLibraryId(lib.id);
              }}
              onNotify={pushToast}
            />
          )}

          {activePage === "faces" && (
            <FacesPage
              libraryId={selectedLibraryId}
              onOpenVideo={openVideoAt}
              onNotify={pushToast}
            />
          )}

          {activePage === "voices" && (
            <VoicesPage
              libraryId={selectedLibraryId}
              onOpenVideo={openVideoAt}
              onNotify={pushToast}
            />
          )}

          {activePage === "agent" && (
            <AgentPage
              libraryId={selectedLibraryId}
              videos={videos}
              onOpenVideo={openVideoAt}
            />
          )}

          {activePage === "settings" && (
            <SettingsPage
              library={activeLibrary}
              colorScheme={colorScheme}
              onChangeColorScheme={handleSetColorScheme}
              onLibraryUpdated={(updated) =>
                setLibraries((prev) =>
                  prev.map((l) => (l.id === updated.id ? updated : l))
                )
              }
              onNotify={pushToast}
            />
          )}
        </main>
      </div>

      <ToastRegion toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
};
