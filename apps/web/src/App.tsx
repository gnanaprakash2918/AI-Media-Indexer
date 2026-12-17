import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "./api/client";
import { AskPage } from "./pages/AskPage";
import { EditorPage } from "./pages/EditorPage";
import { EntitiesPage } from "./pages/EntitiesPage";
import { IngestPage } from "./pages/IngestPage";
import { LibraryGraphPage } from "./pages/LibraryGraphPage";
import { PlayerReviewPage } from "./pages/PlayerReviewPage";
import { SearchPage } from "./pages/SearchPage";
import { SettingsPage } from "./pages/SettingsPage";
import type { PageId, VideoSummary } from "./types";

const NAV_GROUPS: Array<{ label: string; items: Array<{ id: PageId; label: string }> }> = [
  {
    label: "Explore",
    items: [
      { id: "search", label: "Search" },
      { id: "ask", label: "Ask AI" },
    ],
  },
  {
    label: "Inspect",
    items: [
      { id: "player", label: "Player & Transcript" },
      { id: "entities", label: "People & Speakers" },
      { id: "library", label: "Timeline & Graph" },
    ],
  },
  {
    label: "Manage",
    items: [
      { id: "ingest", label: "Sources & Jobs" },
      { id: "editor", label: "Clip Redaction" },
      { id: "settings", label: "Settings" },
    ],
  },
];

const VALID_PAGES = new Set<PageId>([
  "search",
  "player",
  "ask",
  "ingest",
  "library",
  "entities",
  "editor",
  "settings",
]);

function readUrlState(): { page: PageId; videoId: string; seekMs: number } {
  const params = new URLSearchParams(window.location.search);
  const rawPage = params.get("page") as PageId | null;
  return {
    page: rawPage && VALID_PAGES.has(rawPage) ? rawPage : "search",
    videoId: params.get("video") || "",
    seekMs: Math.max(0, Number(params.get("t") || 0) || 0),
  };
}

export const App: React.FC = () => {
  const initial = useMemo(() => readUrlState(), []);
  const [page, setPage] = useState<PageId>(initial.page);
  const [videos, setVideos] = useState<VideoSummary[]>([]);
  const [videosError, setVideosError] = useState("");
  const [selectedVideoId, setSelectedVideoId] = useState(initial.videoId);
  const [seekState, setSeekState] = useState<{ ms: number; nonce: number }>({
    ms: initial.seekMs,
    nonce: 1,
  });
  const [editorRange, setEditorRange] = useState<{ videoId: string; startMs: number; endMs: number } | null>(null);
  const [toast, setToast] = useState<{ text: string; tone: "info" | "success" | "error" } | null>(null);
  const [theme, setTheme] = useState<"system" | "light" | "dark">("system");

  const syncUrl = useCallback((nextPage: PageId, nextVideoId: string, nextSeekMs: number) => {
    const params = new URLSearchParams();
    params.set("page", nextPage);
    if (nextVideoId) params.set("video", nextVideoId);
    if (nextSeekMs > 0) params.set("t", String(nextSeekMs));
    const target = `?${params.toString()}`;
    if (window.location.search !== target) {
      window.history.pushState(null, "", target);
    }
  }, []);

  useEffect(() => {
    const onPop = () => {
      const s = readUrlState();
      setPage(s.page);
      setSelectedVideoId(s.videoId);
      setSeekState((prev) => ({ ms: s.seekMs, nonce: prev.nonce + 1 }));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const refreshVideos = useCallback(async () => {
    try {
      setVideosError("");
      const list = await api.listVideos();
      setVideos(list);
      setSelectedVideoId((cur) => {
        if (cur && list.some((v) => v.id === cur)) return cur;
        return list[0]?.id || "";
      });
    } catch (err) {
      setVideosError(err instanceof Error ? err.message : "Failed to load media library");
    }
  }, []);

  useEffect(() => {
    void refreshVideos();
  }, [refreshVideos]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
  }, [theme]);

  const notify = useCallback((text: string, tone: "info" | "success" | "error" = "info") => {
    setToast({ text, tone });
    if (tone !== "error") {
      setTimeout(() => {
        setToast((cur) => (cur?.text === text ? null : cur));
      }, 3600);
    }
  }, []);

  const navigate = (nextPage: PageId) => {
    setPage(nextPage);
    syncUrl(nextPage, selectedVideoId, seekState.ms);
  };

  const openClip = (videoId: string, startMs: number) => {
    setSelectedVideoId(videoId);
    setSeekState((prev) => ({ ms: startMs, nonce: prev.nonce + 1 }));
    setPage("player");
    syncUrl("player", videoId, startMs);
  };

  const openEditorForClip = (videoId: string, startMs: number) => {
    const vid = videos.find((v) => v.id === videoId);
    const maxMs = vid?.duration_ms || startMs + 10_000;
    const endMs = Math.min(maxMs, startMs + 10_000);
    setEditorRange({ videoId, startMs, endMs: Math.max(startMs + 1000, endMs) });
    setSelectedVideoId(videoId);
    setPage("editor");
    syncUrl("editor", videoId, startMs);
  };

  const videoTitleById = useMemo(
    () => Object.fromEntries(videos.map((v) => [v.id, v.title])),
    [videos]
  );

  return (
    <div className="app-shell">
      <nav className="nav-rail" aria-label="Main navigation">
        <div className="nav-brand">AI-Media-Indexer</div>
        {NAV_GROUPS.map((group) => (
          <div key={group.label}>
            <div className="nav-group-label">{group.label}</div>
            <div className="nav-links">
              {group.items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="nav-btn"
                  aria-current={page === item.id ? "page" : undefined}
                  onClick={() => navigate(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <main className="main-pane">
        {videosError && (
          <div role="alert" className="alert-banner alert-error" style={{ marginBottom: "1rem" }}>
            <span>Could not reach API server: {videosError}</span>
            <button type="button" className="btn" onClick={() => void refreshVideos()}>
              Retry
            </button>
          </div>
        )}

        {page === "search" && (
          <SearchPage videoTitleById={videoTitleById} onOpenClip={openClip} onNotify={notify} />
        )}
        {page === "player" && (
          <PlayerReviewPage
            videos={videos}
            selectedVideoId={selectedVideoId}
            seekRequest={seekState}
            onSelectVideo={(id) => {
              setSelectedVideoId(id);
              setSeekState((prev) => ({ ms: 0, nonce: prev.nonce + 1 }));
              syncUrl("player", id, 0);
            }}
            onSendToEditor={openEditorForClip}
            onNotify={notify}
          />
        )}
        {page === "ask" && (
          <AskPage videoTitleById={videoTitleById} onOpenClip={openClip} onNotify={notify} />
        )}
        {page === "ingest" && (
          <IngestPage videos={videos} onRefresh={refreshVideos} onOpenClip={openClip} onNotify={notify} />
        )}
        {page === "entities" && <EntitiesPage onOpenClip={openClip} onNotify={notify} />}
        {page === "library" && <LibraryGraphPage videos={videos} onOpenClip={openClip} />}
        {page === "editor" && (
          <EditorPage
            videos={videos}
            initialClip={editorRange}
            onNotify={notify}
          />
        )}
        {page === "settings" && <SettingsPage theme={theme} onChangeTheme={setTheme} onNotify={notify} />}
      </main>

      {toast && (
        <div
          role={toast.tone === "error" ? "alert" : "status"}
          aria-live={toast.tone === "error" ? "assertive" : "polite"}
          className={`alert-banner ${toast.tone === "error" ? "alert-error" : ""}`}
          style={{
            position: "fixed",
            bottom: 16,
            right: 16,
            zIndex: 50,
            maxWidth: 420,
          }}
        >
          <span>{toast.text}</span>
          <button type="button" className="btn" style={{ padding: "0.2rem 0.5rem" }} onClick={() => setToast(null)}>
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
};
