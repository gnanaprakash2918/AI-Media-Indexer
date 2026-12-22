import { RecordingAccess } from "../features/library/RecordingShelf";
import { ViewHistory } from "./ViewHistory";
import { log } from "../telemetry";
import { lazy, Suspense, useEffect, useRef, useMemo, useState } from "react";
import { OpenTrackSearch } from "../features/search/TrackIdentity";
import { Navigate, Routes, Route, useNavigate } from "react-router-dom";
import {
  client,
  type Library as LibraryInfo,
  type Session,
} from "../api/client";
import { Home } from "../features/library/Home";
import { ImportWizard } from "../features/ingest/ImportWizard";
import type { SearchState } from "../features/search/SearchPage";
import { Queue } from "../features/jobs/Queue";
import type { GraphContext } from "../features/graph/Explorer";
import { Permissions } from "../features/privacy/Permissions";
import { RecordingTool } from "../features/tools/RecordingTool";
import { Ask, type Turn } from "../features/tools/Ask";
import { Settings } from "../features/tools/Settings";

const SearchPage = lazy(() =>
  import("../features/search/SearchPage").then((module) => ({
    default: module.SearchPage,
  })),
);
const ReviewPage = lazy(() =>
  import("../features/review/ReviewPage").then((module) => ({
    default: module.ReviewPage,
  })),
);
const TrackingPage = lazy(() =>
  import("../features/review/TrackingPage").then((module) => ({
    default: module.TrackingPage,
  })),
);
const Tracks = lazy(() =>
  import("../features/search/Tracks").then((module) => ({
    default: module.Tracks,
  })),
);
const ArtifactPage = lazy(() =>
  import("../features/library/ArtifactPage").then((m) => ({
    default: m.ArtifactPage,
  })),
);
const Explorer = lazy(() =>
  import("../features/graph/Explorer").then((module) => ({
    default: module.Explorer,
  })),
);

export function Workspace({
  library,
  session,
  invalidate,
  checking,
}: {
  checking: boolean;
  library: LibraryInfo;
  session: Session;
  invalidate: () => void;
}) {
  const changeKey = "library-deleted/" + library.id;
  function removed() {
    localStorage.setItem(changeKey, crypto.randomUUID());
    invalidate();
  }
  const graph = useRef<GraphContext | null>(null);
  const conversation = useRef<Turn[]>([]);
  const search = useRef<SearchState | null>(null);
  const navigate = useNavigate();
  const [controller] = useState(() => new AbortController());
  const prefix = "/libraries/" + library.id;
  const root = "/l/" + library.id;
  const api = useMemo(
    () => client(prefix, controller.signal, session.csrf),
    [controller, prefix, session.csrf],
  );
  useEffect(() => {
    const changed = (e: StorageEvent) => {
      if (e.key === changeKey) invalidate();
    };
    window.addEventListener("storage", changed);
    const events = new EventSource("/api/v1" + prefix + "/events");
    events.onopen = () => log("DEBUG", "stream.open");
    events.onerror = () => {
      if (!controller.signal.aborted && document.visibilityState === "visible")
        log("WARNING", "stream.interrupted");
    };
    const revalidate = () => {
      if (controller.signal.aborted) return;
      events.close();
      invalidate();
    };
    events.addEventListener("snapshot.required", revalidate);
    events.addEventListener("policy.changed", (message) => {
      log("INFO", "policy.changed");
      if (JSON.parse(message.data).epoch !== library.epoch) revalidate();
    });
    return () => {
      window.removeEventListener("storage", changed);
      events.close();
      controller.abort();
    };
  }, [controller, prefix, invalidate, library.epoch, changeKey]);
  const routes = (
    <div className="work-pane">
      <Suspense fallback={<p role="status">Loading workspace…</p>}>
        <Routes>
          <Route
            path="/l/:id"
            element={
              library.actions.includes("read") ? (
                <Home
                  api={api}
                  root={root}
                  canImport={library.actions.includes("import")}
                  onDelete={
                    library.actions.includes("review") ? removed : undefined
                  }
                />
              ) : (
                <p>Choose an available action.</p>
              )
            }
          />
          {library.actions.includes("import") && (
            <>
              <Route
                path="/l/:id/ingest"
                element={<Navigate replace to={root + "/import"} />}
              />
              <Route
                path="/l/:id/import"
                element={
                  <ImportWizard
                    api={api}
                    root={root}
                    reviewer={library.actions.includes("review")}
                    user={session.principal_id}
                  />
                }
              />
              <Route
                path="/l/:id/jobs/:job?"
                element={<Queue api={api} root={root} />}
              />
            </>
          )}
          {library.actions.includes("read") && (
            <>
              <Route
                path="/l/:id/agent"
                element={<Ask api={api} root={root} memory={conversation} />}
              />
              <Route
                path="/l/:id/settings"
                element={<Settings api={api} root={root} />}
              />
              {library.actions.includes("review") && (
                <Route
                  path="/l/:id/tracking"
                  element={
                    <RecordingTool
                      api={api}
                      root={root}
                      title="Tracking & masks"
                    >
                      {(v) => (
                        <TrackingPage
                          key={v.id}
                          api={api}
                          root={root}
                          video={v}
                        />
                      )}
                    </RecordingTool>
                  }
                />
              )}
              <Route
                path="/l/:id/player"
                element={
                  <RecordingTool
                    api={api}
                    root={root}
                    title="Player & transcript"
                  >
                    {(v) => (
                      <ReviewPage
                        api={api}
                        root={root}
                        prefix={prefix}
                        editable={library.actions.includes("edit")}
                        epoch={library.epoch}
                        recording={v.id}
                      />
                    )}
                  </RecordingTool>
                }
              />
              {library.actions.includes("review") && (
                <Route
                  path="/l/:id/people"
                  element={<Tracks api={api} root={root} />}
                />
              )}
              <Route
                path="/l/:id/search"
                element={
                  <SearchPage
                    api={api}
                    root={root}
                    memory={search}
                    prepareAsk={(question, video, transcript) => {
                      conversation.current = [
                        {
                          question,
                          video_id: video || undefined,
                          scope: transcript ? "transcript" : "all",
                        } satisfies Turn,
                        ...conversation.current,
                      ].slice(0, 6);
                    }}
                  />
                }
              />
              <Route
                path="/l/:id/video/:video/artifacts/:kind"
                element={<ArtifactPage api={api} root={root} />}
              />
              <Route
                path="/l/:id/video/:video/review"
                element={
                  <ReviewPage
                    api={api}
                    root={root}
                    prefix={prefix}
                    editable={library.actions.includes("edit")}
                    epoch={library.epoch}
                  />
                }
              />
              <Route
                path="/l/:id/graph"
                element={<Explorer api={api} root={root} memory={graph} />}
              />
              <Route
                path="/l/:id/privacy"
                element={
                  <Permissions
                    api={api}
                    reviewer={library.actions.includes("review")}
                    invalidate={invalidate}
                  />
                }
              />
            </>
          )}
          <Route
            path="*"
            element={<p>This feature is unavailable in this profile.</p>}
          />
        </Routes>
      </Suspense>
    </div>
  );
  return (
    <OpenTrackSearch.Provider
      value={(query, video) => {
        search.current = {
          query,
          video_id: video,
          mode: "fast",
          language: "",
        };
        navigate(root + "/search", { state: { fresh: true } });
      }}
    >
      <RecordingAccess.Provider
        value={{
          read: library.actions.includes("read"),
          review: library.actions.includes("review"),
          jobs: library.actions.includes("import"),
        }}
      >
        <ViewHistory checking={checking}>{routes}</ViewHistory>
      </RecordingAccess.Provider>
    </OpenTrackSearch.Provider>
  );
}
