import { RecordingAccess } from "../features/library/RecordingShelf";
import { ViewHistory } from "./ViewHistory";
import { log } from "../telemetry";
import { lazy, Suspense, useEffect, useRef, useMemo, useState } from "react";
import { OpenTrackSearch } from "../features/search/TrackIdentity";
import {
  Navigate,
  Routes,
  Route,
  useLocation,
  useNavigate,
  useNavigationType,
} from "react-router-dom";
import {
  client,
  type Library as LibraryInfo,
  type Session,
} from "../api/client";
import { Home } from "../features/library/Home";
import type { SearchState } from "../features/search/SearchPage";
import type { GraphContext } from "../features/graph/Explorer";
import { RecordingTool } from "../features/tools/RecordingTool";
import type { Turn } from "../features/tools/Ask";

const ImportWizard = lazy(() =>
  import("../features/ingest/ImportWizard").then((m) => ({
    default: m.ImportWizard,
  })),
);
const Queue = lazy(() =>
  import("../features/jobs/Queue").then((m) => ({ default: m.Queue })),
);
const Permissions = lazy(() =>
  import("../features/privacy/Permissions").then((m) => ({
    default: m.Permissions,
  })),
);
const Ask = lazy(() =>
  import("../features/tools/Ask").then((m) => ({ default: m.Ask })),
);
const Settings = lazy(() =>
  import("../features/tools/Settings").then((m) => ({ default: m.Settings })),
);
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
  recheck,
  checking,
}: {
  checking: boolean;
  library: LibraryInfo;
  session: Session;
  invalidate: () => void;
  recheck: () => void;
}) {
  const changeKey = "library-deleted/" + library.id;
  function removed() {
    try {
      localStorage.setItem(changeKey, crypto.randomUUID());
    } catch {
      // Cross-tab notification is optional. Always clear this tab after deletion.
    }
    invalidate();
  }
  const [snapshot, refreshSnapshot] = useState(0);
  const [recordingVersion, refreshRecordings] = useState(0);
  // Scope derived data to the published index without replacing the player,
  // search session, upload form or event stream on each publication.
  const { graph, conversation } = useMemo(
    () => ({
      graph: { current: null as GraphContext | null },
      conversation: { current: [] as Turn[] },
    }),
    [library.generation],
  );
  const search = useRef<SearchState | null>(null);
  const navigate = useNavigate();
  const navigation = useNavigationType();
  const [controller] = useState(() => new AbortController());
  const prefix = "/libraries/" + library.id;
  const root = "/l/" + library.id;
  const { pathname } = useLocation();
  // Dashboard and Search can transition directly within this access scope.
  // Other screens reuse controls such as List view. Hide those while loading.
  const boundary = pathname === root + "/search" ? root : pathname;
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
    // Coalesce replayed completions, failures and pauses. Only the recording
    // lists need new rows. Keep selected files, filters and search mounted.
    let pendingRefresh: number | undefined;
    events.addEventListener("job.progress", () => {
      if (controller.signal.aborted || pendingRefresh !== undefined) return;
      pendingRefresh = window.setTimeout(() => {
        pendingRefresh = undefined;
        refreshRecordings((version) => version + 1);
      }, 500);
    });
    events.onopen = () => log("DEBUG", "stream.open");
    events.onerror = () => {
      if (!controller.signal.aborted && document.visibilityState === "visible")
        log("WARNING", "stream.interrupted");
    };
    events.addEventListener("snapshot.required", () => {
      if (controller.signal.aborted) return;
      // The stream has already advanced its cursor. Refresh live lists in
      // place while checking the session, without reconnecting or navigating.
      recheck();
      refreshSnapshot((version) => version + 1);
    });
    events.addEventListener("policy.changed", (message) => {
      log("INFO", "policy.changed");
      if (
        !controller.signal.aborted &&
        JSON.parse(message.data).epoch !== library.epoch
      ) {
        events.close();
        invalidate();
      }
    });
    return () => {
      clearTimeout(pendingRefresh);
      window.removeEventListener("storage", changed);
      events.close();
      controller.abort();
    };
  }, [controller, prefix, invalidate, recheck, library.epoch, changeKey]);
  const routes = (
    <ViewHistory checking={checking}>
      <div className="work-pane" data-navigation={navigation}>
        <Routes>
          <Route
            path="/l/:id"
            element={
              library.actions.includes("read") ? (
                <Home
                  api={api}
                  snapshot={snapshot + recordingVersion}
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
                    snapshot={snapshot + recordingVersion}
                    canRead={library.actions.includes("read")}
                    reviewer={library.actions.includes("review")}
                    user={session.principal_id}
                  />
                }
              />
              <Route
                path="/l/:id/jobs/:job?"
                element={<Queue api={api} root={root} snapshot={snapshot} />}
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
                element={
                  <Settings
                    api={api}
                    root={root}
                    library={library}
                    saveLibrary={async (name, create) => {
                      const edit = client("", controller.signal, session.csrf);
                      await edit(create ? "/libraries" : prefix, {
                        method: create ? "POST" : "PATCH",
                        body: JSON.stringify({ name }),
                      });
                      recheck();
                    }}
                  />
                }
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
      </div>
    </ViewHistory>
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
        navigate(root + "/search", { state: { fresh: true, findTrack: true } });
      }}
    >
      <RecordingAccess.Provider
        value={{
          generation: library.generation,
          read: library.actions.includes("read"),
          review: library.actions.includes("review"),
          jobs: library.actions.includes("import"),
        }}
      >
        <Suspense
          key={boundary}
          fallback={<p role="status">Loading workspace…</p>}
        >
          {routes}
        </Suspense>
      </RecordingAccess.Provider>
    </OpenTrackSearch.Provider>
  );
}
