import { useEffect, useRef, useMemo, useState } from "react";
import {
  Library,
  Search,
  Workflow,
  ShieldCheck,
  ListChecks,
  Plus,
} from "lucide-react";
import "./workspace.css";
import { NavLink, Routes, Route } from "react-router-dom";
import {
  client,
  type Library as LibraryInfo,
  type Session,
} from "../api/client";
import { Home } from "../features/library/Home";
import { ImportWizard } from "../features/ingest/ImportWizard";
import { SearchPage, type SearchState } from "../features/search/SearchPage";
import { ReviewPage } from "../features/review/ReviewPage";
import { Queue } from "../features/jobs/Queue";
import { Explorer } from "../features/graph/Explorer";
import { Permissions } from "../features/privacy/Permissions";

export function Workspace({
  library,
  session,
  invalidate,
}: {
  library: LibraryInfo;
  session: Session;
  invalidate: () => void;
}) {
  const search = useRef<SearchState | null>(null);
  const [controller] = useState(() => new AbortController());
  const prefix = "/libraries/" + library.id;
  const root = "/l/" + library.id;
  const api = useMemo(
    () => client(prefix, controller.signal, session.csrf),
    [controller, prefix, session.csrf],
  );
  useEffect(() => {
    const events = new EventSource("/api/v1" + prefix + "/events");
    events.addEventListener("policy.changed", (message) => {
      if (JSON.parse(message.data).epoch !== library.epoch) invalidate();
    });
    return () => {
      events.close();
      controller.abort();
    };
  }, [controller, prefix]);
  return (
    <div className="workspace">
      <nav aria-label="Library navigation">
        <strong>Explore</strong>
        <NavLink end to={root}>
          <Library size={17} />
          {library.title}
        </NavLink>
        {library.actions.includes("read") && (
          <>
            <NavLink to={root + "/search"}>
              <Search size={17} />
              Search
            </NavLink>
            <NavLink to={root + "/graph"}>
              <Workflow size={17} />
              Graph
            </NavLink>
            <strong>Manage</strong>
            <NavLink to={root + "/privacy"}>
              <ShieldCheck size={17} />
              Privacy
            </NavLink>
          </>
        )}
        {library.actions.includes("import") && (
          <>
            <NavLink to={root + "/jobs"}>
              <ListChecks size={17} />
              Jobs
            </NavLink>
            <NavLink className="add-source" to={root + "/import"}>
              <Plus size={17} />
              Import
            </NavLink>
          </>
        )}
        <span>
          {session.profile} · {library.role}
        </span>
      </nav>
      <div className="work-pane">
        <Routes>
          <Route
            path="/l/:id"
            element={
              library.actions.includes("read") ? (
                <Home
                  api={api}
                  root={root}
                  canImport={library.actions.includes("import")}
                />
              ) : (
                <p>Choose an available action.</p>
              )
            }
          />
          {library.actions.includes("import") && (
            <>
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
                path="/l/:id/search"
                element={<SearchPage api={api} root={root} memory={search} />}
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
                element={<Explorer api={api} root={root} />}
              />
              <Route
                path="/l/:id/privacy"
                element={<Permissions api={api} invalidate={invalidate} />}
              />
            </>
          )}
          <Route
            path="*"
            element={<p>This feature is unavailable in this profile.</p>}
          />
        </Routes>
      </div>
    </div>
  );
}
