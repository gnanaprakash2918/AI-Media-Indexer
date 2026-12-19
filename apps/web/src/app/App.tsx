import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, matchPath } from "react-router-dom";
import { ArrowRight, Layers, LogOut } from "lucide-react";
import { Health } from "../Health";
import { client, post, RequestError, type Session } from "../api/client";
import { Workspace } from "./Workspace";

export function App() {
  const [session, setSession] = useState<Session | null>();
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [role, setRole] = useState("reviewer");
  const [busy, setBusy] = useState(false);
  const request = useRef(new AbortController());
  const navigate = useNavigate();
  const path = useLocation().pathname;
  const id = matchPath("/l/:id/*", path)?.params.id;
  const library = session?.memberships.find((row) => row.id === id);
  const authorize = useCallback(
    async (action: "login" | "logout" | "refresh") => {
      request.current.abort();
      const next = (request.current = new AbortController());
      setSession(undefined);
      setBusy(true);
      setFilter("");
      setError("");
      const api = client("", next.signal, session?.csrf);
      try {
        if (action === "logout") {
          await api("/session/logout", post({}));
          setSession(null);
          navigate("/", { replace: true });
        } else {
          const result = await (action === "login"
            ? api<Session>("/fixture/session", post({ alias: role }))
            : api<Session>("/session"));
          if (!next.signal.aborted) setSession(result);
        }
      } catch (e) {
        if (!next.signal.aborted) {
          setSession(null);
          if (!(e instanceof RequestError && e.status === 401))
            setError("Unable to connect. Check the API and retry.");
        }
      } finally {
        if (!next.signal.aborted) setBusy(false);
      }
    },
    [session?.csrf, role, navigate],
  );
  const refresh = useRef(authorize);
  refresh.current = authorize;
  useEffect(() => {
    const reload = () => void refresh.current("refresh");
    reload();
    const restore = (e: PageTransitionEvent) => {
      if (e.persisted) reload();
    };
    window.addEventListener("pageshow", restore);
    window.addEventListener("online", reload);
    window.addEventListener("offline", reload);
    window.addEventListener("popstate", reload);
    return () => {
      request.current.abort();
      window.removeEventListener("pageshow", restore);
      window.removeEventListener("online", reload);
      window.removeEventListener("offline", reload);
      window.removeEventListener("popstate", reload);
    };
  }, []);
  return (
    <>
      <header>
        <Link to="/" className="brand">
          <svg
            width="26"
            height="26"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.5"
          >
            <path d="M2 8V3h5m10 0h5v5m0 8v5h-5M7 21H2v-5M8 7v10l9-5z" />
          </svg>
          Media Indexer
        </Link>
        {library && <Link to="/">Libraries</Link>}
        <div className="row end">
          <Health />
          {session && (
            <button onClick={() => authorize("logout")} aria-label="Sign out">
              <LogOut size={16} />
              Sign out
            </button>
          )}
        </div>
      </header>
      <main className="shell">
        {error && (
          <p role="alert">
            {error} <button onClick={() => authorize("refresh")}>Retry</button>
          </p>
        )}
        {busy ? (
          <p role="status">Checking session…</p>
        ) : !session ? (
          <section className="signin panel">
            <Layers size={32} className="accent" />
            <h1>Open your workspace</h1>
            <p>Use a local fixture account to review synthetic recordings.</p>
            <label>
              Fixture role
              <select value={role} onChange={(e) => setRole(e.target.value)}>
                {["reviewer", "viewer", "operator", "administrator"].map(
                  (r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ),
                )}
              </select>
            </label>
            <button className="primary" onClick={() => authorize("login")}>
              Enter studio <ArrowRight size={18} />
            </button>
            <a href="/api/v1/auth/login">Sign in with your organization</a>
          </section>
        ) : !id ? (
          <>
            <div className="row">
              <h1>Libraries</h1>
              <input
                className="end"
                type="search"
                aria-label="Filter libraries"
                placeholder="Filter libraries"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </div>
            <p>
              {session.memberships.length} accessible · {session.profile}
            </p>
            <div className="cards">
              {session.memberships
                .filter((r) =>
                  r.title.toLowerCase().includes(filter.toLowerCase()),
                )
                .map((r) => (
                  <Link key={r.id} className="panel card" to={"/l/" + r.id}>
                    <Layers className="accent" />
                    <h2>{r.title}</h2>
                    <small>
                      {r.role} · {r.actions.join(" · ")}
                    </small>
                  </Link>
                ))}
            </div>
            {!session.memberships.length && <p>No library memberships</p>}
          </>
        ) : library ? (
          <Workspace
            key={[
              session.principal_id,
              id,
              library.epoch,
              library.generation,
            ].join(":")}
            library={library}
            session={session}
            invalidate={() => refresh.current("refresh")}
          />
        ) : (
          <p>This item is unavailable</p>
        )}
      </main>
    </>
  );
}
