import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, matchPath } from "react-router-dom";
import {
  ArrowRight,
  Library,
  LogOut,
  ChevronRight,
  Clapperboard,
} from "lucide-react";
import { Health } from "../Health";
import { client, post, RequestError, type Session } from "../api/client";
import { Workspace } from "./Workspace";

export function App() {
  const [session, setSession] = useState<Session | null>();
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [mode, setMode] = useState<"fixture" | "oidc">();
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
        if (action === "refresh") {
          const config = await api<{ mode: "fixture" | "oidc" }>(
            "/auth/config",
          );
          if (next.signal.aborted) return;
          setMode(config.mode);
        }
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
          <img width="30" height="30" src="/indexer.svg" alt="" />
          Media Indexer
        </Link>
        {library && (
          <Link className="crumb" to="/">
            <ChevronRight size={16} /> Libraries
          </Link>
        )}
        <div className="row end">
          <Health key={error ? "offline" : "connected"} />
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
          mode === "fixture" ? (
            <section className="welcome panel">
              <figure>
                <img
                  src="/platform.svg"
                  alt="Illustration of a traveler at platform four with an orange suitcase"
                />
                <figcaption>
                  <Clapperboard size={16} /> Platform 04{" "}
                  <span className="end">Sample illustration</span>
                </figcaption>
              </figure>
              <div className="signin">
                <h1>Open your workspace</h1>
                <p>
                  Search timed subtitles and review the matching frames. This
                  local studio uses synthetic recordings.
                </p>
                <label>
                  Fixture role
                  <select
                    value={role}
                    onChange={(e) => setRole(e.target.value)}
                  >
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
              </div>
            </section>
          ) : mode === "oidc" ? (
            <section className="signin panel">
              <h1>Open your workspace</h1>
              <a className="primary" href="/api/v1/auth/login">
                Sign in with your organization
              </a>
            </section>
          ) : null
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
            <div className="collections">
              {session.memberships
                .filter((r) =>
                  r.title.toLowerCase().includes(filter.toLowerCase()),
                )
                .map((r) => (
                  <Link key={r.id} className="collection" to={"/l/" + r.id}>
                    <Library className="accent" size={22} />
                    <h2>{r.title}</h2>
                    <small>{r.role}</small>
                    <ArrowRight size={18} />
                  </Link>
                ))}
            </div>
            {!session.memberships.length ? (
              <p>No library memberships</p>
            ) : (
              !session.memberships.some((r) =>
                r.title.toLowerCase().includes(filter.toLowerCase()),
              ) && (
                <div className="row">
                  <p>No matching libraries</p>
                  <button onClick={() => setFilter("")}>Clear filter</button>
                </div>
              )
            )}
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
