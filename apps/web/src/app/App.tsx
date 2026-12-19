import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, matchPath } from "react-router-dom";
import { ArrowRight, Library, Search, UploadCloud } from "lucide-react";
import { Frame } from "./Frame";
import { Intro } from "./Intro";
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
  const visible = session?.memberships.filter((r) =>
    r.title.toLowerCase().includes(filter.toLowerCase()),
  );
  return (
    <Frame
      library={library}
      signOut={session ? () => authorize("logout") : undefined}
    >
      {error && (
        <p role="alert" className="row connection">
          {error} <button onClick={() => authorize("refresh")}>Retry</button>
        </p>
      )}
      {busy ? (
        <p role="status">Checking session…</p>
      ) : !session ? (
        mode === "fixture" ? (
          <Intro
            role={role}
            choose={setRole}
            enter={() => authorize("login")}
          />
        ) : mode === "oidc" ? (
          <section className="signin panel">
            <h1>Open your workspace</h1>
            <a className="primary" href="/api/v1/auth/login">
              Sign in with your organization
            </a>
          </section>
        ) : null
      ) : !id ? (
        <section className="chooser">
          <div className="row">
            <h1>Libraries</h1>
            <label className="filter end">
              <Search size={17} />
              <input
                type="search"
                aria-label="Filter libraries"
                placeholder="Filter libraries"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </label>
          </div>
          <p>Choose a library to open its dashboard.</p>
          <div className="collections">
            {visible?.map((r) => (
              <article className="library-choice panel" key={r.id}>
                <Link className="collection" to={"/l/" + r.id}>
                  <Library className="collection-icon" size={22} />
                  <div>
                    <h2 dir="auto">{r.title}</h2>
                    <small>{r.role}</small>
                  </div>
                  <ArrowRight className="end" size={18} />
                </Link>
                {r.actions.includes("import") && (
                  <Link className="quick-ingest" to={"/l/" + r.id + "/import"}>
                    <UploadCloud size={17} />
                    Ingest media
                  </Link>
                )}
              </article>
            ))}
          </div>
          {!session.memberships.length ? (
            <p>No library memberships</p>
          ) : (
            !visible?.length && (
              <div className="row">
                <p>No matching libraries</p>
                <button onClick={() => setFilter("")}>Clear filter</button>
              </div>
            )
          )}
        </section>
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
    </Frame>
  );
}
