import { log } from "../telemetry";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  Link,
  Navigate,
  matchPath,
  useLocation,
  useNavigationType,
} from "react-router-dom";
import { Frame } from "./Frame";
import { StudioScene } from "./StudioScene";
import { client, post, RequestError, type Session } from "../api/client";
import { Workspace } from "./Workspace";
import { HistoryScope } from "./ViewHistory";

type Mode = "local" | "fixture" | "oidc";
export function App() {
  const [session, setSession] = useState<Session | null>();
  const [mode, setMode] = useState<Mode>();
  const [error, setError] = useState(false);
  const [checking, check] = useState(false);
  const request = useRef<AbortController | null>(null);
  const location = useLocation();
  const id = matchPath("/l/:id/*", location.pathname)?.params.id;
  useEffect(() => {
    const area = location.pathname.split("/")[3] || "dashboard";
    log("INFO", "web.view", { path: "/" + area });
  }, [location.pathname]);
  const library = session?.memberships.find((r) => r.id === id);
  const defaultLibrary =
    session?.memberships.find((r) => r.title === "Studio") ??
    session?.memberships[0];
  const refreshSession = useCallback(async (retain: boolean, hide = false) => {
    request.current?.abort();
    const controller = (request.current = new AbortController());
    // Keep the current view during same-page checks. The history scope
    // is replaced on access changes and discarded on verification failure.
    check(hide);
    if (!retain) setSession(undefined);
    setError(false);
    const api = client("", controller.signal);
    try {
      // Both reads are independent. Only a confirmed local mode and a
      // missing session can trigger a write.
      const [config, existing] = await Promise.all([
        api<{ mode: Mode }>("/auth/config"),
        api<Session>("/session").catch((error) => {
          if (error instanceof RequestError && error.status === 401)
            return null;
          throw error;
        }),
      ]);
      if (controller.signal.aborted) return;
      setMode(config.mode);
      let result = existing;
      if (!result) {
        if (config.mode === "local")
          result = await api<Session>("/local/session", { method: "POST" });
        else if (config.mode !== "oidc") throw new RequestError(401);
      }
      // Never mount an expired response or retry it in a tight loop.
      if (result && !(Date.parse(result.expires_at) > Date.now()))
        throw new RequestError(401);
      if (!controller.signal.aborted) setSession(result);
    } catch {
      if (!controller.signal.aborted) {
        setSession(undefined);
        setError(true);
      }
    } finally {
      if (request.current === controller) {
        request.current = null;
        check(false);
      }
    }
  }, []);
  const refresh = useCallback(() => refreshSession(false), [refreshSession]);
  useEffect(() => {
    if (!session) return;
    // The event stream may be disconnected and background timers can stall.
    const deadline = Date.parse(session.expires_at);
    let timer: number;
    function checkExpiry() {
      clearTimeout(timer);
      const remaining = deadline - Date.now();
      if (remaining <= 0) void refresh();
      else
        timer = window.setTimeout(checkExpiry, Math.min(remaining, 2147483647));
    }
    checkExpiry();
    document.addEventListener("visibilitychange", checkExpiry);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", checkExpiry);
    };
  }, [session, refresh]);
  const recheck = useCallback(() => {
    // A stream update must never cancel or uncover a pending history check.
    if (!request.current) void refreshSession(true);
  }, [refreshSession]);
  const navigation = useNavigationType();
  const prior = useRef(location);
  const from = prior.current;
  const returning = navigation === "POP" && from.key !== location.key;
  const preview =
    !!(location.state?.preview || from.state?.preview) &&
    from.pathname === location.pathname &&
    from.search === location.search;
  useLayoutEffect(() => {
    prior.current = location;
    if (returning) {
      const local =
        !!id && matchPath("/l/:id/*", from.pathname)?.params.id === id;
      void refreshSession(local, local && !preview);
    }
  }, [location, from, returning, preview, id, refreshSession]);
  useEffect(() => {
    const restore = (e: PageTransitionEvent) => {
      if (e.persisted) void refresh();
    };
    void refresh();
    window.addEventListener("pageshow", restore);
    window.addEventListener("online", refresh);
    window.addEventListener("offline", refresh);
    return () => {
      request.current?.abort();
      window.removeEventListener("pageshow", restore);
      window.removeEventListener("online", refresh);
      window.removeEventListener("offline", refresh);
    };
  }, [refresh]);
  async function logout() {
    if (!session || mode !== "oidc") return;
    request.current?.abort();
    const controller = (request.current = new AbortController());
    setSession(undefined);
    try {
      await client(
        "",
        controller.signal,
        session.csrf,
      )("/session/logout", post({}));
      if (!controller.signal.aborted) setSession(null);
    } catch {
      if (!controller.signal.aborted) setError(true);
    }
  }
  if (!id && defaultLibrary) {
    const path = location.pathname.replace(/\/$/, "");
    return (
      <Navigate
        replace
        to={"/l/" + defaultLibrary.id + path + location.search + location.hash}
      />
    );
  }
  return (
    <Frame
      library={library}
      libraries={session?.memberships}
      signOut={mode === "oidc" && session ? logout : undefined}
    >
      {error || session === null ? (
        <section className="signin panel">
          <StudioScene />
          {error ? (
            <>
              <h1>
                <span role="alert">Unable to connect to Media Indexer.</span>
              </h1>
              <button className="primary" onClick={refresh}>
                Retry
              </button>
            </>
          ) : (
            <>
              <h1>Open your workspace</h1>
              <a className="primary" href="/api/v1/auth/login">
                Sign in with your organization
              </a>
            </>
          )}
        </section>
      ) : session === undefined ? (
        <p role="status">Opening workspace…</p>
      ) : !defaultLibrary ? (
        <p>No library memberships</p>
      ) : library ? (
        <HistoryScope
          key={[
            session.principal_id,
            session.expires_at,
            library.id,
            library.epoch,
            library.role,
            ...library.actions,
          ].join(":")}
        >
          <Workspace
            checking={checking || (returning && !preview)}
            session={session}
            library={library}
            invalidate={refresh}
            recheck={recheck}
          />
        </HistoryScope>
      ) : (
        <div className="row">
          <p>This library is unavailable.</p>
          <Link className="primary" to="/">
            Open my library
          </Link>
        </div>
      )}
    </Frame>
  );
}
