import { CaptionButton } from "../features/review/Captions";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  GalleryVerticalEnd,
  LayoutDashboard,
  MessagesSquare,
  MonitorPlay,
  Settings2,
  ListChecks,
  LogOut,
  Menu,
  Moon,
  PanelLeft,
  Search,
  ShieldCheck,
  Sun,
  UploadCloud,
  Workflow,
  ScanFace,
  ScanLine,
  X,
} from "lucide-react";
import { Health } from "../Health";
import type { Library } from "../api/client";
import "./workspace.css";

function Brand() {
  return (
    <Link to="/" className="brand" aria-label="AI Media Indexer">
      <svg
        className="brand-mark"
        width="27"
        height="27"
        viewBox="0 0 32 32"
        aria-hidden="true"
      >
        <rect width="32" height="32" rx="9" fill="#939aff" />
        <path
          className="mark-frame"
          d="M6 11V6h5m10 0h5v5m0 10v5h-5M11 26H6v-5"
          fill="none"
          stroke="#0d1028"
          strokeWidth="2.25"
          strokeLinejoin="round"
        />
        <path d="M12 9.5v13L23 16z" fill="#0d1028" />
        <path
          className="mark-beam"
          d="M16 4v24"
          stroke="white"
          strokeWidth="2"
        />
      </svg>
      <span>AI Media Indexer</span>
    </Link>
  );
}

function Appearance() {
  const [light, setLight] = useState(
    () => document.documentElement.dataset.theme === "light",
  );
  const name = light ? "Switch to dark mode" : "Switch to light mode";
  return (
    <button
      className="icon-button"
      title={name}
      aria-label={name}
      onClick={() => {
        const theme = light ? "dark" : "light";
        document.documentElement.dataset.theme = theme;
        document
          .querySelector('meta[name="theme-color"]')
          ?.setAttribute("content", light ? "#090a0e" : "#f7f8fc");
        setLight(!light);
        try {
          localStorage.setItem("indexer-theme", theme);
        } catch {
          /* Private storage may be disabled. */
        }
      }}
    >
      {light ? <Moon size={19} /> : <Sun size={19} />}
    </button>
  );
}

function Navigation({
  library,
  close,
}: {
  library: Library;
  close?: () => void;
}) {
  const root = "/l/" + library.id;
  const location = useLocation();
  const relative = location.pathname.slice(root.length);
  const selected =
    relative.match(/^\/video\/([^/]+)\//)?.[1] ||
    new URLSearchParams(location.search).get("source");
  const scope =
    location.pathname.startsWith(root + "/") && selected
      ? "?source=" + encodeURIComponent(selected)
      : "";
  const readable = library.actions.includes("read");
  const ingest = library.actions.includes("import");
  return (
    <>
      <div className="rail-head">
        <Brand />
        {close && (
          <button
            className="icon-button"
            onClick={close}
            aria-label="Close navigation"
          >
            <X size={19} />
          </button>
        )}
      </div>
      <nav id="library-navigation" aria-label="Library navigation">
        <strong>Explore</strong>
        <NavLink end to={root} title="Dashboard" aria-label="Dashboard">
          <LayoutDashboard />
          <span>Dashboard</span>
        </NavLink>
        {readable && (
          <>
            <NavLink
              to={root + "/search" + scope}
              title="Search"
              aria-label="Search"
            >
              <Search />
              <span>Search</span>
            </NavLink>
            {library.actions.includes("review") && (
              <NavLink
                to={root + "/people" + scope}
                title="Faces & voices"
                aria-label="Faces & voices"
              >
                <ScanFace />
                <span>Faces &amp; voices</span>
              </NavLink>
            )}
            {library.actions.includes("review") && (
              <NavLink
                to={root + "/tracking" + scope}
                title="Tracking & masks"
                aria-label="Tracking & masks"
              >
                <ScanLine />
                <span>Tracking &amp; masks</span>
              </NavLink>
            )}
            <NavLink
              to={root + "/graph" + scope}
              title="Graph"
              aria-label="Graph"
            >
              <Workflow />
              <span>Graph</span>
            </NavLink>
            <NavLink
              to={root + "/agent" + scope}
              title="Ask AI"
              aria-label="Ask AI"
            >
              <MessagesSquare />
              <span>Ask AI</span>
            </NavLink>
            <NavLink
              to={root + "/player" + scope}
              title="Player & transcript"
              aria-label="Player & transcript"
            >
              <MonitorPlay />
              <span>Player &amp; transcript</span>
            </NavLink>
          </>
        )}
        {(ingest || readable) && <strong>Manage</strong>}
        {ingest && (
          <>
            <NavLink
              to={root + "/import"}
              title="Ingest media"
              aria-label="Ingest media"
            >
              <UploadCloud />
              <span>Ingest media</span>
            </NavLink>
            <NavLink to={root + "/jobs" + scope} title="Jobs" aria-label="Jobs">
              <ListChecks />
              <span>Jobs</span>
            </NavLink>
          </>
        )}
        {readable && (
          <NavLink to={root + "/privacy"} title="Privacy" aria-label="Privacy">
            <ShieldCheck />
            <span>Privacy</span>
          </NavLink>
        )}
        {readable && (
          <NavLink
            to={root + "/settings"}
            title="Settings"
            aria-label="Settings"
          >
            <Settings2 />
            <span>Settings</span>
          </NavLink>
        )}
      </nav>
    </>
  );
}

type Props = {
  children: ReactNode;
  library?: Library;
  libraries?: Library[];
  signOut?: () => void;
};
export function Frame({ children, library, libraries, signOut }: Props) {
  const navigate = useNavigate();
  const [compact, setCompact] = useState(false);
  const [mobile, setMobile] = useState(
    () => matchMedia("(max-width: 900px)").matches,
  );
  const dialog = useRef<HTMLDialogElement>(null);
  const main = useRef<HTMLElement>(null);
  const location = useLocation();
  useEffect(() => {
    const size = matchMedia("(max-width: 900px)");
    const update = () => setMobile(size.matches);
    size.addEventListener("change", update);
    return () => size.removeEventListener("change", update);
  }, []);
  useEffect(() => {
    const fromNavigation = document.activeElement?.closest(".side nav");
    dialog.current?.close();
    if (fromNavigation) main.current?.focus({ preventScroll: true });
  }, [location]);
  const label = mobile
    ? "Open navigation"
    : compact
      ? "Expand navigation"
      : "Collapse navigation";
  return (
    <div className={library ? (compact ? "desk compact" : "desk") : "entry"}>
      {library && (
        <a
          className="skip-link"
          href="#workspace"
          onClick={(event) => {
            event.preventDefault();
            main.current?.focus();
          }}
        >
          Skip to content
        </a>
      )}
      {library &&
        (mobile ? (
          <dialog
            id="navigation-drawer"
            className="side"
            ref={dialog}
            aria-label="Navigation"
            onClick={(e) => {
              if (e.clientX > e.currentTarget.getBoundingClientRect().right)
                dialog.current?.close();
            }}
          >
            <Navigation
              library={library}
              close={() => dialog.current?.close()}
            />
          </dialog>
        ) : (
          <aside className="side">
            <Navigation library={library} />
          </aside>
        ))}
      <div className="content">
        <header className="topbar">
          {library ? (
            <>
              <button
                title={label}
                aria-label={label}
                aria-haspopup={mobile ? "dialog" : undefined}
                aria-controls={
                  mobile ? "navigation-drawer" : "library-navigation"
                }
                aria-expanded={mobile ? undefined : !compact}
                className="icon-button"
                onClick={() =>
                  mobile ? dialog.current?.showModal() : setCompact(!compact)
                }
              >
                {mobile ? <Menu size={20} /> : <PanelLeft size={19} />}
              </button>
              <label className="library-switch">
                <GalleryVerticalEnd size={18} aria-hidden />
                <select
                  aria-label="Library"
                  value={library.id}
                  onChange={(e) => navigate("/l/" + e.target.value)}
                >
                  {libraries?.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.title}
                    </option>
                  ))}
                </select>
              </label>
            </>
          ) : (
            <Brand />
          )}
          <div className="row end tools">
            <Health />
            {library && <CaptionButton global />}
            <Appearance />
            {signOut && (
              <button
                className="signout"
                onClick={signOut}
                aria-label="Sign out"
                title="Sign out"
              >
                <LogOut size={16} />
                <span>Sign out</span>
              </button>
            )}
          </div>
        </header>
        <main ref={main} id="workspace" className="shell" tabIndex={-1}>
          {children}
        </main>
      </div>
    </div>
  );
}
