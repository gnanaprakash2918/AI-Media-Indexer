import { CaptionButton } from "../features/review/Captions";
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { ToastProvider, useNotify } from "./Toasts";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import Layers01Icon from "@hugeicons/core-free-icons/Layers01Icon";
import DashboardSquare01Icon from "@hugeicons/core-free-icons/DashboardSquare01Icon";
import AiChat02Icon from "@hugeicons/core-free-icons/AiChat02Icon";
import PlaySquareIcon from "@hugeicons/core-free-icons/PlaySquareIcon";
import Settings01Icon from "@hugeicons/core-free-icons/Settings01Icon";
import Task01Icon from "@hugeicons/core-free-icons/Task01Icon";
import Logout01Icon from "@hugeicons/core-free-icons/Logout01Icon";
import Menu01Icon from "@hugeicons/core-free-icons/Menu01Icon";
import Moon02Icon from "@hugeicons/core-free-icons/Moon02Icon";
import SidebarLeft01Icon from "@hugeicons/core-free-icons/SidebarLeft01Icon";
import Search01Icon from "@hugeicons/core-free-icons/Search01Icon";
import ShieldCheckIcon from "@hugeicons/core-free-icons/ShieldCheckIcon";
import Sun03Icon from "@hugeicons/core-free-icons/Sun03Icon";
import CloudUploadIcon from "@hugeicons/core-free-icons/CloudUploadIcon";
import WorkflowCircle03Icon from "@hugeicons/core-free-icons/WorkflowCircle03Icon";
import FaceIdIcon from "@hugeicons/core-free-icons/FaceIdIcon";
import FocusIcon from "@hugeicons/core-free-icons/FocusIcon";
import Cancel01Icon from "@hugeicons/core-free-icons/Cancel01Icon";
import { Icon } from "./Icon";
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
      <span aria-hidden="true">
        {Array.from("AI Media Indexer", (letter, i) =>
          letter === " " ? (
            " "
          ) : (
            <i key={i} style={{ animationDelay: i * 19 + "ms" }}>
              {letter}
            </i>
          ),
        )}
      </span>
    </Link>
  );
}

function Appearance({ library }: { library?: Library }) {
  const notify = useNotify();
  const transition = useRef<ViewTransition | null>(null);
  const location = useLocation();
  useLayoutEffect(
    () => () => {
      transition.current?.skipTransition();
    },
    [location, library],
  );
  const [light, setLight] = useState(
    () => document.documentElement.dataset.theme === "light",
  );
  const name = light ? "Switch to dark mode" : "Switch to light mode";
  return (
    <button
      className="icon-button appearance"
      title={name}
      aria-label={name}
      onClick={(event) => {
        const theme = light ? "dark" : "light";
        const root = document.documentElement;
        const apply = () => {
          root.dataset.theme = theme;
          document
            .querySelector('meta[name="theme-color"]')
            ?.setAttribute("content", light ? "#090a0e" : "#f7f8fc");
          setLight(!light);
          notify("appearance", light ? "Dark mode" : "Light mode");
        };
        transition.current?.skipTransition();
        if (
          document.startViewTransition &&
          matchMedia("(prefers-reduced-motion: no-preference)").matches
        ) {
          const rect = event.currentTarget.getBoundingClientRect();
          root.style.setProperty(
            "--wipe-origin",
            rect.left +
              rect.width / 2 +
              "px " +
              (rect.top + rect.height / 2) +
              "px",
          );
          transition.current = document.startViewTransition(apply);
          // A route or access change can cancel the snapshot before it's ready.
          void transition.current.ready.catch(() => {});
        } else apply();
        try {
          localStorage.setItem("indexer-theme", theme);
        } catch {
          /* Private storage may be disabled. */
        }
      }}
    >
      <Icon icon={Sun03Icon} />
      <Icon icon={Moon02Icon} />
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
            <Icon icon={Cancel01Icon} size={19} />
          </button>
        )}
      </div>
      <nav
        id="library-navigation"
        className="edge-fade"
        aria-label="Library navigation"
      >
        <strong>Explore</strong>
        <NavLink end to={root} title="Dashboard" aria-label="Dashboard">
          <Icon icon={DashboardSquare01Icon} />
          <span>Dashboard</span>
        </NavLink>
        {readable && (
          <>
            <NavLink
              to={root + "/search" + scope}
              title="Search"
              aria-label="Search"
            >
              <Icon icon={Search01Icon} />
              <span>Search</span>
            </NavLink>
            {library.actions.includes("review") && (
              <NavLink
                to={root + "/people" + scope}
                title="Faces & voices"
                aria-label="Faces & voices"
              >
                <Icon icon={FaceIdIcon} />
                <span>Faces &amp; voices</span>
              </NavLink>
            )}
            {library.actions.includes("review") && (
              <NavLink
                to={root + "/tracking" + scope}
                title="Tracking & masks"
                aria-label="Tracking & masks"
              >
                <Icon icon={FocusIcon} />
                <span>Tracking &amp; masks</span>
              </NavLink>
            )}
            <NavLink
              to={root + "/graph" + scope}
              title="Graph"
              aria-label="Graph"
            >
              <Icon icon={WorkflowCircle03Icon} />
              <span>Graph</span>
            </NavLink>
            <NavLink
              to={root + "/agent" + scope}
              title="Ask AI"
              aria-label="Ask AI"
            >
              <Icon icon={AiChat02Icon} />
              <span>Ask AI</span>
            </NavLink>
            <NavLink
              to={root + "/player" + scope}
              title="Player & transcript"
              aria-label="Player & transcript"
            >
              <Icon icon={PlaySquareIcon} />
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
              <Icon icon={CloudUploadIcon} />
              <span>Ingest media</span>
            </NavLink>
            <NavLink to={root + "/jobs" + scope} title="Jobs" aria-label="Jobs">
              <Icon icon={Task01Icon} />
              <span>Jobs</span>
            </NavLink>
          </>
        )}
        {readable && (
          <NavLink to={root + "/privacy"} title="Privacy" aria-label="Privacy">
            <Icon icon={ShieldCheckIcon} />
            <span>Privacy</span>
          </NavLink>
        )}
        {readable && (
          <NavLink
            to={root + "/settings"}
            title="Settings"
            aria-label="Settings"
          >
            <Icon icon={Settings01Icon} />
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
export function Frame(props: Props) {
  return (
    <ToastProvider>
      <Layout {...props} />
    </ToastProvider>
  );
}
function Layout({ children, library, libraries, signOut }: Props) {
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
    // A shorter viewport can clip a control that already has keyboard focus.
    function keepFocusVisible() {
      const active = document.activeElement;
      if (active?.closest(".side nav, dialog[open]"))
        active.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    size.addEventListener("change", update);
    window.addEventListener("resize", keepFocusVisible);
    return () => {
      size.removeEventListener("change", update);
      window.removeEventListener("resize", keepFocusVisible);
    };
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
                onClick={(event) => {
                  const drawer = dialog.current;
                  if (!drawer) return setCompact(!compact);
                  const { left, top, right, bottom } =
                    event.currentTarget.getBoundingClientRect();
                  drawer.style.setProperty(
                    "--menu-origin",
                    `inset(${top}px calc(100% - ${right + 8}px) calc(100% - ${bottom}px) ${left + 8}px round 10px)`,
                  );
                  drawer.showModal();
                }}
              >
                {mobile ? (
                  <Icon icon={Menu01Icon} size={20} />
                ) : (
                  <Icon icon={SidebarLeft01Icon} size={19} />
                )}
              </button>
              <label className="library-switch">
                <Icon icon={Layers01Icon} size={18} />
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
            <Appearance library={library} />
            {signOut && (
              <button
                className="signout"
                onClick={signOut}
                aria-label="Sign out"
                title="Sign out"
              >
                <Icon icon={Logout01Icon} size={16} />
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
