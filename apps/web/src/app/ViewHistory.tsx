import {
  createContext,
  useContext,
  useLayoutEffect,
  useState,
  type ReactNode,
} from "react";
import { useLocation, useNavigationType, Navigate } from "react-router-dom";

type Entry = {
  url: string;
  path: string;
  fields: Map<string, unknown>;
  results: Map<string, { input: string; value: unknown }>;
  searchOrigin?: string;
  scroll: number;
};
const HistoryEntries = createContext<Map<string, Entry> | null>(null);
const View = createContext<Entry | null>(null);

// Keep controls across index publications while the workspace reloads its data.
// Changes in access replace this provider and discard the whole history.
export function HistoryScope({ children }: { children: ReactNode }) {
  const [entries] = useState(() => new Map<string, Entry>());
  return (
    <HistoryEntries.Provider value={entries}>
      {children}
    </HistoryEntries.Provider>
  );
}

// Never persist private data in a URL, history.state or browser storage.
export function useForgetPage() {
  const entries = useContext(HistoryEntries);
  const view = useContext(View);
  return () =>
    entries?.forEach((entry) => {
      if (entry.path === view?.path) {
        entry.fields.clear();
        entry.results.clear();
      }
    });
}

// A restored snapshot only describes a completed search with the same input.
// New submissions always clear the old result before fetching.
export function useSearchResult<T>(slot: string, input = "", keep = true) {
  const view = useContext(View);
  const pair = useState<T | undefined>(() => {
    const saved = view?.results.get(slot);
    return keep && saved?.input === input ? (saved.value as T) : undefined;
  });
  const [value] = pair;
  useLayoutEffect(() => {
    if (value === undefined || !keep) view?.results.delete(slot);
    else view?.results.set(slot, { input, value });
  }, [view, slot, input, value, keep]);
  return pair;
}

export function useSearchOrigin() {
  return useContext(View)?.searchOrigin;
}

export function useInvalidateResults() {
  const entries = useContext(HistoryEntries);
  return () => entries?.forEach((entry) => entry.results.clear());
}

export function useRestoredView(field: string) {
  const view = useContext(View);
  const [restored] = useState(() => view?.fields.has(field) ?? false);
  return restored;
}

export function useViewState<T>(field: string, initial: T | (() => T)) {
  const view = useContext(View);
  const pair = useState<T>(() =>
    view?.fields.has(field)
      ? (view.fields.get(field) as T)
      : typeof initial === "function"
        ? (initial as () => T)()
        : initial,
  );
  const [value] = pair;
  useLayoutEffect(() => {
    view?.fields.set(field, value);
  }, [view, field, value]);
  return pair;
}

export function ViewHistory({
  checking,
  children,
}: {
  checking: boolean;
  children: ReactNode;
}) {
  const entries = useContext(HistoryEntries)!;
  const location = useLocation();
  const navigation = useNavigationType();
  const id = location.state?.viewKey ?? location.key;
  const path = location.pathname;
  const url = path + location.search;
  useLayoutEffect(() => {
    const previous = history.scrollRestoration;
    history.scrollRestoration = "manual";
    return () => {
      history.scrollRestoration = previous;
    };
  }, []);
  if (checking) return <p role="status">Checking access…</p>;
  const saved = entries.get(id);
  const latest = Array.from(entries.values()).reverse();
  const origin =
    navigation === "PUSH" ? latest[0] : entries.get(location.state?.fromSearch);
  // Sidebar links reopen the last selected source, while explicit deep links win.
  if (!saved && !location.search && /\/(people|tracking|player)$/.test(path)) {
    const prior = latest.find((e) => e.path === path);
    if (prior && prior.url !== path)
      return <Navigate replace to={prior.url} state={{ resume: true }} />;
  }
  const explicit =
    location.search &&
    !location.state?.resume &&
    /[?&](at|track|face)=/.test(location.search);
  const previous =
    location.state?.fresh || explicit
      ? undefined
      : latest.find((e) => e.url === url);
  return (
    <Page
      key={id}
      entries={entries}
      id={id}
      initial={
        saved ?? {
          path,
          url,
          searchOrigin:
            path.endsWith("/review") && origin?.path.endsWith("/search")
              ? origin.url
              : undefined,
          fields: new Map(previous?.fields),
          // A sidebar visit to the same search restores the workspace without
          // starting inference. Explicit new views have no previous entry.
          results: new Map(
            path.endsWith("/search") ? previous?.results : undefined,
          ),
          scroll: previous?.scroll ?? 0,
        }
      }
    >
      {children}
    </Page>
  );
}

function Page({
  entries,
  id,
  initial,
  children,
}: {
  entries: Map<string, Entry>;
  id: string;
  initial: Entry;
  children: ReactNode;
}) {
  const [entry] = useState(initial);
  const location = useLocation();
  useLayoutEffect(() => {
    entry.url = location.pathname + location.search;
  }, [entry, location.pathname, location.search]);
  useLayoutEffect(() => {
    entries.delete(id);
    entries.set(id, entry);
    if (entries.size > 32) entries.delete(entries.keys().next().value!);
    // Result lists can be large. Keep only the four most recent search views.
    const searches = Array.from(entries.values()).filter((e) =>
      e.path.endsWith("/search"),
    );
    for (const older of searches.slice(0, -4)) older.results.clear();
    const y = entry.scroll;
    // Lists and players can become tall enough to scroll only after loading.
    const observer = new ResizeObserver(restore);
    const stop = () => observer.disconnect();
    function restore() {
      window.scrollTo(0, y);
      if (Math.abs(window.scrollY - y) < 2) stop();
    }
    observer.observe(document.body);
    restore();
    const timer = window.setTimeout(stop, 10000);
    const events = ["wheel", "touchstart", "pointerdown", "keydown"];
    for (const event of events) window.addEventListener(event, stop, true);
    return () => {
      entry.scroll = window.scrollY;
      stop();
      window.clearTimeout(timer);
      for (const event of events) window.removeEventListener(event, stop, true);
    };
  }, [entries, id, entry]);
  return <View.Provider value={entry}>{children}</View.Provider>;
}
