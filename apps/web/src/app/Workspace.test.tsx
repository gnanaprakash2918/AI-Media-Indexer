import { afterEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { Link, MemoryRouter } from "react-router-dom";
import { HistoryScope } from "./ViewHistory";
import { Workspace } from "./Workspace";

vi.mock("../features/library/Home", () => ({
  Home: () => (
    <>
      <Link to="/l/demo/search">Search</Link>
      <Link to="/l/demo/import">Ingest media</Link>
      <button>List view</button>
    </>
  ),
}));

function deferred() {
  let release!: () => void;
  const loaded = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { loaded, release, requested: vi.fn() };
}
const search = deferred();
const ingest = deferred();
vi.mock("../features/search/SearchPage", async () => {
  search.requested();
  await search.loaded;
  return { SearchPage: () => <input type="search" /> };
});
vi.mock("../features/ingest/ImportWizard", async () => {
  ingest.requested();
  await ingest.loaded;
  return { ImportWizard: () => <button>List view</button> };
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function workspace() {
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal(
    "EventSource",
    class extends EventTarget {
      close() {}
    },
  );
  const library = {
    id: "demo",
    epoch: "1",
    generation: null,
    title: "Studio",
    role: "viewer",
    actions: ["read", "import"],
  };
  const props = {
    library,
    session: {
      principal_id: "viewer",
      csrf: "",
      expires_at: "2099-01-01T00:00:00Z",
      profile: "fixture",
      memberships: [library],
    },
    invalidate: vi.fn(),
    recheck: vi.fn(),
  };
  const app = (checking: boolean) => (
    <MemoryRouter initialEntries={["/l/demo"]}>
      <HistoryScope>
        <Workspace {...props} checking={checking} />
      </HistoryScope>
    </MemoryRouter>
  );
  return { view: render(app(false)), app };
}

it("keeps the authorized dashboard while loading Search but hides it during access checks", async () => {
  const { view, app } = workspace();
  const link = view.getByRole("link", { name: "Search" });
  expect(search.requested).not.toHaveBeenCalled();
  fireEvent.click(link);
  await vi.waitFor(() => expect(search.requested).toHaveBeenCalled());
  expect(view.queryByRole("status")).toBeNull();
  expect(view.getByRole("link", { name: "Search" })).toBe(link);

  view.rerender(app(true));
  expect(view.queryByRole("link")).toBeNull();
  expect(view.getByRole("status").textContent).toContain("Checking access");
  await act(async () => search.release());
  expect(view.queryByRole("searchbox")).toBeNull();
  view.rerender(app(false));
  expect(await view.findByRole("searchbox")).toBeTruthy();
});

it("removes the dashboard layout controls immediately while Ingest loads", async () => {
  const { view } = workspace();
  const list = view.getByRole("button", { name: "List view" });
  fireEvent.click(view.getByRole("link", { name: "Ingest media" }));
  await vi.waitFor(() => expect(ingest.requested).toHaveBeenCalled());
  expect(view.queryByRole("button", { name: "List view" })).toBeNull();
  expect(view.getByRole("status").textContent).toContain("Loading workspace");
  await act(async () => ingest.release());
  expect(await view.findByRole("button", { name: "List view" })).not.toBe(list);
});
