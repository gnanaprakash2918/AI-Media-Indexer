import { useViewState } from "../../app/ViewHistory";
import { Preview } from "../library/Preview";
import { Clip } from "./Clip";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ArrowRightLeft,
  AudioLines,
  Check,
  FolderPlus,
  Layers3,
  ScanFace,
  Unlink,
  X,
} from "lucide-react";
import { post, RequestError, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { labelTracks, type Track } from "./TrackGroups";
import { nameKey, TrackName, type Suggestion } from "./TrackName";
import "./clusters.css";

type Choice = {
  id: string;
  revision: number;
  fragments?: string[];
  exclude?: boolean;
};
type Action = "move" | "create" | "detach";
type Hit = {
  id: string;
  fragment_id: string;
  start_ms: number;
  group_id: string;
};
type Group = [string, Track[]];

const version = ({ id, revision }: Track) => ({ id, revision });
function selectable(items: Track[]) {
  return items.every((item) => item.state === "estimated");
}
function total(items: Track[]) {
  return items.reduce((count, t) => count + t.count, 0);
}

export function useClusterEditor(
  api: Client,
  video: string,
  kind: "face" | "voice",
  groups: Map<string, Track[]>,
  reload: () => void,
  filtered: Group[],
) {
  const [open, show] = useViewState("ClusterEditor.open" + kind + video, false);
  const [selected, set] = useViewState<Map<string, Choice>>(
    "ClusterEditor.selected" + kind + video,
    new Map(),
  );
  const [action, mode] = useViewState<Action>(
    "ClusterEditor.action" + kind + video,
    "create",
  );
  const [destination, target] = useViewState(
    "ClusterEditor.destination" + kind + video,
    "",
  );
  const [label, name] = useViewState("ClusterEditor.label" + kind + video, "");
  const [saving, busy] = useState(false);
  const [problem, fail] = useState("");
  const [message, report] = useState("");
  const [drafts, write] = useViewState<Map<string, string>>(
    "ClusterEditor.drafts" + kind + video,
    new Map(),
  );
  const [unnamed, onlyNew] = useViewState(
    "ClusterEditor.unnamed" + kind + video,
    false,
  );
  const [page, go] = useViewState("ClusterEditor.page" + kind + video, 0);
  if (unnamed)
    filtered = filtered.filter(
      ([, items]) => items[0].label === items[0].original && selectable(items),
    );
  const eligible = filtered
    .filter(([, items]) => selectable(items))
    .flatMap(([, items]) => items);
  const offset =
    Math.min(page, Math.max(0, Math.ceil(filtered.length / 24) - 1)) * 24;
  const visible = filtered.slice(offset, offset + 24);
  const previewKey = visible
    .map(([, rows]) => rows[0].preview_fragment ?? "")
    .join(",");
  const ids = visible
    .filter(([, rows]) => selectable(rows))
    .map(([, rows]) => rows[0].id)
    .join(",");
  type Samples = Record<
    string,
    { start_ms: number; end_ms: number; box?: number[] }
  >;
  const [samples, load] = useState<Samples>({});
  const [failed, unavailable] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    load({});
    unavailable(false);
    if (ids) {
      api<Samples>("/videos/" + video + "/tracks/" + kind + "/samples", {
        ...post({ ids: ids.split(",") }),
        signal: ac.signal,
      })
        .then((result) => {
          if (!ac.signal.aborted) load(result);
        })
        .catch(() => {
          if (!ac.signal.aborted) unavailable(true);
        });
    }
    return () => ac.abort();
  }, [video, api, kind, ids, previewKey]);
  const editor = useRef<HTMLElement>(null);
  const wasOpen = useRef(open);
  useLayoutEffect(() => {
    // Focus on opening, before a reviewer can enter a name. A later frame
    // would blur the field and dismiss its suggestions.
    if (open && !wasOpen.current) editor.current?.focus();
    wasOpen.current = open;
  }, [open]);
  const all = Array.from(groups.entries());
  const tracks = all.flatMap(([, group]) => group);
  const chosen = tracks.filter((t) => selected.has(t.id));
  const selectedGroups = new Set(chosen.map((t) => t.group_id));
  const candidates = all.filter(
    ([, group]) =>
      selectable(group) &&
      (group.every((t) => !selected.has(t.id)) ||
        (selectedGroups.size > 1 &&
          group.every(
            (t) => selected.has(t.id) && !selected.get(t.id)?.fragments,
          ))),
  );
  const count = chosen.reduce((n, t) => {
    const item = selected.get(t.id);
    const clips = item?.fragments?.length ?? t.count;
    return n + (item?.exclude ? t.count - clips : clips);
  }, 0);
  const targetGroup = candidates.find(([id]) => id === destination);
  const Icon = kind === "face" ? ScanFace : AudioLines;
  const changed =
    selected.size !== chosen.length ||
    chosen.some((t) => selected.get(t.id)?.revision !== t.revision);
  function update(next: Map<string, Choice>) {
    set(next);
    fail("");
    report("");
    if (groups.get(destination)?.some((t) => next.has(t.id))) target("");
  }
  function toggleRows(rows: Track[], checked: boolean) {
    const next = new Map(selected);
    for (const row of rows) {
      if (checked) next.set(row.id, version(row));
      else next.delete(row.id);
    }
    update(next);
  }
  function toggleClip(row: Track, hit: Hit, checked: boolean) {
    const next = new Map(selected);
    const prior = selected.get(row.id);
    const exclude = !!prior && (!prior.fragments || !!prior.exclude);
    const clips = new Set(prior?.fragments);
    if (checked !== exclude) clips.add(hit.fragment_id);
    else clips.delete(hit.fragment_id);
    const picked = exclude ? row.count - clips.size : clips.size;
    if (!picked) next.delete(row.id);
    else if (exclude && !clips.size) next.set(row.id, version(row));
    else next.set(row.id, { ...version(row), fragments: [...clips], exclude });
    update(next);
  }
  async function saveNames() {
    if (saving || !drafts.size) return;
    const pending = new Map(drafts);
    const names = new Set<string>();
    for (const [id, items] of all) {
      const value = nameKey(pending.get(id) ?? items[0].label);
      if (!selectable(items)) continue;
      if (!value || names.has(value)) {
        fail(
          "Use a different name for each cluster. To combine them, use Move or merge.",
        );
        return;
      }
      names.add(value);
    }
    busy(true);
    fail("");
    report("");
    let saved = 0;
    try {
      for (const [id, value] of drafts) {
        const items = groups.get(id);
        if (!items) throw new Error("Stale group");
        await labelTracks(api, video, kind, items, value.trim());
        pending.delete(id);
        saved++;
      }
      report(
        saved + " cluster " + (saved === 1 ? "name" : "names") + " saved.",
      );
    } catch {
      fail(
        saved +
          " saved. Check the remaining names or refresh if a group changed.",
      );
    } finally {
      write(pending);
      set(new Map());
      busy(false);
      if (saved) reload();
    }
  }
  function reset() {
    write(new Map());
    onlyNew(false);
    set(new Map());
    name("");
    target("");
    mode("create");
    fail("");
    go(0);
  }
  function begin(initial: Track[] = [], hit?: Hit) {
    reset();
    report("");
    show(true);
    const rows = new Map<string, Choice>(
      initial.map((t) => [t.id, version(t)]),
    );
    if (hit) {
      const row = groups.get(hit.group_id)?.find((t) => t.id === hit.id);
      if (row && row.state === "estimated") {
        rows.set(row.id, { ...version(row), fragments: [hit.fragment_id] });
        if (groups.size > 1) mode("move");
      }
    }
    set(rows);
  }
  function addTo(id: string) {
    begin();
    mode("move");
    target(id);
  }
  function close() {
    if (saving) return;
    show(false);
    reset();
  }
  function clip(hit: Hit, enter: () => void) {
    const row = groups.get(hit.group_id)?.find((t) => t.id === hit.id);
    if (!row || row.state !== "estimated") return null;
    if (!open)
      return (
        <div className="row clip-choices">
          <button
            className="cluster-start"
            type="button"
            onClick={() => {
              enter();
              begin([], hit);
            }}
          >
            <ArrowRightLeft size={15} />
            Move clip
          </button>
          {total(groups.get(hit.group_id) ?? []) > 1 && (
            <button
              className="cluster-start"
              type="button"
              onClick={() => {
                enter();
                begin([], hit);
                mode("detach");
              }}
            >
              <Unlink size={15} /> Separate clip
            </button>
          )}
        </div>
      );
    const choice = selected.get(row.id);
    const whole = !!choice && !choice.fragments;
    return (
      <label className="clip-choice">
        <input
          type="checkbox"
          disabled={saving}
          checked={
            !!choice &&
            (whole ||
              !!choice.fragments?.includes(hit.fragment_id) !==
                !!choice.exclude)
          }
          onChange={(e) => toggleClip(row, hit, e.target.checked)}
        />
        {whole ? "Whole track selected" : "Select clip"} ·{" "}
        {formatElapsed(hit.start_ms)}
      </label>
    );
  }

  function panel(
    current: string,
    filter: (id: string) => void,
    suggestions: Suggestion[],
  ) {
    async function save() {
      if (drafts.size) {
        fail("Save or discard the pending names first.");
        return;
      }
      if (!count || saving || changed || (action === "move" && !targetGroup))
        return;
      busy(true);
      fail("");
      try {
        const result = await api<{
          group_id: string | null;
          label: string | null;
        }>(
          "/videos/" + video + "/tracks/" + kind + "/clusters",
          post({
            action,
            selection: Array.from(selected.values()).filter(
              (choice) =>
                action !== "move" ||
                !targetGroup?.[1].some((t) => t.id === choice.id),
            ),
            ...(action === "move" && targetGroup
              ? {
                  destination: targetGroup[0],
                  target: targetGroup[1].map(version),
                }
              : {}),
            ...(action === "create" && label.trim()
              ? { label: label.trim() }
              : {}),
          }),
        );
        const moved =
          action === "move" && targetGroup && selectedGroups.has(targetGroup[0])
            ? count - total(targetGroup[1])
            : count;
        const title = moved + " " + (moved === 1 ? "clip" : "clips");
        reset();
        show(false);
        filter(result.group_id ?? "");
        report(
          result.label
            ? title + " moved to " + result.label + "."
            : title + " separated. All clips remain indexed.",
        );
        reload();
      } catch (e) {
        fail(
          e instanceof RequestError && e.status === 409
            ? "A cluster changed, an analysis is running or that name is taken. To merge, choose the existing destination."
            : e instanceof RequestError && e.status === 422
              ? "Choose up to 1,000 items and avoid reserved track numbers."
              : "Could not update clusters. Check access and reload.",
        );
      } finally {
        busy(false);
      }
    }
    if (!open)
      return message ? (
        <p role="status" className="cluster-feedback">
          <Check size={16} />
          {message}
        </p>
      ) : null;
    const pending = new Set(Array.from(drafts.values(), nameKey));
    const availableNames = suggestions.filter(
      ({ name }) => !pending.has(nameKey(name)),
    );
    return (
      <section
        className="panel cluster-editor"
        aria-label="Cluster editor"
        tabIndex={-1}
        ref={editor}
      >
        <div className="row">
          <Layers3 size={19} />
          <h3>Organize {kind === "face" ? "faces" : "voices"}</h3>
          <button
            className="end"
            aria-label="Close cluster editor"
            disabled={saving}
            onClick={close}
          >
            <X size={16} />
          </button>
        </div>
        {action === "move" && targetGroup && !count && (
          <p className="cluster-feedback" role="status">
            Select other groups below or choose individual clips to add to{" "}
            {targetGroup[1][0].label}.
          </p>
        )}
        <p>
          Type a name on each card. Press Enter for the next ID, then save the
          names together. Select clusters, tracks or individual clips to regroup
          them.
        </p>
        <div className="row cluster-tools">
          <button
            type="button"
            disabled={saving || !eligible.length}
            onClick={() => toggleRows(eligible, true)}
          >
            Select all
          </button>
          <label>
            <input
              type="checkbox"
              checked={unnamed}
              disabled={saving}
              onChange={(e) => {
                onlyNew(e.target.checked);
                go(0);
              }}
            />
            Unnamed only
          </label>
          <small>
            {eligible.length} editable tracks across all matching pages
          </small>
          {drafts.size > 0 && (
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                write(new Map());
                fail("");
              }}
            >
              Discard names
            </button>
          )}
          <button
            type="button"
            className="primary end"
            disabled={!drafts.size || saving}
            onClick={saveNames}
          >
            Save names{drafts.size ? " (" + drafts.size + ")" : ""}
          </button>
        </div>
        {message && <small role="status">{message}</small>}
        {!visible.length && (
          <small>No matching clusters. Try clearing the filters.</small>
        )}
        <div className="cluster-grid">
          {visible.map(([id, items]) => {
            const first = items[0];
            const sample = samples[first.id];
            const whole = items.every(
              (t) => selected.has(t.id) && !selected.get(t.id)?.fragments,
            );
            const any = items.some((t) => selected.has(t.id));
            const n = total(items);
            return (
              <article key={id} className={any ? "is-picked" : ""}>
                <label>
                  <input
                    type="checkbox"
                    aria-label={"Select cluster " + first.label}
                    checked={whole}
                    ref={(input) => {
                      if (input) input.indeterminate = any && !whole;
                    }}
                    disabled={saving || !selectable(items)}
                    onChange={(e) => toggleRows(items, e.target.checked)}
                  />
                  {kind === "face" && sample?.box ? (
                    <Preview
                      api={api}
                      video={video}
                      at={sample.start_ms}
                      box={sample.box}
                      crop
                    />
                  ) : (
                    <Icon size={17} />
                  )}
                  <strong dir="auto">{first.label}</strong>
                </label>
                {selectable(items) && (
                  <TrackName
                    className="cluster-alias"
                    data-name-field
                    aria-label={"Name cluster " + first.label}
                    options={availableNames}
                    disabled={saving}
                    placeholder={
                      kind === "face" ? "Enter face name" : "Enter voice name"
                    }
                    value={
                      drafts.get(id) ??
                      (first.original === first.label ? "" : first.label)
                    }
                    change={(text) => {
                      const next = new Map(drafts);
                      if (
                        text ===
                        (first.label === first.original ? "" : first.label)
                      )
                        next.delete(id);
                      else next.set(id, text);
                      write(next);
                      fail("");
                      report("");
                    }}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter") return;
                      e.preventDefault();
                      const fields = Array.from(
                        editor.current?.querySelectorAll<HTMLInputElement>(
                          "[data-name-field]",
                        ) ?? [],
                      );
                      const index = fields.indexOf(e.currentTarget);
                      const next = fields[index + (e.shiftKey ? -1 : 1)];
                      if (next) {
                        next.focus();
                        next.select();
                      } else if (!e.shiftKey) {
                        editor.current
                          ?.querySelector<HTMLButtonElement>(
                            ".cluster-tools .primary",
                          )
                          ?.focus();
                      }
                    }}
                  />
                )}
                <button
                  className="cluster-show"
                  aria-pressed={current === id}
                  onClick={() => filter(current === id ? "" : id)}
                >
                  {n} {n === 1 ? "clip" : "clips"} ·{" "}
                  {formatElapsed(first.first_ms).slice(0, -4)}
                </button>
                {kind === "voice" && sample && (
                  <Clip
                    api={api}
                    channel="tracks"
                    hit={{
                      video_id: video,
                      title: first.label,
                      start_ms: sample.start_ms,
                      end_ms: sample.end_ms,
                    }}
                  />
                )}
                {selectable(items) ? (
                  <details>
                    <summary>
                      {items.length} {items.length === 1 ? "track" : "tracks"}
                    </summary>
                    {items.map((t) => (
                      <label key={t.id}>
                        <input
                          type="checkbox"
                          disabled={saving}
                          aria-label={"Select track " + t.original}
                          ref={(input) => {
                            if (input)
                              input.indeterminate = !!selected.get(t.id)
                                ?.fragments;
                          }}
                          checked={
                            selected.has(t.id) && !selected.get(t.id)?.fragments
                          }
                          onChange={(e) => toggleRows([t], e.target.checked)}
                        />
                        {t.original} · {t.count}{" "}
                        {t.count === 1 ? "clip" : "clips"}
                      </label>
                    ))}
                  </details>
                ) : (
                  <small>Unassigned · review only</small>
                )}
              </article>
            );
          })}
        </div>
        {failed && (
          <small>Previews unavailable. Open the clips below to review.</small>
        )}
        {filtered.length > 24 && (
          <div className="row">
            <button disabled={!offset} onClick={() => go(offset / 24 - 1)}>
              Previous clusters
            </button>
            <small>
              {offset / 24 + 1} / {Math.ceil(filtered.length / 24)}
            </small>
            <button
              disabled={offset + 24 >= filtered.length}
              onClick={() => go(offset / 24 + 1)}
            >
              Next clusters
            </button>
          </div>
        )}
        <div className="row">
          <small aria-live="polite">
            {count} {count === 1 ? "clip" : "clips"} selected across{" "}
            {selectedGroups.size}{" "}
            {selectedGroups.size === 1 ? "cluster" : "clusters"}
          </small>
          {count > 0 && (
            <button
              className="end"
              disabled={saving}
              onClick={() => update(new Map())}
            >
              Clear selection
            </button>
          )}
        </div>
        <div
          className="cluster-tabs"
          role="group"
          aria-label="Cluster operation"
        >
          <button
            aria-pressed={action === "create"}
            disabled={saving}
            onClick={() => mode("create")}
          >
            <FolderPlus size={15} />
            New cluster
          </button>
          <button
            aria-pressed={action === "move"}
            disabled={saving}
            onClick={() => mode("move")}
          >
            <ArrowRightLeft size={15} />
            Move or merge
          </button>
          <button
            aria-pressed={action === "detach"}
            disabled={saving}
            onClick={() => mode("detach")}
          >
            <Unlink size={15} />
            Separate
          </button>
        </div>
        <form
          className="row cluster-commit"
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          {action === "create" ? (
            <TrackName
              aria-label="New cluster name"
              placeholder="Cluster name (optional)"
              options={availableNames}
              value={label}
              disabled={saving}
              change={name}
            />
          ) : action === "move" ? (
            <select
              aria-label="Destination cluster"
              required
              value={targetGroup?.[0] ?? ""}
              disabled={saving}
              onChange={(e) => target(e.target.value)}
            >
              <option value="" disabled>
                {candidates.length
                  ? "Choose a destination"
                  : "Select a different cluster"}
              </option>
              {candidates.map(([id, items]) => (
                <option key={id} value={id}>
                  {items[0].label} · {total(items)}{" "}
                  {total(items) === 1 ? "clip" : "clips"}
                </option>
              ))}
            </select>
          ) : (
            <small>
              Each selected track or clip gets its own group. The recording and
              index stay intact.
            </small>
          )}
          <button
            className="primary"
            disabled={
              !!drafts.size ||
              !count ||
              saving ||
              changed ||
              (action === "move" && !targetGroup)
            }
          >
            {saving
              ? "Saving…"
              : action === "create"
                ? "Create cluster"
                : action === "move"
                  ? "Merge into cluster"
                  : "Remove from cluster"}
          </button>
        </form>
        {(problem || changed) && (
          <div role="alert">
            {problem || "These tracks changed. Refresh before editing."}{" "}
            <button
              type="button"
              onClick={() => {
                reset();
                reload();
              }}
            >
              Refresh
            </button>
          </div>
        )}
      </section>
    );
  }
  return {
    open,
    begin,
    addTo,
    close,
    clip,
    panel,
    saving,
    samples,
    visible,
    offset,
    previous: () => go(Math.max(0, offset / 24 - 1)),
    next: () => go(offset / 24 + 1),
    firstPage: () => go(0),
  };
}
