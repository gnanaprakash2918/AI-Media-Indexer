import { useMemo, useRef, useState } from "react";
import { useClusterEditor } from "./ClusterEditor";
import { ScanFace, AudioLines, Tags, X, Layers3 } from "lucide-react";
import { post, RequestError, type Client } from "../../api/client";

export type Track = {
  id: string;
  label: string;
  original: string;
  state: string;
  group_id: string;
  count: number;
  first_ms: number;
  revision: number;
};
type Kind = "face" | "voice";
export function labelTracks(
  api: Client,
  video: string,
  kind: Kind | "mask",
  rows: Pick<Track, "id" | "revision">[],
  label: string | null,
) {
  return api<{ group_id: string | null }>(
    "/videos/" + video + "/tracks/" + kind + "/labels",
    post({
      members: rows.map(({ id, revision }) => ({ id, revision })),
      label,
    }),
  );
}

function cluster(tracks: Track[]) {
  const groups = new Map<string, Track[]>();
  for (const row of tracks) {
    const group = groups.get(row.group_id);
    if (group) group.push(row);
    else groups.set(row.group_id, [row]);
  }
  return groups;
}

export function useGroups(
  api: Client,
  video: string,
  kind: Kind,
  tracks: Track[],
  reload: () => void,
) {
  const groups = useMemo(() => cluster(tracks), [tracks]);
  const [selected, pick] = useState<string[]>([]);
  const [name, write] = useState("");
  const [query, search] = useState("");
  const [confirmRemove, askRemoval] = useState(false);
  const [saving, wait] = useState(false);
  const [problem, fail] = useState("");
  const [message, notify] = useState("");
  const entry = useRef<HTMLInputElement>(null);
  const rows = selected.flatMap((id) => groups.get(id) ?? []);
  const filtered = Array.from(groups.entries()).filter(([, members]) =>
    members.some((t) =>
      [
        t.label,
        t.original,
        t.id,
        t.group_id,
        kind + " ID " + t.id,
        kind + " group ID " + t.group_id,
        t.original.replace(/^(Face|Voice) (\d+)$/i, "$1 ID $2"),
      ].some((s) => s.toLowerCase().includes(query.trim().toLowerCase())),
    ),
  );
  const editor = useClusterEditor(api, video, kind, groups, reload, filtered);
  function choose(ids: string[], focus = false) {
    if (editor.saving) return;
    const first = groups.get(ids[0])?.[0];
    if (ids.length && editor.open) editor.close();
    if (ids[0] !== selected[0])
      write(first && first.original !== first.label ? first.label : "");
    pick(ids);
    askRemoval(false);
    fail("");
    notify("");
    if (focus) requestAnimationFrame(() => entry.current?.focus());
  }
  function toggle(id: string) {
    choose(
      selected.includes(id)
        ? selected.filter((k) => k !== id)
        : [...selected, id],
    );
  }
  function controls(hit: {
    group_id: string;
    id: string;
    fragment_id: string;
    start_ms: number;
  }) {
    const id = hit.group_id;
    const first = groups.get(id)?.[0];
    if (!first || first.state === "uncertain") return null;
    const clip = editor.clip(hit, () => choose([]));
    if (editor.open) return clip;
    return (
      <>
        {clip}
        <div className="row group-actions">
          <label>
            <input
              type="checkbox"
              disabled={saving}
              checked={selected.includes(id)}
              onChange={() => toggle(id)}
            />
            Group
          </label>
          <button
            type="button"
            className="end"
            disabled={saving}
            onClick={() => choose([id], true)}
          >
            <Tags size={15} />
            {first.label === first.original ? "Name " + kind : "Edit group"}
          </button>
        </div>
      </>
    );
  }
  function panel(current: string, filter: (id: string) => void) {
    async function remove() {
      if (saving || !confirmRemove || selected.length !== 1 || !rows.length)
        return;
      wait(true);
      fail("");
      try {
        await api(
          "/videos/" + video + "/tracks/" + kind + "/remove",
          post({
            group_id: selected[0],
            members: rows.map(({ id, revision }) => ({ id, revision })),
            decision: "remove_indexed_group",
          }),
        );
        choose([]);
        search("");
        filter("");
        notify("Indexed group removed.");
        reload();
      } catch (e) {
        askRemoval(false);
        fail(
          e instanceof RequestError && e.status === 409
            ? "The group changed or a related job is active. Check jobs and refresh."
            : "Could not remove this group. Check recording permissions and refresh.",
        );
      } finally {
        wait(false);
      }
    }
    async function save(detach?: Track[]) {
      if (saving || !rows.length) return;
      wait(true);
      fail("");
      try {
        const data = await labelTracks(
          api,
          video,
          kind,
          detach ?? rows,
          detach ? null : name.trim(),
        );
        choose([]);
        search("");
        filter(data.group_id ?? "");
        notify(
          detach
            ? "Original track labels restored for the selection."
            : "Saved " +
                name.trim() +
                " · " +
                rows.reduce((n, t) => n + t.count, 0) +
                " clips",
        );
        reload();
      } catch (e) {
        fail(
          e instanceof RequestError && e.status === 409
            ? "A group changed or that name is already in use. Refresh or select both groups to combine them."
            : e instanceof RequestError && e.status === 422
              ? "Choose a different name. Automatic track numbers are reserved."
              : "Unable to save. Check recording permissions and refresh.",
        );
      } finally {
        wait(false);
      }
    }
    return (
      <>
        <div className="row group-heading">
          <h2>
            {groups.size} {kind === "face" ? "face" : "voice"}{" "}
            {groups.size === 1 ? "group" : "groups"}
          </h2>
          <button
            type="button"
            aria-pressed={editor.open}
            disabled={saving || editor.saving}
            onClick={() => {
              if (editor.open) editor.close();
              else {
                editor.begin(rows);
                choose([]);
              }
            }}
          >
            <Layers3 size={16} />
            Manage clusters
          </button>
          <input
            type="search"
            aria-label="Find a group"
            placeholder="Find by name, number or ID"
            value={query}
            maxLength={64}
            onChange={(e) => search(e.target.value)}
          />
        </div>
        <div className="track-choices" aria-label="Track filter">
          <button aria-pressed={!current} onClick={() => filter("")}>
            All clips
          </button>
          {filtered.map(([id, items]) => {
            const count = items.reduce((n, t) => n + t.count, 0);
            return (
              <button
                key={id}
                aria-pressed={current === id}
                onClick={() => filter(id)}
              >
                {kind === "face" ? (
                  <ScanFace size={16} />
                ) : (
                  <AudioLines size={16} />
                )}
                {items[0].label}
                <small>
                  {count} {count === 1 ? "clip" : "clips"}
                </small>
              </button>
            );
          })}
          {!filtered.length && <small>No matching groups</small>}
        </div>
        {editor.panel(current, filter)}
        {!rows.length && !editor.open && (
          <small>
            Use Manage clusters to merge groups or separate clips. Select Group
            on clips to name their tracks together.
          </small>
        )}
        {message && <p role="status">{message}</p>}
        {rows.length > 0 && (
          <form
            className="panel group-editor"
            onSubmit={(e) => {
              e.preventDefault();
              void save();
            }}
          >
            <div className="row">
              <strong>
                {rows.length === 1
                  ? "Name this " + kind
                  : rows.length + " tracks selected"}
              </strong>
              <small>
                {rows.reduce((n, t) => n + t.count, 0)} clips · This recording
                only
              </small>
              <button
                type="button"
                aria-label="Close group editor"
                className="end"
                disabled={saving}
                onClick={() => choose([])}
              >
                <X size={16} />
              </button>
            </div>
            <div className="row">
              <input
                ref={entry}
                aria-label="Group name"
                placeholder={kind === "face" ? "Face name" : "Voice name"}
                maxLength={64}
                value={name}
                onChange={(e) => write(e.target.value)}
                required
              />
              <button disabled={saving || !name.trim()} className="primary">
                {selected.length > 1 ? "Group & save" : "Save name"}
              </button>
              {selected.length === 1 &&
                rows.some((t) => t.label !== t.original) && (
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => save(rows)}
                  >
                    {rows.length === 1 ? "Remove name" : "Ungroup all"}
                  </button>
                )}
            </div>
            {rows.length > 1 && (
              <details>
                <summary>Review original tracks</summary>
                {rows.map((row) => (
                  <div key={row.id} className="row">
                    <span>
                      {row.original} · {row.count} clips
                    </span>
                    {(groups.get(row.group_id)?.length ?? 0) > 1 && (
                      <button
                        className="end"
                        type="button"
                        disabled={saving}
                        onClick={() => save([row])}
                      >
                        Detach {row.original}
                      </button>
                    )}
                  </div>
                ))}
              </details>
            )}
            {selected.length === 1 &&
              (confirmRemove ? (
                <div
                  className="group-remove"
                  role="group"
                  aria-label="Confirm group removal"
                >
                  <p>
                    Remove {rows[0].label} and{" "}
                    {rows.reduce((n, t) => n + t.count, 0)} indexed{" "}
                    {kind === "voice" ? "speech turns" : "face appearances"}{" "}
                    from this recording? This deletes the group and its label
                    history. The original media, captions and saved masks
                    remain. Running this analysis again can detect these tracks
                    again.
                  </p>
                  <div className="row">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => askRemoval(false)}
                    >
                      Keep group
                    </button>
                    <button type="button" disabled={saving} onClick={remove}>
                      Confirm removal
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => askRemoval(true)}
                >
                  Remove indexed group
                </button>
              ))}
            {problem && (
              <p role="alert">
                {problem}{" "}
                <button
                  type="button"
                  onClick={() => {
                    choose([]);
                    filter("");
                    reload();
                  }}
                >
                  Refresh
                </button>
              </p>
            )}
          </form>
        )}
      </>
    );
  }
  return { panel, controls, choose, groups, organizing: editor.open };
}
