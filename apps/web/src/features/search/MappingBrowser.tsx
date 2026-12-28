import { useEffect, useRef, useState } from "react";
import {
  AudioLines,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Expand,
  Layers3,
  Merge,
  MoveUpRight,
  Pencil,
  ScanFace,
  Search,
  Sparkles,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { post, RequestError, type Client } from "../../api/client";
import { useInvalidateResults, useViewState } from "../../app/ViewHistory";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
import { Clip } from "./Clip";
import { labelTracks, type Track } from "./TrackGroups";
import { nameKey, TrackName, useTrackNames } from "./TrackName";
import { useNameMatches } from "./NameMatches";
import type { TrackPage, Hit } from "./Tracks";
import "./mapping.css";

export type MappingProps = {
  page?: TrackPage;
  error: boolean;
  offset: number;
  move: (offset: number) => void;
  method?: string;
  open: (id?: string) => void;
  root: string;
};
type Kind = "face" | "voice";
type Edit = {
  rows: Track[];
  action: "name" | "delete" | "move" | "merge" | "zoom";
  hit?: Hit;
  single?: boolean;
};
type Props = MappingProps & {
  api: Client;
  video: string;
  kind: Kind;
  tracks: Track[];
  groups: Map<string, Track[]>;
  reload: () => void;
  run?: () => void;
  busy: boolean;
  problem: string;
  status: string;
  suggest: () => void;
  manage: () => void;
};
type Sample = { start_ms: number; end_ms?: number; box?: number[] };
const count = (rows: Track[]) => rows.reduce((n, t) => n + t.count, 0);
const named = (t: Track) => t.label !== t.original;
const version = ({ id, revision }: Track) => ({ id, revision });
const editable = (rows: Track[]) => rows.every((t) => t.state === "estimated");
export function Pager({
  offset,
  more,
  move,
  size = 24,
}: {
  offset: number;
  more: boolean;
  move: (n: number) => void;
  size?: number;
}) {
  if (!offset && !more) return null;
  return (
    <div className="map-pager row">
      <button
        disabled={!offset}
        onClick={() => move(Math.max(0, offset - size))}
      >
        <ChevronLeft size={15} />
        Previous
      </button>
      Page {1 + offset / size}
      <button disabled={!more} onClick={() => move(offset + size)}>
        Next
        <ChevronRight size={15} />
      </button>
    </div>
  );
}
function useSamples(api: Client, base: string, tracks: Track[]) {
  const ids = tracks
    .filter((t) => t.state === "estimated")
    .map((t) => t.id)
    .join(",");
  const previews = tracks.map((t) => t.preview_fragment ?? "").join(",");
  const [samples, set] = useState<Record<string, Sample>>({});
  useEffect(() => {
    const controller = new AbortController();
    set({});
    if (ids)
      api<Record<string, Sample>>(base + "/samples", {
        ...post({ ids: ids.split(",") }),
        signal: controller.signal,
      })
        .then((result) => {
          if (!controller.signal.aborted) set(result);
        })
        .catch(() => {});
    return () => controller.abort();
  }, [api, base, ids, previews]);
  return samples;
}
function Face({
  api,
  video,
  track,
  sample,
}: {
  api: Client;
  video: string;
  track: Track;
  sample?: Sample;
}) {
  return (
    <span className="map-face">
      {sample?.box ? (
        <Preview
          api={api}
          video={video}
          at={sample.start_ms}
          box={sample.box}
          crop
        />
      ) : (
        <ScanFace aria-label={"No preview for " + track.label} size={32} />
      )}
    </span>
  );
}
function Actions({
  rows,
  hit,
  edit,
  cluster = false,
}: {
  rows: Track[];
  hit?: Hit;
  edit: (item: Edit) => void;
  cluster?: boolean;
}) {
  if (!editable(rows)) return <small>Uncertain</small>;
  const common = { rows, hit, single: !cluster };
  return (
    <div className="map-actions">
      <button
        title={hit ? "Rename this segment only" : "Rename"}
        aria-label={(hit ? "Rename segment of " : "Rename ") + rows[0].label}
        onClick={() => edit({ ...common, action: "name" })}
      >
        <Pencil size={16} />
      </button>
      <button
        title={cluster ? "Merge clusters" : "Move to cluster"}
        aria-label={(cluster ? "Merge " : "Move ") + rows[0].label}
        onClick={() => edit({ ...common, action: cluster ? "merge" : "move" })}
      >
        {cluster ? <Merge size={17} /> : <MoveUpRight size={17} />}
      </button>
      <button
        title={cluster ? "Delete cluster" : "Delete"}
        aria-label={"Delete " + rows[0].label}
        onClick={() => edit({ ...common, action: "delete" })}
      >
        <Trash2 size={16} />
      </button>
    </div>
  );
}
type CollectionProps = {
  api: Client;
  video: string;
  base: string;
  groups: Props["groups"];
  edit: (e: Edit) => void;
  open: (id?: string) => void;
};
function Faces({ items, ...props }: CollectionProps & { items: Track[] }) {
  const { api, base, video, edit } = props;
  const samples = useSamples(api, base, items);
  return (
    <div className="map-faces">
      {items.map((track) => (
        <article key={track.id}>
          <button
            className="map-portrait"
            title={track.original}
            aria-label={"Label " + track.original}
            disabled={track.state !== "estimated"}
            onClick={() =>
              edit({ rows: [track], action: "name", single: true })
            }
          >
            <Face
              api={api}
              video={video}
              track={track}
              sample={samples[track.id]}
            />
            {named(track) ? (
              <strong className="map-name">{track.label}</strong>
            ) : (
              <time>{(track.first_ms / 1000).toFixed(1)}s</time>
            )}
            <small>{track.original}</small>
          </button>
          <div className="map-actions">
            <button
              aria-label={"Zoom " + track.original}
              title="Zoom"
              onClick={() => edit({ rows: [track], action: "zoom" })}
            >
              <Expand size={15} />
            </button>
            <Actions rows={[track]} edit={edit} />
          </div>
        </article>
      ))}
    </div>
  );
}
function Voices({
  api,
  page,
  tracks,
  groups,
  open,
  edit,
}: {
  api: Client;
  page: TrackPage;
  tracks: Track[];
  groups: Props["groups"];
  open: MappingProps["open"];
  edit: CollectionProps["edit"];
}) {
  const byId = new Map(tracks.map((t) => [t.id, t]));
  return (
    <div className="map-table">
      <table aria-label="Voice segments">
        <thead>
          <tr>
            {[
              "Media",
              "Time Range",
              "Voice group",
              "Name",
              "Audio",
              "Actions",
            ].map((title) => (
              <th key={title}>{title}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {page.items.map((hit) => {
            const row = byId.get(hit.id);
            if (!row) return null;
            // Include every member, even those on another page of clips.
            const group = row.state === "estimated" && groups.get(row.group_id);
            return (
              <tr key={hit.fragment_id}>
                <td title={hit.title}>{hit.title}</td>
                <td>
                  <time>
                    {formatElapsed(hit.start_ms)} – {formatElapsed(hit.end_ms)}
                  </time>
                </td>
                <td>
                  {group ? (
                    <button
                      className="map-id"
                      title={row.original + " · " + row.id}
                      onClick={() => open(row.group_id)}
                    >
                      {group[0].original}
                    </button>
                  ) : (
                    <small>Unassigned</small>
                  )}
                </td>
                <td>
                  {group ? (
                    <button
                      className="voice-name"
                      title="Name all clips in this voice group"
                      onClick={() => edit({ action: "name", rows: group })}
                    >
                      <Pencil size={14} aria-hidden="true" />
                      {named(group[0]) ? group[0].label : "Name voice"}
                    </button>
                  ) : (
                    <small>{hit.overlap ? "Overlap" : "Unnamed"}</small>
                  )}
                </td>
                <td>
                  <Clip api={api} hit={hit} channel="tracks" />
                </td>
                <td>
                  <Actions rows={[row]} hit={hit} edit={edit} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
function Members({
  rows,
  kind,
  ...props
}: CollectionProps & { rows: Track[]; kind: Kind }) {
  const [offset, move] = useState(0);
  const [page, set] = useState<TrackPage>();
  const [failed, fail] = useState(false);
  const { api, video } = props;
  const group = rows[0].group_id;
  useEffect(() => {
    if (kind !== "voice") return;
    const ac = new AbortController();
    set(undefined);
    fail(false);
    api<{ tracks: TrackPage }>("/search", {
      ...post({
        query: "voice",
        limit: 12,
        offset,
        filters: { group_id: group, video_ids: [video], channels: ["voice"] },
      }),
      signal: ac.signal,
    })
      .then((data) => {
        if (!ac.signal.aborted) set(data.tracks);
      })
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [api, video, kind, rows, group, offset]);
  return (
    <div className="map-members">
      {kind === "face" ? (
        <>
          <Faces {...props} items={rows.slice(offset, offset + 24)} />
          <Pager offset={offset} more={offset + 24 < rows.length} move={move} />
        </>
      ) : failed ? (
        <p role="alert">
          Unable to load segments. Close and reopen the cluster.
        </p>
      ) : page ? (
        <>
          <Voices {...props} page={page} tracks={rows} />
          <Pager offset={offset} more={page.more} size={12} move={move} />
        </>
      ) : (
        <p role="status">Loading segments…</p>
      )}
    </div>
  );
}
function Clusters({
  rows,
  kind,
  stars,
  star,
  ...props
}: CollectionProps & {
  rows: Track[][];
  kind: Kind;
  stars: string[];
  star: (id: string) => void;
}) {
  const [expanded, toggle] = useState<string[]>([]);
  const { api, video, base, edit, open } = props;
  // Reserve one preview per group before spending the rest of the page's
  // 24-sample budget on the extra portraits.
  const leads = rows.map((group) => group[0]);
  const samples = useSamples(
    api,
    base,
    kind === "face"
      ? leads.concat(rows.flatMap((group) => group.slice(1, 3))).slice(0, 24)
      : leads,
  );
  return (
    <div className="map-clusters">
      {rows.map((group) => {
        const first = group[0],
          id = first.group_id;
        const on = expanded.includes(id),
          sample = samples[first.id];
        const favorite = stars.includes(id);
        return (
          <article key={id}>
            <div className="map-cluster-bar">
              <button
                className="map-expand"
                aria-expanded={on}
                onClick={() =>
                  toggle(
                    on
                      ? expanded.filter((key) => key !== id)
                      : [...expanded, id],
                  )
                }
              >
                <span
                  className={
                    kind === "face" && group.length > 1
                      ? "map-avatar fan"
                      : "map-avatar"
                  }
                  aria-hidden="true"
                >
                  {kind === "face" ? (
                    group
                      .slice(0, 3)
                      .map((track) => (
                        <Face
                          key={track.id}
                          api={api}
                          video={video}
                          track={track}
                          sample={samples[track.id]}
                        />
                      ))
                  ) : (
                    <AudioLines size={24} />
                  )}
                  <b>{kind === "face" ? group.length : count(group)}</b>
                </span>
                <span>
                  {named(first) ? (
                    <strong className="map-name">{first.label}</strong>
                  ) : (
                    <strong>{first.label}</strong>
                  )}
                  <small>
                    {kind === "face"
                      ? group.length + " face tracks"
                      : count(group) +
                        " segment" +
                        (count(group) === 1 ? "" : "s")}
                  </small>
                </span>
                {on ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
              </button>
              {kind === "face" ? (
                <button
                  className="map-star"
                  aria-pressed={favorite}
                  title={favorite ? "Remove Main" : "Mark as Main Character"}
                  onClick={() => star(id)}
                >
                  <Star size={17} fill={favorite ? "currentColor" : "none"} />
                </button>
              ) : sample?.end_ms ? (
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
              ) : null}
              <Actions rows={group} edit={edit} cluster />
              <button className="map-clips" onClick={() => open(id)}>
                View clips
              </button>
            </div>
            {on && <Members {...props} rows={group} kind={kind} />}
          </article>
        );
      })}
    </div>
  );
}
export function MappingDialog({
  api,
  video,
  base,
  kind,
  item,
  groups,
  close,
  finish,
  open,
}: Pick<Props, "api" | "video" | "kind" | "groups"> & {
  open?: MappingProps["open"];
  base: string;
  item: Edit;
  close: () => void;
  finish: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const invalidateResults = useInvalidateResults();
  const { action, rows, single, hit } = item;
  const first = rows[0];
  const [value, set] = useState(named(first) ? first.label : "");
  const [target, choose] = useState("");
  const [saving, wait] = useState(false);
  const [error, fail] = useState("");
  const samples = useSamples(api, base, action === "zoom" ? rows : []);
  const noun = kind === "face" ? "Face" : "Voice";
  const move = action === "move" || action === "merge";
  const title =
    action === "name"
      ? single
        ? kind === "face"
          ? "Label Face"
          : "Name this segment"
        : kind === "voice"
          ? named(first)
            ? "Rename voice"
            : "Name voice"
          : "Rename " + noun + " Cluster"
      : action === "delete"
        ? "Delete " +
          (single ? (hit ? "voice segment" : "face") : "cluster") +
          "?"
        : action === "merge"
          ? "Merge " + noun + " Cluster"
          : action === "zoom"
            ? first.label
            : "Move " + noun + " to Cluster";
  const targets = [...groups.values()]
    .filter((m) => editable(m) && m[0].group_id !== first.group_id)
    .sort(
      (a, b) =>
        Number(named(b[0])) - Number(named(a[0])) || count(b) - count(a),
    );
  const suggestions = useTrackNames(
    api,
    video,
    kind,
    groups,
    action === "name" || target === "new",
  );
  const mergeTargets = targets.filter((m) => named(m[0]));
  const matchingGroup = mergeTargets.find(
    ([t]) => nameKey(t.label) === nameKey(value),
  );
  const wholeGroup =
    action === "name" &&
    !matchingGroup &&
    (!single ||
      (groups.get(first.group_id)?.length === 1 &&
        (!hit || first.count === 1)));
  const otherVideos = useNameMatches(
    api,
    video,
    kind,
    rows,
    value,
    wholeGroup,
    saving,
  );
  const options = move
    ? suggestions
    : [
        ...suggestions,
        ...mergeTargets.map(([t]) => ({
          name: t.label,
          source: kind === "face" ? "Merge faces" : "Merge voices",
        })),
      ];
  useEffect(() => {
    const node = ref.current!;
    node.showModal();
    return () => node.close();
  }, []);
  async function save() {
    if (saving || otherVideos.running) return;
    wait(true);
    fail("");
    try {
      if (action === "delete") {
        if (single)
          await api(
            base + "/remove-member",
            post({
              member: version(first),
              fragment_id: hit?.fragment_id,
              decision: "remove_indexed_member",
            }),
          );
        else
          await api(
            base + "/remove",
            post({
              group_id: first.group_id,
              members: rows.map(version),
              decision: "remove_indexed_group",
            }),
          );
      } else {
        const label = value.trim();
        const dest = move
          ? targets.find((m) => m[0].group_id === target)
          : matchingGroup;
        if (wholeGroup && otherVideos.count) {
          await otherVideos.confirm();
        } else if (wholeGroup) {
          await labelTracks(api, video, kind, rows, label);
        } else {
          const selection = rows.map((row) => ({
            ...version(row),
            ...(hit ? { fragments: [hit.fragment_id] } : {}),
          }));
          await api(
            base + "/clusters",
            post({
              selection,
              ...(dest
                ? {
                    action: "move",
                    destination: dest[0].group_id,
                    target: dest.map(version),
                  }
                : { action: "create", ...(label ? { label } : {}) }),
            }),
          );
        }
      }
      invalidateResults();
      finish();
    } catch (e) {
      fail(
        e instanceof RequestError && e.status === 409
          ? "The grouping changed. Close this dialog and refresh."
          : e instanceof RequestError && e.status === 422
            ? "Use a unique name and check the selection."
            : "Unable to save this edit. Refresh the recording and check the running API.",
      );
    } finally {
      wait(false);
    }
  }
  const matches = action === "name" && !!matchingGroup;
  return (
    <dialog
      ref={ref}
      className={"map-dialog" + (otherVideos.panel ? " with-matches" : "")}
      aria-labelledby="mapping-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!saving) close();
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <header className="row">
          <h2 id="mapping-title">{title}</h2>
          <button
            type="button"
            className="end"
            disabled={saving}
            aria-label="Close dialog"
            onClick={close}
          >
            <X size={17} />
          </button>
        </header>
        {action === "zoom" ? (
          <>
            <Face
              api={api}
              video={video}
              track={first}
              sample={samples[first.id]}
            />
            <button
              type="button"
              onClick={() => {
                close();
                open?.(first.group_id);
              }}
            >
              View clips
            </button>
          </>
        ) : (
          <>
            {action === "delete" ? (
              <p>
                Remove{" "}
                {hit
                  ? "this segment"
                  : single
                    ? first.original
                    : "all " + count(rows) + " clips in " + first.label}{" "}
                from this recording’s index? This cannot be undone. The original
                media stays on disk.
              </p>
            ) : (
              <>
                {move && (
                  <label>
                    Destination cluster
                    <select
                      value={target}
                      onChange={(e) => {
                        choose(e.target.value);
                        set("");
                      }}
                      required
                    >
                      <option value="">Choose a cluster</option>
                      {single && (
                        <option value="new">+ Create New Cluster</option>
                      )}
                      {targets.map((m) => (
                        <option key={m[0].group_id} value={m[0].group_id}>
                          {m[0].label} · {count(m)} clips
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {(!move || target === "new") && (
                  <>
                    {kind === "voice" && action === "name" && (
                      <p>
                        {single
                          ? "This change applies to this segment only."
                          : `This name applies to ${count(rows)} ${count(rows) === 1 ? "clip" : "clips"} in this recording.`}
                      </p>
                    )}
                    <label htmlFor="mapping-name">
                      {kind === "face" ? "Name" : "Speaker Name"}
                    </label>
                    <TrackName
                      id="mapping-name"
                      autoFocus
                      required={!move}
                      placeholder="Enter or select name"
                      value={value}
                      change={set}
                      options={options}
                      disabled={saving}
                    />
                    {matches && (
                      <p>
                        This name already exists. Saving will merge the
                        selection into {value.trim()}.
                      </p>
                    )}
                    {otherVideos.panel}
                  </>
                )}
              </>
            )}
            {error && <p role="alert">{error}</p>}
            <footer className="row">
              <button type="button" disabled={saving} onClick={close}>
                Cancel
              </button>
              <button
                className={action === "delete" ? "map-danger" : "primary"}
                disabled={
                  saving ||
                  otherVideos.running ||
                  (action === "name" && !value.trim()) ||
                  (move && !target)
                }
              >
                {saving
                  ? "Saving…"
                  : action === "delete"
                    ? "Delete"
                    : action === "merge" || matches
                      ? "Merge"
                      : move
                        ? "Move"
                        : otherVideos.count
                          ? "Save in " + (1 + otherVideos.count) + " videos"
                          : "Save"}
              </button>
            </footer>
          </>
        )}
      </form>
    </dialog>
  );
}
export function MappingBrowser(props: Props) {
  const {
    kind,
    video,
    api,
    groups,
    tracks,
    run,
    busy,
    status,
    problem,
    page,
    error,
    offset,
    move,
    open,
    method,
  } = props;
  const face = kind === "face";
  const base = "/videos/" + video + "/tracks/" + kind;
  const key = "Mapping." + kind + video;
  const [view, set] = useViewState(key + ".tab", face ? "clusters" : "all");
  const estimated = face
    ? 0
    : tracks.filter((t) => t.state === "estimated").length;
  const unassigned = face
    ? 0
    : count(tracks.filter((t) => t.state !== "estimated"));
  const singles = [...groups.values()].filter(
    (group) => group.length === 1,
  ).length;
  const repeated = groups.size - singles;
  const tab = face && view === "clusters" && !repeated ? "singles" : view;
  const [query, search] = useViewState(key + ".query", "");
  const [index, go] = useViewState(key + ".index", 0);
  const [stars, pin] = useViewState<string[]>(key + ".stars", []);
  const [item, edit] = useState<Edit>();
  const [notice, report] = useState("");
  const names = tracks.filter(named).length;
  const tabs = face
    ? ([
        ["clusters", "Grouped", repeated],
        ["singles", "Single tracks", singles],
        ["all", "All tracks", tracks.length],
        ["unresolved", "Unresolved", tracks.length - names],
        ["named", "Named", names],
      ] as const)
    : ([
        ["all", "All Segments", count(tracks)],
        ["clusters", "Clusters", groups.size],
      ] as const);
  const q = query.trim().toLowerCase();
  const matches = (t: Track) =>
    !q ||
    [t.label, t.original, t.id, t.group_id].some((s) =>
      s.toLowerCase().includes(q),
    );
  const filtered = tracks.filter(
    (t) =>
      matches(t) &&
      (tab !== "singles" || groups.get(t.group_id)?.length === 1) &&
      (tab === "named" ? named(t) : tab === "unresolved" ? !named(t) : true),
  );
  const clusters = [...groups.values()]
    .filter((m) => (!face || m.length > 1) && m.some(matches))
    .sort(
      (a, b) =>
        Number(stars.includes(b[0].group_id)) -
          Number(stars.includes(a[0].group_id)) ||
        Number(named(b[0])) - Number(named(a[0])) ||
        count(b) - count(a),
    );
  const total = tab === "clusters" ? clusters.length : filtered.length;
  const start = Math.min(index, Math.max(0, Math.ceil(total / 24) - 1) * 24);
  const common = { api, video, base, edit, open, groups };
  const model = face
    ? method === "face_query_decompose"
      ? "ArcFace + HDBSCAN · EdgeFace + SFace"
      : method === "face_dbscan_edge"
        ? "SFace + DBSCAN + EdgeFace Base"
        : method === "face_dbscan"
          ? "SFace + DBSCAN"
          : null
    : method === "hybrid"
      ? "Pyannote 3.0 + ERes2Net + WeSpeaker"
      : method === "main"
        ? "Pyannote 3.1 + WeSpeaker"
        : method === "wespeaker"
          ? "Pyannote 3.0 + WeSpeaker (ONNX)"
          : method === "eres2net"
            ? "Pyannote 3.0 + 3D-Speaker"
            : null;
  return (
    <section
      className="mapping"
      aria-label={face ? "Face Gallery" : "Voice Intelligence"}
    >
      <div className="row map-title">
        <h2>{face ? "Face Gallery" : "Voice Intelligence"}</h2>
        {run && (
          <button
            className="map-run"
            disabled={busy}
            onClick={() => {
              report("");
              set("clusters");
              search("");
              go(0);
              void run();
            }}
          >
            <Sparkles size={16} />
            {busy ? "Clustering…" : face ? "Cluster Faces" : "Cluster Voices"}
          </button>
        )}
        {groups.size > 1 && (
          <button
            className="map-suggest"
            disabled={busy}
            onClick={props.suggest}
          >
            <Sparkles size={15} />
            Suggest {kind} groups
          </button>
        )}
        <button className="end" onClick={() => open()}>
          Clip details
        </button>
        <button onClick={props.manage}>
          <Layers3 size={16} />
          Manage clusters
        </button>
      </div>
      <p>
        {face
          ? tracks.length +
            " face tracks. " +
            (tracks.length - singles) +
            " in " +
            repeated +
            (repeated === 1 ? " group" : " groups") +
            " · " +
            singles +
            " single. A person may appear in several tracks."
          : `${estimated} ${estimated === 1 ? "track" : "tracks"} in ${groups.size} voice ${groups.size === 1 ? "group" : "groups"}. ${unassigned} unassigned ${unassigned === 1 ? "segment" : "segments"}. One speaker may have several groups.`}{" "}
        {model && <span>Current models · {model}</span>}
      </p>
      {problem && (
        <p className="cluster-feedback" role="alert">
          {problem}
        </p>
      )}
      {(notice || status) && (
        <p className="cluster-feedback" role="status">
          {notice || status}
        </p>
      )}
      <div className="map-tools">
        <div
          className="map-tabs"
          role="group"
          aria-label={face ? "Face views" : "Voice views"}
        >
          {tabs.map(([id, title, n]) => (
            <button
              key={id}
              aria-pressed={tab === id}
              disabled={face && id === "clusters" && !repeated}
              onClick={() => {
                set(id);
                go(0);
                move(0);
              }}
            >
              {title} ({n})
            </button>
          ))}
        </div>
        {(face || tab === "clusters") && (
          <label>
            <Search size={16} />
            <input
              type="search"
              aria-label="Search names and IDs"
              placeholder="Search…"
              value={query}
              onChange={(e) => {
                search(e.target.value);
                go(0);
              }}
            />
          </label>
        )}
      </div>
      {!face && tab === "all" ? (
        error ? (
          <p role="alert">Unable to load segments.</p>
        ) : page ? (
          <>
            <Voices {...common} tracks={tracks} page={page} />
            <Pager offset={offset} move={move} size={12} more={page.more} />
          </>
        ) : (
          <p role="status">Loading segments…</p>
        )
      ) : (
        <>
          {total === 0 ? (
            <p role="status">No matches in this view.</p>
          ) : tab === "clusters" ? (
            <Clusters
              {...common}
              rows={clusters.slice(start, start + 24)}
              kind={kind}
              stars={stars}
              star={(id) =>
                pin(
                  stars.includes(id)
                    ? stars.filter((s) => s !== id)
                    : [...stars, id],
                )
              }
            />
          ) : (
            <Faces {...common} items={filtered.slice(start, start + 24)} />
          )}
          <Pager offset={start} more={start + 24 < total} move={go} />
        </>
      )}
      {item && (
        <MappingDialog
          {...props}
          item={item}
          base={base}
          close={() => edit(undefined)}
          finish={() => {
            report(
              item.action === "delete"
                ? "Removed from the index."
                : "Changes saved.",
            );
            edit(undefined);
            props.reload();
            if (item.action === "delete") move(0);
          }}
        />
      )}
    </section>
  );
}
