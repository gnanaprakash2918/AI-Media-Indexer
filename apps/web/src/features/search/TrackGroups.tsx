import { useViewState } from "../../app/ViewHistory";
import { Preview } from "../library/Preview";
import { Clip } from "./Clip";
import { useEffect, useMemo, useRef, useState } from "react";
import { MappingBrowser, type MappingProps } from "./MappingBrowser";
import { useClusterEditor } from "./ClusterEditor";
import { TrackName, useTrackNames } from "./TrackName";
import {
  ScanFace,
  AudioLines,
  Tags,
  X,
  Layers3,
  Plus,
  Sparkles,
  Star,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { comparisonProblem, withComparisonSlot } from "./comparison";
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
  automatic?: boolean;
  preview_fragment?: string;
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

export function cluster(tracks: Track[], kind: Kind) {
  const groups = new Map<string, Track[]>();
  for (const row of tracks) {
    // Unassigned turns remain playable in All Segments. They are not speakers.
    if (kind === "voice" && row.state !== "estimated") continue;
    const group = groups.get(row.group_id);
    if (group && row.preview_fragment) group.unshift(row);
    else if (group) group.push(row);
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
  groupingAvailable: boolean,
  reviewMatches: () => void,
  clearMatches: () => void,
) {
  const groups = useMemo(() => cluster(tracks, kind), [tracks, kind]);
  const [selected, pick] = useViewState<string[]>(
    "TrackGroups.selected" + kind + video,
    [],
  );
  const [name, write] = useViewState("TrackGroups.name" + kind + video, "");
  const [query, search] = useViewState("TrackGroups.query" + kind + video, "");
  const [confirmRemove, askRemoval] = useState(false);
  const [grouping, comparing] = useState(false);
  const pendingGroup = useRef<AbortController | null>(null);
  useEffect(() => () => pendingGroup.current?.abort(), []);
  const [groupError, showError] = useState("");
  const [groupMessage, inform] = useState("");
  const [saving, wait] = useState(false);
  const [problem, fail] = useState("");
  const [previewProblem, setPreviewProblem] = useState<string>();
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
  const suggestions = useTrackNames(
    api,
    video,
    kind,
    groups,
    editor.open || rows.length > 0,
  );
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
    overlap?: boolean;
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
    const selectedPreview = first.preview_fragment === hit.fragment_id;
    async function usePreview() {
      if (saving || grouping) return;
      wait(true);
      setPreviewProblem(undefined);
      notify("");
      try {
        await api(
          "/videos/" + video + "/tracks/" + kind + "/preview",
          post({
            group_id: id,
            track_id: hit.id,
            fragment_id: hit.fragment_id,
            reset: selectedPreview,
          }),
        );
        notify(
          selectedPreview
            ? "Automatic preview restored."
            : "Group preview updated.",
        );
        reload();
      } catch (e) {
        setPreviewProblem(hit.fragment_id);
      } finally {
        wait(false);
      }
    }
    return (
      <>
        {clip}
        {!hit.overlap && (
          <button
            className="match-appearances"
            aria-pressed={selectedPreview}
            disabled={saving || grouping}
            onClick={usePreview}
            title={
              selectedPreview
                ? "Restore the automatic preview"
                : "Use this clip on the group card"
            }
          >
            <Star size={15} fill={selectedPreview ? "currentColor" : "none"} />
            {selectedPreview
              ? "Reset group preview"
              : kind === "face"
                ? "Use as group photo"
                : "Use as voice preview"}
          </button>
        )}
        {previewProblem === hit.fragment_id && (
          <small role="alert">
            Couldn’t save the group preview. Refresh the recording and try
            again.
          </small>
        )}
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
  function panel(
    current: string,
    filter: (id: string) => void,
    browser?: MappingProps,
  ) {
    const focused = groups.get(current);
    const eligible = [...groups.values()].filter((members) =>
      members.every((t) => t.state === "estimated"),
    );
    const automatic = eligible.filter((members) =>
      members.every((t) => t.revision === 0 || t.automatic),
    );
    const canRecheckFaces =
      kind === "face" && automatic.some((members) => members.length > 1);
    async function groupSimilar() {
      if (pendingGroup.current || saving) return;
      showError("");
      clearMatches();
      if (automatic.length < 2 && !canRecheckFaces) {
        inform(
          "Your edits are protected. Review suggested matches before merging.",
        );
        reviewMatches();
        return;
      }
      const abort = new AbortController();
      pendingGroup.current = abort;
      const options = {
        ...post({ decision: "reviewed_local_nonpersonal" }),
        signal: abort.signal,
      };
      comparing(true);
      inform("");
      try {
        const result = await withComparisonSlot(
          abort.signal,
          (busy) =>
            inform(busy ? "Waiting for another comparison to finish…" : ""),
          () =>
            api<{
              groups: number;
              members: number;
              separated?: number;
              model?: string;
              compared?: number;
              primary?: number;
            }>("/videos/" + video + "/tracks/" + kind + "/auto-group", options),
        );
        if (abort.signal.aborted) return;
        const message = [];
        if (result.model && result.compared !== undefined)
          message.push(
            result.model + " compared " + result.compared + " tracks.",
          );
        if (result.primary !== undefined)
          message.push(
            (result.model === "ArcFace + HDBSCAN"
              ? "HDBSCAN"
              : result.model === "ArcFace + average linkage"
                ? "Average linkage"
                : result.model === "ArcFace + gallery"
                  ? "Gallery matching"
                  : "DBSCAN") +
              " found " +
              result.primary +
              (result.primary === 1 ? " initial group." : " initial groups."),
          );
        if (result.groups)
          message.push(
            "Grouped " +
              result.members +
              " tracks into " +
              result.groups +
              (result.groups === 1 ? " cluster." : " clusters."),
          );
        if (result.separated)
          message.push(
            "Separated " +
              result.separated +
              (result.separated === 1 ? " track." : " tracks."),
          );
        if (kind === "face") {
          const eligibleCount = automatic.reduce(
            (total, group) => total + group.length,
            0,
          );
          const protectedCount = tracks.length - eligibleCount;
          if (protectedCount)
            message.push(
              "Kept " +
                protectedCount +
                (protectedCount === 1
                  ? " edited or protected track"
                  : " edited or protected tracks") +
                " unchanged.",
            );
          if (result.compared !== undefined && result.compared < eligibleCount)
            message.push(
              eligibleCount -
                result.compared +
                " without a usable face sample.",
            );
        }
        const changed = result.groups || result.separated;
        if (!changed)
          message.push(
            kind === "face"
              ? "No automatic groups changed."
              : "No additional matches were strong enough to group.",
          );
        inform(message.join(" "));
        if (changed) {
          filter("");
          reload();
        } else if (eligible.length > 1 && (!browser || kind !== "face")) {
          reviewMatches();
        }
      } catch (error) {
        if (!abort.signal.aborted) {
          inform("");
          const code =
            error instanceof RequestError ? " (HTTP " + error.status + ")" : "";
          showError(comparisonProblem(error, kind, true) + code);
        }
      } finally {
        pendingGroup.current = null;
        if (!abort.signal.aborted) comparing(false);
      }
    }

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
        inform("");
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
    if (browser)
      return (
        <MappingBrowser
          {...browser}
          api={api}
          video={video}
          kind={kind}
          tracks={tracks}
          groups={groups}
          reload={reload}
          run={
            groupingAvailable && (eligible.length > 1 || canRecheckFaces)
              ? groupSimilar
              : undefined
          }
          busy={grouping}
          status={groupMessage}
          problem={groupError}
          manage={() => {
            editor.begin();
            browser.open();
          }}
          suggest={reviewMatches}
        />
      );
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
            disabled={saving || editor.saving || grouping}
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
            onChange={(e) => {
              editor.firstPage();
              search(e.target.value);
            }}
          />
        </div>
        <div className="row group-navigation">
          <button aria-pressed={!current} onClick={() => filter("")}>
            All clips
          </button>
          {!editor.open && !rows.length && (
            <>
              {focused?.[0]?.state === "estimated" && (
                <>
                  <button
                    disabled={grouping}
                    onClick={() => choose([current], true)}
                  >
                    <Tags size={15} />{" "}
                    {focused[0].label === focused[0].original
                      ? "Name group"
                      : "Rename group"}
                  </button>
                  {groups.size > 1 && (
                    <button
                      disabled={grouping}
                      onClick={() => {
                        search("");
                        editor.addTo(current);
                        filter("");
                      }}
                    >
                      <Plus size={16} /> Add clips
                    </button>
                  )}
                </>
              )}
              {groupingAvailable &&
                (eligible.length > 1 || canRecheckFaces) && (
                  <button
                    className="end"
                    disabled={grouping}
                    onClick={groupSimilar}
                    title={
                      kind === "face"
                        ? "Recheck individual face tracks. Automatic groups may split or merge. Your manual edits stay in place."
                        : "Compare automatic groups and ungrouped tracks across this recording. Your manual edits stay in place."
                    }
                  >
                    <Sparkles size={16} />
                    {grouping ? "Comparing…" : "Group similar"}
                  </button>
                )}
            </>
          )}
        </div>
        {groupError && (
          <p role="alert" className="cluster-feedback">
            {groupError}
          </p>
        )}
        {groupMessage && (
          <p role="status" className="cluster-feedback">
            {groupMessage}
          </p>
        )}
        {!editor.open && (
          <>
            <div
              className="group-gallery"
              role="region"
              aria-label={kind === "face" ? "Face groups" : "Voice groups"}
            >
              {editor.visible.map(([id, items]) => {
                const first = items[0];
                const count = items.reduce((n, t) => n + t.count, 0);
                const sample = editor.samples[first.id];
                const automatic =
                  (items.length > 1 && items.some((t) => t.automatic)) ||
                  (kind === "voice" && first.revision === 0 && count > 1);
                return (
                  <article key={id} className={current === id ? "chosen" : ""}>
                    <button
                      aria-pressed={current === id}
                      onClick={() => filter(current === id ? "" : id)}
                    >
                      <span className="group-portrait">
                        {kind === "face" && sample?.box ? (
                          <Preview
                            api={api}
                            video={video}
                            at={sample.start_ms}
                            box={sample.box}
                            crop
                          />
                        ) : kind === "face" ? (
                          <ScanFace size={26} />
                        ) : (
                          <AudioLines size={26} />
                        )}
                      </span>
                      <strong dir="auto">{first.label}</strong>
                      <small>
                        {count} {count === 1 ? "clip" : "clips"}
                      </small>
                      {automatic && (
                        <small className="auto-label">
                          <Sparkles size={12} /> Auto
                        </small>
                      )}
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
                  </article>
                );
              })}
              {!filtered.length && <small>No matching groups</small>}
            </div>
            {filtered.length > 24 && (
              <div className="row">
                <button disabled={!editor.offset} onClick={editor.previous}>
                  <ChevronLeft size={15} /> Previous groups
                </button>
                <small>
                  {editor.offset / 24 + 1} / {Math.ceil(filtered.length / 24)}
                </small>
                <button
                  disabled={editor.offset + 24 >= filtered.length}
                  onClick={editor.next}
                >
                  Next groups <ChevronRight size={15} />
                </button>
              </div>
            )}
          </>
        )}
        {editor.panel(current, filter, suggestions)}
        {!rows.length && !editor.open && (
          <small>
            Select a group to name it or add clips. Use Manage clusters to merge
            groups, move clips or separate a match.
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
              <TrackName
                ref={entry}
                aria-label="Group name"
                placeholder={kind === "face" ? "Face name" : "Voice name"}
                value={name}
                change={write}
                options={suggestions}
                disabled={saving}
                required
              />
              <button disabled={saving || !name.trim()} className="primary">
                {selected.length > 1 ? "Group & save" : "Save name"}
              </button>
              {selected.length === 1 &&
                (rows.length > 1 ||
                  rows.some((t) => t.label !== t.original)) && (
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
