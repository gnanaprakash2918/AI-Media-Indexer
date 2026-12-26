import { RecordingAccess, RecordingShelf } from "../library/RecordingShelf";
import { useViewState } from "../../app/ViewHistory";
import { ranked } from "./resultOrder";
import { ObjectLookup } from "../search/ObjectLookup";
import "./tracks.css";
import { TrackIdentity } from "./TrackIdentity";
import { NameSources } from "./NameMatches";
import { Layers3, Scissors, ScanLine } from "lucide-react";
import { useContext, useEffect, useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import {
  AudioLines,
  ScanFace,
  ShieldCheck,
  ArrowUpRight,
  Search,
} from "lucide-react";
import { comparisonProblem, withComparisonSlot } from "./comparison";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { Preview } from "../library/Preview";
import { Clip, ClipLink } from "./Clip";
import { EvidenceScore, type Explanation } from "./EvidenceScore";
import type { ToolProps } from "../tools/RecordingTool";

type Kind = "voice" | "face";
import { useGroups, type Track } from "./TrackGroups";
export type Source = {
  video_id: string;
  title: string;
  duration_ms: number;
  job: { id: string; state: string } | null;
  tracks: Track[];
};
type Catalog = {
  available: boolean;
  grouping_available?: boolean;
  grouping_method?: string;
  items: Source[];
};
export type Hit = {
  explanation?: Explanation;
  id: string;
  fragment_id: string;
  original?: string;
  state: string;
  group_id: string;
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  label: string;
  kind: Kind | "mask" | "scene" | "ocr" | "sound" | "object";
  overlap: boolean;
  excerpt?: string;
  box?: { xyxy: number[] };
};
export type TrackPage = { items: Hit[]; more: boolean };
const active = ["ready", "retry_wait", "running"];
export const indexingTracks = (item: Source) =>
  !!item.job && active.includes(item.job.state);

export function Tracks({ api, root }: ToolProps) {
  const [params, set] = useSearchParams();
  const kind = params.get("kind") === "voice" ? "voice" : "face";
  const source = params.get("source");
  function change(next: Kind, video?: string | null) {
    set({
      kind: next,
      ...(video ? { source: video } : {}),
      ...(params.get("view") === "clips" ? { view: "clips" } : {}),
    });
  }
  return (
    <section className="people">
      <div className="row track-tabs">
        <h1>Faces &amp; voices</h1>
        <button
          aria-pressed={kind === "face"}
          onClick={() => change("face", source)}
        >
          <ScanFace size={19} />
          Faces
        </button>
        <button
          aria-pressed={kind === "voice"}
          onClick={() => change("voice", source)}
        >
          <AudioLines size={19} />
          Voices
        </button>
      </div>
      <Collection
        key={kind}
        api={api}
        root={root}
        kind={kind}
        source={source}
        choose={(v) => change(kind, v)}
      />
    </section>
  );
}

export function useTrackCatalog(api: Client, kind: Kind) {
  const { generation } = useContext(RecordingAccess);
  const [catalog, setCatalog] = useState<Catalog>();
  const [error, fail] = useState(false);
  const [attempt, refresh] = useState(0);
  useEffect(() => {
    const ac = new AbortController();
    let id: number | undefined;
    async function load() {
      try {
        const result = await api<Catalog>("/tracks/" + kind, {
          signal: ac.signal,
        });
        if (ac.signal.aborted) return;
        setCatalog(result);
        fail(false);
        if (result.items.some(indexingTracks))
          id = window.setTimeout(load, 1600);
      } catch {
        if (!ac.signal.aborted) {
          fail(true);
          setCatalog(undefined);
        }
      }
    }
    load();
    return () => {
      ac.abort();
      clearTimeout(id);
    };
  }, [api, kind, attempt, generation]);
  return { catalog, error, reload: () => refresh((n) => n + 1) };
}

function Collection({
  api,
  root,
  kind,
  source,
  choose,
}: ToolProps & {
  kind: Kind;
  source: string | null;
  choose: (source: string) => void;
}) {
  const { catalog, error, reload } = useTrackCatalog(api, kind);
  const faces = kind === "face";
  if (error)
    return (
      <p role="alert">
        Unable to load recordings. <button onClick={reload}>Retry</button>
      </p>
    );
  if (!catalog) return <p role="status">Loading recordings…</p>;
  const selected = source
    ? catalog.items.find((v) => v.video_id === source)
    : catalog.items[0];
  return (
    <>
      <RecordingShelf
        api={api}
        root={root}
        source={selected?.video_id}
        items={catalog.items.map((v) => ({ ...v, id: v.video_id }))}
      />
      <section className="panel source-picker">
        <label>
          Recording
          <select
            value={selected?.video_id ?? ""}
            onChange={(e) => choose(e.target.value)}
          >
            {!selected && (
              <option value="" disabled>
                Choose a recording
              </option>
            )}
            {catalog.items.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.title} · {formatElapsed(v.duration_ms).slice(0, -4)}
              </option>
            ))}
          </select>
        </label>
        <small>
          {faces
            ? "Face tracking · YuNet · 5 samples/s"
            : "Speaker diarization"}
        </small>
        {selected ? (
          <IndexControl
            key={selected.video_id}
            api={api}
            root={root}
            kind={kind}
            source={selected}
            available={catalog.available}
            reload={reload}
          />
        ) : (
          <p role="status">
            {source
              ? "This recording is unavailable or has no matching stream."
              : "No reviewed " +
                (faces ? "videos" : "recordings with sound") +
                " available."}{" "}
            <Link to={root + "/import"}>Ingest media</Link>
          </p>
        )}
      </section>
      {selected && selected.tracks.length > 0 && (
        <NameSources.Provider
          value={catalog.grouping_available ? catalog.items : []}
        >
          <Diary
            key={selected.video_id + selected.job?.id + selected.job?.state}
            api={api}
            root={root}
            source={selected}
            groupingAvailable={catalog.grouping_available}
            groupingMethod={catalog.grouping_method}
            reload={reload}
            kind={kind}
          />
        </NameSources.Provider>
      )}
      <p className="track-note">
        <ShieldCheck size={17} /> Local analysis is limited to reviewed
        non-personal media. Automatic groups are estimates. Use local aliases
        only. Face visibility and voice similarity cannot establish who is
        speaking on screen.
      </p>
    </>
  );
}

function IndexControl({
  api,
  root,
  kind,
  source,
  available,
  reload,
}: ToolProps & {
  kind: Kind;
  source: Source;
  available: boolean;
  reload: () => void;
}) {
  const [confirm, show] = useState(false);
  const [busy, wait] = useState(false);
  const [error, fail] = useState(false);
  const { job } = source;
  const action = kind === "face" ? "Index faces" : "Separate voices";
  async function run() {
    fail(false);
    wait(true);
    try {
      await api(
        "/videos/" + source.video_id + "/tracks/" + kind,
        post({ decision: "reviewed_local_nonpersonal" }),
      );
      show(false);
      reload();
    } catch {
      fail(true);
    } finally {
      wait(false);
    }
  }
  if (job && [...active, "paused"].includes(job.state))
    return (
      <div role="status" className="row">
        {kind === "face" ? "Face tracking" : "Speaker diarization"} ·{" "}
        {job.state.replace("_", " ")}
        <Link to={root + "/jobs/" + job.id}>
          View job <ArrowUpRight size={15} />
        </Link>
      </div>
    );
  return (
    <>
      <div className="row">
        <span role="status">
          {!job && !source.tracks.length
            ? "Not indexed yet"
            : !job || job.state === "committed"
              ? source.tracks.length
                ? source.tracks.length +
                  " " +
                  (source.tracks.length === 1 ? "track" : "tracks") +
                  " · " +
                  source.tracks.reduce((n, t) => n + t.count, 0) +
                  " clips"
                : kind === "face"
                  ? "No faces detected in sampled frames."
                  : "No speech turns detected."
              : "Last run " + job.state}
        </span>
        {available ? (
          !confirm && (
            <button className="primary end" onClick={() => show(true)}>
              {job?.state === "committed" || source.tracks.length > 0
                ? "Run again"
                : action}
            </button>
          )
        ) : (
          <small>Local model missing. See the model setup guide.</small>
        )}
      </div>
      {confirm && (
        <section className="track-consent">
          <p>
            Only continue if you reviewed this recording and it contains no
            personal data. This analysis saves anonymous{" "}
            {kind === "face"
              ? "face positions and clip intervals"
              : "voice labels and speech intervals"}{" "}
            for local search. Similar tracks will be grouped automatically.{" "}
            {source.tracks.length > 0 &&
              "Running again replaces these tracks and clears their names and groups."}
          </p>
          <div className="row">
            <button disabled={busy} className="primary" onClick={run}>
              Approve {kind === "face" ? "face tracking" : "diarization"}
            </button>
            <button disabled={busy} onClick={() => show(false)}>
              Cancel
            </button>
          </div>
          {error && (
            <p role="alert">
              Could not start analysis. Check the recording, permissions and
              models.
            </p>
          )}
        </section>
      )}
    </>
  );
}

function Diary({
  api,
  root,
  source,
  kind,
  reload,
  groupingAvailable,
  groupingMethod,
}: ToolProps & {
  source: Source;
  kind: Kind;
  reload: () => void;
  groupingAvailable?: boolean;
  groupingMethod?: string;
}) {
  const [params, changeParams] = useSearchParams();
  const location = useLocation();
  const details = params.get("view") === "clips";
  function layout(clips: boolean) {
    if (clips === details) return;
    const next = new URLSearchParams(params);
    if (clips) next.set("view", "clips");
    else next.delete("view");
    changeParams(next, {
      replace: true,
      preventScrollReset: true,
      state: {
        ...location.state,
        viewKey: location.state?.viewKey ?? location.key,
      },
    });
  }
  const [anchor, compare] = useState<Hit | null>();
  const [scan, rescan] = useState(0);
  const windows = Array.from(
    new Set(source.tracks.map((t) => Math.floor(t.first_ms / 300000) * 300000)),
  );
  const [windowMs, chooseWindow] = useViewState<number | null>(
    "Tracks.windowMs" + kind + source.video_id,
    null,
  );
  const groups = useGroups(
    api,
    source.video_id,
    kind,
    source.tracks,
    reload,
    !!groupingAvailable,
    () => {
      layout(true);
      chooseWindow(null);
      rescan((n) => n + 1);
      compare(null);
      requestAnimationFrame(() =>
        document.querySelector<HTMLElement>(".group-suggestions")?.focus(),
      );
    },
    () => compare(undefined),
  );
  const [track, set] = useViewState(
    "Tracks.track" + kind + source.video_id,
    "",
  );
  useEffect(() => {
    if (groups.organizing) compare(undefined);
  }, [groups.organizing]);
  const [page, show] = useState<TrackPage>();
  const [text, write] = useViewState(
    "Tracks.text" + kind + source.video_id,
    "",
  );
  const [words, filter] = useViewState(
    "Tracks.words" + kind + source.video_id,
    "",
  );
  const [offset, move] = useViewState(
    "Tracks.offset" + kind + source.video_id,
    0,
  );
  const [error, fail] = useState(false);
  useEffect(() => {
    const abort = new AbortController();
    show(undefined);
    fail(false);
    api<{ tracks: TrackPage }>("/search", {
      ...post({
        query: kind + (details && words ? " with " + words : ""),
        limit: 12,
        offset,
        filters: {
          group_id: (details && track) || null,
          video_ids: [source.video_id],
          channels: [kind],
        },
      }),
      signal: abort.signal,
    })
      .then((data) => {
        if (!abort.signal.aborted) show(data.tracks);
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => abort.abort();
  }, [
    api,
    source.video_id,
    source.tracks,
    kind,
    offset,
    track,
    words,
    details,
  ]);
  return (
    <section>
      {groupingAvailable === undefined ? (
        <p role="status">
          This API predates automatic grouping. Restart the API and worker, then
          refresh this page.
        </p>
      ) : groupingAvailable && kind === "face" && !groupingMethod ? (
        <div role="status" className="row cluster-feedback">
          <span>
            This API uses older face grouping. After Jobs finish, restart the
            API and worker using RUN.md to recheck split groups.
          </span>
          <button onClick={reload}>Recheck API</button>
        </div>
      ) : (
        !groupingAvailable && (
          <p role="status">
            Automatic comparison is unavailable. You can still organize these
            tracks manually.
          </p>
        )
      )}
      {details && (
        <button
          className="mapping-back"
          onClick={() => {
            move(0);
            set("");
            compare(undefined);
            layout(false);
          }}
        >
          Back to {kind === "face" ? "Face Gallery" : "Voice Intelligence"}
        </button>
      )}
      {groups.panel(
        track,
        (id) => {
          move(0);
          set(id);
        },
        details
          ? undefined
          : {
              method: groupingMethod,
              page,
              error,
              offset,
              move,
              root,
              open: (id = "") => {
                set(id);
                move(0);
                layout(true);
              },
            },
      )}
      {details && (
        <>
          {!groups.organizing && groups.groups.size > 1 && (
            <div className="row suggest-toolbar">
              <button
                onClick={() => {
                  groups.choose([]);
                  compare(null);
                }}
              >
                <ScanLine size={16} />
                Suggest {kind} groups
              </button>
              {windows.length > 1 && (
                <select
                  aria-label="Comparison window"
                  value={windowMs ?? ""}
                  onChange={(e) => {
                    chooseWindow(
                      e.target.value === "" ? null : +e.target.value,
                    );
                    compare(undefined);
                  }}
                >
                  <option value="">Whole recording</option>
                  {windows.map((start) => (
                    <option key={start} value={start}>
                      {formatElapsed(start)} –{" "}
                      {formatElapsed(
                        Math.min(source.duration_ms, start + 300000),
                      )}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}
          {anchor !== undefined && (
            <Suggestions
              key={anchor?.fragment_id ?? windowMs ?? "all/" + scan}
              windowMs={windowMs}
              video={source.video_id}
              groups={groups.groups}
              api={api}
              kind={kind}
              anchor={anchor}
              close={() => compare(undefined)}
              choose={(ids) => {
                if (anchor) compare(undefined);
                groups.choose(ids, true);
              }}
            />
          )}
          {page && page.items.length > 0 && (
            <div
              className="clip-scale"
              aria-label="Position of clips on this page"
            >
              <div>
                {page.items.map((item) => (
                  <span
                    key={item.fragment_id}
                    title={item.label + " " + formatElapsed(item.start_ms)}
                    style={{
                      left: (100 * item.start_ms) / source.duration_ms + "%",
                      width:
                        (100 * (item.end_ms - item.start_ms)) /
                          source.duration_ms +
                        "%",
                    }}
                  />
                ))}
              </div>
              <div className="row">
                <small>00:00:00</small>
                <small className="end">
                  {formatElapsed(source.duration_ms).slice(0, -4)}
                </small>
              </div>
            </div>
          )}
          <form
            className="row track-filter"
            onSubmit={(e) => {
              e.preventDefault();
              move(0);
              filter(text.trim());
            }}
          >
            <input
              type="search"
              value={text}
              maxLength={160}
              placeholder="Find words in overlapping captions"
              aria-label="Filter clips by caption"
              onChange={(e) => write(e.target.value)}
            />
            <button>
              <Search size={16} /> Filter
            </button>
            {words && (
              <button
                type="button"
                onClick={() => {
                  move(0);
                  write("");
                  filter("");
                }}
              >
                Clear
              </button>
            )}
          </form>
          {error ? (
            <p role="alert">Unable to load clips.</p>
          ) : page ? (
            <TrackResults
              api={api}
              root={root}
              page={page}
              controls={groups.controls}
              compare={
                groups.organizing
                  ? undefined
                  : (hit) => {
                      groups.choose([]);
                      compare(hit);
                    }
              }
            />
          ) : (
            <p role="status">Loading clips…</p>
          )}
          {!!page && (offset > 0 || page.more) && (
            <div className="row">
              <button disabled={!offset} onClick={() => move(offset - 12)}>
                Previous clips
              </button>
              <span>Page {offset / 12 + 1}</span>
              <button disabled={!page.more} onClick={() => move(offset + 12)}>
                Next clips
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export function TrackResults({
  api,
  root,
  page,
  controls,
  compare,
}: ToolProps & {
  page: TrackPage;
  controls?: (hit: Hit) => React.ReactNode;
  compare?: (hit: Hit) => void;
}) {
  if (!page.items.length)
    return (
      <p role="status">
        No matching indexed clips. Check the recording and track filters.
      </p>
    );
  return (
    <div className="track-results">
      {ranked(page.items).map((hit) => (
        <article key={hit.fragment_id} className="panel track-result">
          <ClipLink
            api={api}
            hit={hit}
            channel="tracks"
            to={root + "/video/" + hit.video_id + "/review?at=" + hit.start_ms}
          >
            <Preview
              api={api}
              video={hit.video_id}
              at={hit.start_ms}
              box={hit.kind === "face" ? undefined : hit.box?.xyxy}
            />
            <div className="row">
              {hit.kind === "ocr" ? (
                <ScanLine size={18} />
              ) : hit.kind === "mask" || hit.kind === "object" ? (
                <Layers3 size={18} />
              ) : hit.kind === "scene" ? (
                <Scissors size={18} />
              ) : hit.kind === "voice" || hit.kind === "sound" ? (
                <AudioLines size={18} />
              ) : (
                <ScanFace size={18} />
              )}{" "}
              <b>{hit.label}</b>
              <small className="end">
                {hit.kind === "ocr"
                  ? "On-screen text"
                  : hit.kind === "object"
                    ? "Detected object"
                    : hit.kind === "sound"
                      ? "Sound event"
                      : hit.kind === "scene"
                        ? "Scene"
                        : hit.kind === "mask"
                          ? "Mask"
                          : hit.overlap
                            ? "Overlapping voices"
                            : hit.kind === "face"
                              ? "Visible"
                              : "Speech"}
              </small>
            </div>
            <strong dir="auto">{hit.title}</strong>
            <time>
              {formatElapsed(hit.start_ms)} – {formatElapsed(hit.end_ms)}
            </time>
          </ClipLink>
          {hit.kind === "mask" && (
            <Link
              className="track-face"
              to={
                root + "/tracking?source=" + hit.video_id + "&track=" + hit.id
              }
            >
              Open mask
            </Link>
          )}
          {hit.excerpt && (
            <p dir="auto">
              <small>Overlapping caption</small>
              <br />
              {hit.excerpt}
            </p>
          )}
          <TrackIdentity
            id={hit.id}
            fragment={hit.fragment_id}
            group={hit.group_id}
            kind={hit.kind}
            video={hit.video_id}
            original={hit.original}
          />
          <EvidenceScore info={hit.explanation} />
          {hit.kind === "face" && hit.box && (
            <Link
              className="track-face"
              to={
                root +
                "/tracking?source=" +
                hit.video_id +
                "&face=" +
                hit.fragment_id +
                "&at=" +
                hit.start_ms
              }
            >
              <ScanFace size={16} />
              Track this face
            </Link>
          )}
          {compare && hit.state !== "uncertain" && (
            <button className="match-appearances" onClick={() => compare(hit)}>
              <Search size={15} /> Find similar{" "}
              {hit.kind === "voice" ? "voices" : "faces"}
            </button>
          )}
          {controls?.(hit)}
          <Clip api={api} hit={hit} channel="tracks" />
          {(hit.kind === "ocr" ||
            hit.kind === "object" ||
            hit.kind === "mask") && (
            <ObjectLookup
              category={hit.kind === "object" ? hit.label : undefined}
              ocr={hit.kind === "ocr" ? hit.label : undefined}
            />
          )}
        </article>
      ))}
    </div>
  );
}

function Suggestions({
  api,
  kind,
  anchor,
  video,
  windowMs,
  groups,
  choose,
  close,
}: {
  api: Client;
  kind: Kind;
  anchor: Hit | null;
  video: string;
  windowMs: number | null;
  groups: Map<string, Track[]>;
  choose: (groups: string[]) => void;
  close: () => void;
}) {
  type Comparison = {
    model?: string;
    items: Hit[];
    clusters?: Hit[][];
    unusable?: boolean;
    limited: boolean;
    next_offset?: number;
    compared?: number;
  };
  const [page, show] = useState<Comparison>();
  const [checked, progress] = useState(0);
  const [index, step] = useState(0);
  const batches = anchor
    ? [[anchor, ...(page?.items ?? [])]]
    : (page?.clusters ?? [])
        .map((batch) => batch.filter((hit) => groups.has(hit.group_id)))
        .filter((batch) => batch.length >= 2);
  const current = Math.max(0, Math.min(index, batches.length - 1));
  const choices = batches[current] ?? [];
  const [error, fail] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [attempt, retry] = useState(0);
  const [picks, select] = useState<string[]>([]);
  useEffect(() => {
    const abort = new AbortController();
    show(undefined);
    fail("");
    setWaiting(false);
    step(0);
    select([]);
    progress(0);
    async function scan() {
      const hits = new Map<string, Hit>();
      let offset = 0;
      while (!abort.signal.aborted) {
        const data = await withComparisonSlot(abort.signal, setWaiting, () =>
          api<Comparison>("/videos/" + video + "/tracks/" + kind + "/similar", {
            ...post({
              decision: "reviewed_local_nonpersonal",
              fragment_id: anchor?.fragment_id,
              window_ms: windowMs,
              offset,
            }),
            signal: abort.signal,
          }),
        );
        if (abort.signal.aborted) return;
        for (const h of data.items) hits.set(h.group_id, h);
        progress(offset + (data.compared ?? 0));
        if (!anchor || !data.next_offset || data.unusable) {
          show({
            ...data,
            items: [...hits.values()].sort((a, b) => a.start_ms - b.start_ms),
          });
          return;
        }
        if (data.next_offset <= offset)
          throw new Error("Invalid comparison page");
        offset = data.next_offset;
      }
    }
    scan().catch((error) => {
      if (!abort.signal.aborted) fail(comparisonProblem(error, kind));
    });
    return () => abort.abort();
  }, [api, anchor, kind, video, windowMs, attempt]);
  return (
    <section
      className="panel group-suggestions"
      aria-label="Similar tracks"
      ref={(el) => {
        if (
          el &&
          document.activeElement?.classList.contains("match-appearances")
        ) {
          el.focus();
        }
      }}
      tabIndex={-1}
    >
      <div className="row">
        <h2>
          {anchor
            ? "Similar to " + anchor.label
            : "Suggested " + kind + " groups"}
        </h2>
        <button className="end" onClick={close}>
          Close suggestions
        </button>
      </div>
      <small>
        {page?.model && page.model + " · "}
        {kind === "face" ? "Appearance" : "Sound"} similarity{" "}
        {anchor || windowMs === null
          ? "across this recording"
          : "in this five-minute window"}
        . These suggestions can include weaker matches and edited groups. Review
        each clip before merging. No reference vectors are saved.
      </small>
      {error ? (
        <div className="row" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => retry((n) => n + 1)}>
            Retry comparison
          </button>
        </div>
      ) : !page ? (
        <p role="status">
          {waiting
            ? "Another comparison is running. Retrying automatically…"
            : "Comparing tracks on this device…"}{" "}
          {checked > 0 && checked + " groups checked"}
        </p>
      ) : page.unusable ? (
        <p role="status">
          No clear sample in this clip. Try another appearance.
        </p>
      ) : choices.length < 2 ? (
        <p role="status">
          No similar groups found in this{" "}
          {anchor || windowMs === null ? "recording" : "window"}. You can still
          use Manage clusters.
        </p>
      ) : (
        <>
          {!anchor && (
            <div className="row suggestion-pager">
              <strong>
                Group {current + 1} of {batches.length}
              </strong>
              <button
                disabled={!current}
                onClick={() => {
                  step(current - 1);
                  select([]);
                }}
              >
                Previous group
              </button>
              <button
                disabled={current + 1 >= batches.length}
                onClick={() => {
                  step(current + 1);
                  select([]);
                }}
              >
                Next group
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={() =>
              select(
                picks.length === choices.length - 1
                  ? []
                  : choices.slice(1).map((hit) => hit.group_id),
              )
            }
          >
            {picks.length === choices.length - 1
              ? "Clear matches"
              : "Select all matches"}
          </button>
          <div className="suggestion-list">
            {choices.map((hit, i) => (
              <div className="suggested-track" key={hit.fragment_id}>
                <Preview
                  api={api}
                  video={hit.video_id}
                  at={hit.start_ms}
                  box={hit.box?.xyxy}
                />
                <label>
                  <input
                    type="checkbox"
                    disabled={!i}
                    checked={!i || picks.includes(hit.group_id)}
                    onChange={(e) =>
                      select(
                        e.target.checked
                          ? [...picks, hit.group_id]
                          : picks.filter((id) => id !== hit.group_id),
                      )
                    }
                  />
                  {hit.label}
                </label>
                <small>{formatElapsed(hit.start_ms)}</small>
                <Clip api={api} hit={hit} channel="tracks" />
              </div>
            ))}
          </div>
          <button
            disabled={
              !choices.some((hit, i) => i > 0 && picks.includes(hit.group_id))
            }
            className="primary"
            onClick={() => {
              choose(
                choices
                  .filter((hit, i) => i === 0 || picks.includes(hit.group_id))
                  .map((hit) => hit.group_id),
              );
              select([]);
            }}
          >
            Group selected tracks
          </button>
        </>
      )}
      {page?.limited && (
        <p>
          Compared the first 512 eligible groups. Choose a smaller window or use
          Find similar on a clip to scan the recording.
        </p>
      )}
    </section>
  );
}
