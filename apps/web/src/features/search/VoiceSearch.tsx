import {
  ArrowLeft,
  AudioLines,
  ChevronRight,
  Pencil,
  Search,
} from "lucide-react";
import { useContext, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { post } from "../../api/client";
import { useSearchResult, useViewState } from "../../app/ViewHistory";
import { RecordingAccess } from "../library/RecordingShelf";
import type { ToolProps } from "../tools/RecordingTool";
import { MappingDialog, Pager } from "./MappingBrowser";
import { NameSources } from "./NameMatches";
import { cluster } from "./TrackGroups";
import {
  indexingTracks,
  TrackResults,
  useTrackCatalog,
  type TrackPage,
} from "./Tracks";
import "./voices.css";

type Props = ToolProps & { video: string };
const pageSize = 12;

function VoiceClips({
  api,
  root,
  video,
  group,
  query,
  revision,
}: Props & { group?: string; query: string; revision?: number }) {
  const [result, setResult] = useSearchResult<{
    offset: number;
    tracks: TrackPage;
  }>("voices", JSON.stringify([video, group, revision, query]));
  const [offset, move] = useState(result?.offset ?? 0);
  const page = result?.offset === offset ? result.tracks : undefined;
  const [failed, fail] = useState(false);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    if (page) return;
    const controller = new AbortController();
    setResult(undefined);
    fail(false);
    api<{ tracks: TrackPage }>("/search", {
      ...post({
        query,
        filters: {
          channels: ["voice"],
          video_ids: video ? [video] : [],
          group_id: group,
        },
        limit: pageSize,
        offset,
      }),
      signal: controller.signal,
    })
      .then(({ tracks }) => {
        if (!controller.signal.aborted) setResult({ offset, tracks });
      })
      .catch(() => {
        if (!controller.signal.aborted) fail(true);
      });
    return () => controller.abort();
  }, [api, video, group, query, offset, attempt, page]);
  if (failed)
    return (
      <p role="alert">
        Could not load voice clips.{" "}
        <button onClick={() => retry((n) => n + 1)}>Retry</button>
      </p>
    );
  if (!page) return <p role="status">Finding voice clips…</p>;
  return (
    <>
      <TrackResults api={api} root={root} page={page} />
      <Pager offset={offset} move={move} more={page.more} size={pageSize} />
    </>
  );
}

function SpeakerClips({
  api,
  root,
  video,
  group,
  revision,
}: Props & { group: string; revision: number }) {
  const field = "SpeakerClips." + video + "." + group;
  const [draft, write] = useViewState(field + ".draft", "");
  const [words, filter] = useViewState(field + ".words", "");
  return (
    <>
      <form
        className="voice-filter row"
        onSubmit={(e) => {
          e.preventDefault();
          filter(draft.trim());
        }}
      >
        <label className="filter">
          <Search size={17} />
          <input
            type="search"
            aria-label="Transcript words"
            aria-keyshortcuts="/"
            autoComplete="off"
            placeholder="Filter clips by transcript words"
            dir="auto"
            maxLength={160}
            value={draft}
            onChange={(e) => {
              write(e.target.value);
              if (!e.target.value) filter("");
            }}
          />
        </label>
        <button type="submit">Filter clips</button>
      </form>
      {words && (
        <p>Showing clips that overlap captions containing “{words}”.</p>
      )}
      <VoiceClips
        key={words}
        api={api}
        root={root}
        video={video}
        group={group}
        revision={revision}
        query={words ? "voice with " + words : "voice"}
      />
    </>
  );
}

function Directory({ api, root, video }: Props) {
  const { catalog, error, reload } = useTrackCatalog(api, "voice");
  const key = "VoiceSearch." + video;
  const [query, search] = useViewState(key + ".query", "");
  const [selection, select] = useViewState(key + ".selection", "");
  const [index, move] = useViewState(key + ".offset", 0);
  const voices = useMemo(
    () =>
      (catalog?.items ?? [])
        .filter((item) => !video || item.video_id === video)
        .flatMap((item) => {
          const groups = cluster(item.tracks, "voice");
          return Array.from(groups, ([group, rows]) => ({
            key: item.video_id + "/" + group,
            video: item.video_id,
            title: item.title + " · " + item.video_id.slice(0, 6),
            group,
            rows,
            groups,
            label: rows[0].label,
            named: rows[0].original !== rows[0].label,
            count: rows.reduce((sum, t) => sum + t.count, 0),
          }));
        })
        .sort((a, b) => Number(b.named) - Number(a.named)),
    [catalog, video],
  );
  // Keep the revisions the reviewer actually saw if a job finishes mid-edit.
  const [target, edit] = useState<(typeof voices)[number]>();
  const needle = query.trim().normalize().toLowerCase();
  const number = /^(?:(?:voice|speaker)\s+(?:id\s+)?)?(\d+)$/.exec(needle)?.[1];
  const id = needle.replace(/^(?:voice|speaker)\s+(?:group\s+)?id\s+/, "");
  const matches = voices.filter(
    (v) =>
      !needle ||
      v.group === id ||
      v.rows.some((t) => {
        const label = t.label.normalize().toLowerCase();
        const original = t.original.toLowerCase();
        if (number) return original === "voice " + number || label === needle;
        return (
          label.includes(needle) || original.includes(needle) || t.id === id
        );
      }),
  );
  const offset = Math.min(
    index,
    Math.max(0, Math.ceil(matches.length / pageSize) - 1) * pageSize,
  );
  const active = voices.find((v) => v.key === selection);
  const manage =
    root +
    "/people?kind=voice" +
    (video ? "&source=" + encodeURIComponent(video) : "");
  if (error)
    return (
      <p role="alert">
        Could not load voices. <button onClick={reload}>Retry</button>
      </p>
    );
  if (!catalog) return <p role="status">Loading voices…</p>;
  if (
    !voices.length &&
    catalog.items.some(
      (item) => (!video || item.video_id === video) && indexingTracks(item),
    )
  )
    return (
      <p role="status">
        Separating voices. Groups will appear here when ready.
      </p>
    );
  if (!voices.length)
    return (
      <div className="voice-directory">
        <h2>No voice groups yet</h2>
        <p>
          Open a recording with sound and choose Separate voices. Unassigned
          speech stays in the segment list.
        </p>
        <Link className="accent" to={manage}>
          Open voice indexing
        </Link>
      </div>
    );
  return (
    <>
      {active ? (
        <>
          <div className="row voice-heading">
            <button onClick={() => select("")}>
              <ArrowLeft size={16} /> All voices
            </button>
            <div>
              <h2 dir="auto">{active.label}</h2>
              <small dir="auto">{active.title}</small>
            </div>
            <button className="end" onClick={() => edit(active)}>
              <Pencil size={15} />
              {active.named ? "Rename voice" : "Name voice"}
            </button>
          </div>
          <SpeakerClips
            key={active.key + "/" + active.rows[0].revision}
            api={api}
            root={root}
            video={active.video}
            group={active.group}
            revision={active.rows[0].revision}
          />
        </>
      ) : (
        <div className="voice-directory">
          <h2>Find a voice</h2>
          <p>
            Choose a voice to hear its clips. Each name belongs to one
            recording.
          </p>
          <form
            className="voice-filter row"
            onSubmit={(e) => {
              e.preventDefault();
              if (matches.length === 1) select(matches[0].key);
            }}
          >
            <label className="filter">
              <Search size={18} />
              <input
                type="search"
                aria-label="Search voices"
                aria-keyshortcuts="/"
                placeholder="Search by name or voice ID"
                dir="auto"
                autoComplete="off"
                value={query}
                onChange={(e) => {
                  search(e.target.value);
                  move(0);
                }}
              />
            </label>
            <small role="status">
              {matches.length} {matches.length === 1 ? "voice" : "voices"}
            </small>
          </form>
          {matches.slice(offset, offset + pageSize).map((v) => (
            <div key={v.key} className="voice-option">
              <button
                className="voice-pick"
                aria-label={`Find clips for ${v.label} in ${v.title}`}
                onClick={() => select(v.key)}
              >
                <AudioLines size={22} />
                <span>
                  <strong dir="auto">{v.label}</strong>
                  <small dir="auto">
                    {v.title} · {v.count} {v.count === 1 ? "clip" : "clips"}
                  </small>
                </span>
                <ChevronRight size={17} />
              </button>
              <button onClick={() => edit(v)}>
                <Pencil size={14} />
                {v.named ? "Rename" : "Name voice"}
              </button>
            </div>
          ))}
          {!matches.length && (
            <p>No matching voices. Try a different name or voice number.</p>
          )}
          <Pager
            offset={offset}
            move={move}
            more={matches.length > offset + pageSize}
            size={pageSize}
          />
          <Link className="accent" to={manage}>
            Manage voice groups
          </Link>
        </div>
      )}
      {target && (
        <NameSources.Provider
          value={catalog.grouping_available ? catalog.items : []}
        >
          <MappingDialog
            api={api}
            video={target.video}
            kind="voice"
            base={"/videos/" + target.video + "/tracks/voice"}
            groups={target.groups}
            item={{ action: "name", rows: target.rows }}
            close={() => edit(undefined)}
            finish={() => {
              edit(undefined);
              search("");
              move(0);
              reload();
            }}
          />
        </NameSources.Provider>
      )}
    </>
  );
}

export function VoiceSearch(props: Props) {
  const { review } = useContext(RecordingAccess);
  const [draft, write] = useViewState("VoiceSearch.draft" + props.video, "");
  const [name, find] = useViewState("VoiceSearch.name" + props.video, "");
  // Readers may search approved clips without fetching the reviewer catalog.
  if (!review)
    return (
      <>
        <form
          className="voice-filter row"
          onSubmit={(e) => {
            e.preventDefault();
            find(draft.trim());
          }}
        >
          <label className="filter">
            <Search size={18} />
            <input
              type="search"
              aria-label="Search voices"
              aria-keyshortcuts="/"
              placeholder="Enter a saved voice name"
              autoComplete="off"
              dir="auto"
              maxLength={64}
              value={draft}
              onChange={(e) => {
                write(e.target.value);
                find("");
              }}
            />
          </label>
          <button disabled={!draft.trim()}>Find clips</button>
        </form>
        {name && (
          <VoiceClips {...props} key={name} query={"voice named " + name} />
        )}
      </>
    );
  return <Directory {...props} />;
}
