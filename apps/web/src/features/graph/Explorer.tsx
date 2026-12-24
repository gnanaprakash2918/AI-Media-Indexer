import { RecordingShelf, recordingSummaries } from "../library/RecordingShelf";
import { useSearchParams } from "react-router-dom";
import { useViewState } from "../../app/ViewHistory";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  Captions,
  ChevronRight,
  FileVideo,
  List,
  Network as GraphIcon,
  Search,
  Timer,
  X,
} from "lucide-react";
import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { buildGraph, neighborhood, kinds, type Evidence } from "./context";
import { Network } from "./Network";
import "./graph.css";

export interface GraphContext {
  recording?: string;
  focus: string;
  query: string;
  depth: number;
  table: boolean;
}
export function Explorer({
  api,
  root,
  memory,
}: {
  api: Client;
  root: string;
  memory: { current: GraphContext | null };
}) {
  const [params, changeSource] = useSearchParams();
  const requested = params.get("source");
  const [rows, setRows] = useState<Evidence[]>();
  const [state, setState] = useViewState<GraphContext>(
    "Explorer.state",
    memory.current &&
      (requested === null || (memory.current.recording ?? "") === requested)
      ? memory.current
      : {
          recording: requested ?? "",
          focus: "",
          query: "",
          depth: 0,
          table: false,
        },
  );
  const [limited, limit] = useState(false);
  const [recordings, options] = useState<{ id: string; title: string }[]>([]);
  const [error, setError] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    api<{ items: { id: string; title: string }[] }>(recordingSummaries, {
      signal: ac.signal,
    })
      .then((r) => {
        if (!ac.signal.aborted) options(r.items);
      })
      .catch(() => {});
    return () => ac.abort();
  }, [api]);
  const [attempt, retry] = useState(0);
  const { query, depth, table } = state;
  function update(changes: Partial<GraphContext>) {
    setState((old) => ({ ...old, ...changes }));
  }
  useEffect(() => {
    memory.current = state;
  }, [memory, state]);
  useEffect(() => {
    const cancel = new AbortController();
    setError(false);
    const scope = state.recording
      ? "?video_id=" + encodeURIComponent(state.recording)
      : "";
    api<{ items: Evidence[]; limited?: boolean }>("/graph/evidence" + scope, {
      signal: cancel.signal,
    })
      .then((data) => {
        if (!cancel.signal.aborted) {
          setRows(data.items);
          limit(!!data.limited);
        }
      })
      .catch(() => {
        if (!cancel.signal.aborted) setError(true);
      });
    return () => cancel.abort();
  }, [api, attempt, state.recording]);
  const graph = useMemo(() => {
    const term = query.trim().toLocaleLowerCase();
    return buildGraph(
      (rows ?? []).filter((r) =>
        [
          r.text,
          r.channel ? kinds[r.channel] : "Subtitle",
          r.title,
          r.video_id.slice(0, 8),
          formatElapsed(r.start_ms),
        ].some((text) => text.toLocaleLowerCase().includes(term)),
      ),
    );
  }, [rows, query]);
  const selected =
    graph.nodes.find((n) => n.id === state.focus) ??
    graph.nodes
      .filter((n) => n.kind === "phrase")
      .sort((a, b) => b.rows.length - a.rows.length)[0] ??
    graph.nodes.find((n) => n.kind !== "cue" && n.kind !== "video");
  const id = selected?.id ?? "";
  const center = depth ? id : "";
  const shown = useMemo(
    () => neighborhood(graph, center, depth),
    [graph, center, depth],
  );
  const pick = (focus: string) => update({ focus });
  const edge = (row: string) => pick("cue:" + row);
  const visibleRows = Array.from(
    new Map(shown.links.map((l) => [l.row.id, l.row])).values(),
  );
  const grouped = new Set(visibleRows.map((r) => r.video_id));
  const backlinks = new Map<string, Evidence[]>();
  for (const r of selected?.rows ?? [])
    backlinks.set(r.video_id, [...(backlinks.get(r.video_id) ?? []), r]);
  const to = (r: Evidence) =>
    root + "/video/" + r.video_id + "/review?at=" + r.start_ms + "&from=graph";
  const Icon =
    selected?.kind === "video"
      ? FileVideo
      : selected?.kind === "cue"
        ? Timer
        : Captions;
  return (
    <section className="graph-page">
      <div className="row graph-heading">
        <h1>Evidence graph</h1>
        <div className="end views">
          <button
            aria-label="Graph view"
            aria-pressed={!table}
            onClick={() => update({ table: false })}
            title="Graph view"
          >
            <GraphIcon size={17} />
          </button>
          <button
            aria-label="Table view"
            aria-pressed={table}
            onClick={() => update({ table: true })}
            title="Table view"
          >
            <List size={17} />
          </button>
        </div>
      </div>
      <RecordingShelf
        api={api}
        root={root}
        items={recordings}
        source={state.recording}
        all
      />
      <div className="row graph-tools">
        <label className="filter">
          <Search size={17} />
          <input
            type="search"
            aria-label="Filter evidence"
            value={query}
            placeholder="Find words, tracks or recordings"
            onChange={(e) => update({ query: e.target.value, focus: "" })}
          />
        </label>
        <select
          className="graph-recording"
          aria-label="Graph recording"
          value={state.recording ?? ""}
          onChange={(event) => {
            setRows(undefined);
            if (requested !== null)
              changeSource(
                { source: event.target.value },
                { state: { fresh: true } },
              );
            update({
              recording: event.target.value,
              focus: "",
              depth: 0,
              query: "",
            });
          }}
        >
          <option value="">All recordings</option>
          {state.recording &&
            !recordings.some((r) => r.id === state.recording) && (
              <option value={state.recording}>Selected recording</option>
            )}
          {recordings.map((r) => (
            <option key={r.id} value={r.id}>
              {r.title}
            </option>
          ))}
        </select>
        <div className="scope row" role="group" aria-label="Graph depth">
          {["All", "1 hop", "2 hops"].map((label, i) => (
            <button
              key={i}
              aria-pressed={depth === i}
              onClick={() => update({ depth: i })}
            >
              {label}
            </button>
          ))}
        </div>
        {selected && (
          <small className="end">
            {shown.nodes.length} nodes · {shown.links.length} links
          </small>
        )}
      </div>
      {error ? (
        <p role="alert">
          Evidence unavailable{" "}
          <button onClick={() => retry((i) => i + 1)}>Retry</button>
        </p>
      ) : !rows ? (
        <p role="status">Loading graph…</p>
      ) : !selected ? (
        <div className="panel empty-library">
          <GraphIcon size={28} />
          <h2>{query ? "No matching evidence" : "No approved paths"}</h2>
          {query && (
            <button onClick={() => update({ query: "", focus: "" })}>
              <X size={16} />
              Clear filter
            </button>
          )}
        </div>
      ) : (
        <div className="graph-layout panel">
          <div className="graph-scene">
            {table ? (
              <div className="table-scroll">
                <table>
                  <caption>Recording, moment and evidence</caption>
                  <thead>
                    <tr>
                      <th>Recording</th>
                      <th>Moment</th>
                      <th>Evidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleRows.map((r) => (
                      <tr key={r.id}>
                        <td>
                          <button
                            onClick={() => pick("video:" + r.video_id)}
                            dir="auto"
                          >
                            {r.title} · {r.video_id.slice(0, 6)}
                          </button>
                        </td>
                        <td>
                          <button
                            className="timecode"
                            onClick={() => edge(r.id)}
                          >
                            {formatElapsed(r.start_ms)}
                          </button>
                        </td>
                        <td>
                          <button
                            dir="auto"
                            lang={r.language}
                            onClick={() =>
                              pick(
                                graph.links.find(
                                  (l) =>
                                    l.row.id === r.id &&
                                    (l.relation === "quotes" ||
                                      l.relation === "observed"),
                                )!.target.id,
                              )
                            }
                          >
                            {r.text}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <>
                <Network graph={shown} focus={id} pick={pick} edge={edge} />
                <div className="legend" aria-label="Node types">
                  <span className="video">Recording</span>
                  <span className="cue">Moment</span>
                  <span className="phrase">Subtitle</span>
                  {rows.some((r) => r.channel) && (
                    <span className="track-legend">Tracks</span>
                  )}
                </div>
              </>
            )}
          </div>
          <aside key={id} aria-label="Selected context" className="context">
            <div className={"row selected-kind " + selected.kind}>
              <Icon size={17} />
              {kinds[selected.kind]}
            </div>
            <h2 dir="auto">{selected.label}</h2>
            <p>
              {selected.rows.length}{" "}
              {selected.rows.length === 1 ? "citation" : "citations"} across{" "}
              {backlinks.size}{" "}
              {backlinks.size === 1 ? "recording" : "recordings"}
            </p>
            {selected.kind === "cue" &&
              graph.links
                .filter(
                  (l) =>
                    l.relation === "overlaps" &&
                    (l.source.id === id || l.target.id === id),
                )
                .map((l) => {
                  const target = l.source.id === id ? l.target : l.source;
                  const row = target.rows[0];
                  return (
                    <button
                      className="overlap-link"
                      key={target.id}
                      onClick={() => pick(target.id)}
                    >
                      Overlaps {row.channel ? kinds[row.channel] : "subtitle"} ·{" "}
                      {row.text}
                    </button>
                  );
                })}
            <h3>Linked evidence</h3>
            {Array.from(backlinks, ([video, cues]) => (
              <section key={video}>
                <button
                  className="source-link"
                  onClick={() => pick("video:" + video)}
                >
                  <FileVideo size={15} />
                  <span dir="auto">{cues[0].title}</span>
                  <small>{video.slice(0, 6)}</small>
                  <ChevronRight size={15} />
                </button>
                {cues.map((r) => (
                  <div className="graph-quote" key={r.id}>
                    <button
                      className="quote-button"
                      dir="auto"
                      lang={r.language}
                      onClick={() => edge(r.id)}
                    >
                      {r.text}
                    </button>
                    <small>
                      {r.channel
                        ? kinds[r.channel]
                        : r.version
                          ? "Reviewed edit"
                          : r.provenance === "asr"
                            ? "Automatic transcript"
                            : "Supplied subtitle"}{" "}
                      ·{" "}
                      {!r.language || r.language === "und"
                        ? "Unspecified"
                        : r.language}
                    </small>
                    <Link
                      to={to(r)}
                      aria-label={
                        "Open citation in " +
                        r.title +
                        " at " +
                        formatElapsed(r.start_ms)
                      }
                    >
                      <span className="timecode">
                        {formatElapsed(r.start_ms)}
                        {r.end_ms != null && " – " + formatElapsed(r.end_ms)}
                      </span>
                      <ArrowUpRight size={15} />
                    </Link>
                  </div>
                ))}
              </section>
            ))}
          </aside>
        </div>
      )}
      {selected && (
        <small className="graph-help">
          {grouped.size} {grouped.size === 1 ? "recording" : "recordings"} in
          view. Shared subtitles connect recordings. Dotted links show
          overlapping time only. Faces and voices remain separate.{" "}
          {table
            ? "Choose any cell to inspect it."
            : "Drag nodes to reposition. Drag the canvas to pan. Scroll to zoom."}{" "}
          {limited &&
            "Showing up to 100 captions, 16 intervals of each track type and the first frame of 16 videos. Filter by recording to explore."}
        </small>
      )}
    </section>
  );
}
