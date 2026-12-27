import { useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ListFilter,
  Play,
} from "lucide-react";
import { type Client, RequestError } from "../../api/client";
import type { components } from "../../api/generated";
import { formatElapsed } from "./clock";
import { InsightsExport } from "./TranscriptExport";
import "./insights.css";

type Report = components["schemas"]["VideoReport"];
type Entry = Report["sections"][number] | Report["groups"][number];
type Playback = { clock: number; seek: (ms: number) => void };
type Source = {
  editable: boolean;
  api: Client;
  video: string;
  duration: number;
  cues: readonly unknown[];
};
const kinds = {
  topic: "Topics",
  keyword: "Keywords",
  phrase: "Repeated phrases",
  mention: "Possible mentions",
  language: "Languages",
  ocr: "Screen text",
  object: "Objects",
  sound: "Sounds",
  voice: "Speakers",
  face: "Faces",
  scene: "Scenes",
  all: "All observations",
};
type Kind = keyof typeof kinds;
const channels = {
  subtitle: "Transcript",
  ocr: "Screen text",
  object: "Object",
  sound: "Sound",
  voice: "Speaker",
  face: "Face",
  scene: "Scene",
};
const pageSize = 6;

export function VideoInsights(props: Source & Playback) {
  const [open, show] = useState(false);
  return (
    <div className="video-insights">
      <h2>
        <button aria-expanded={open} onClick={() => show(!open)}>
          <ListFilter size={18} />
          Video insights
          <ChevronDown className="end" size={17} />
        </button>
      </h2>
      {open && (
        <section aria-label="Video insights">
          <WindowedReport {...props} />
        </section>
      )}
    </div>
  );
}

function WindowedReport({
  api,
  editable,
  video,
  duration,
  cues,
  clock,
  seek,
}: Source & Playback) {
  const [window, setWindow] = useState({ start: 0, width: duration });
  const { start, width } = window;
  const end = Math.min(start + width, duration);
  const [result, setResult] = useState<{
    cues: Source["cues"];
    start: number;
    end: number;
    report?: Report;
    error?: number;
  }>();
  const current =
    result?.cues === cues && result.start === start && result.end === end
      ? result
      : undefined;
  useEffect(() => {
    const cancel = new AbortController();
    const params =
      start === 0 && end === duration
        ? ""
        : "?start_ms=" + start + "&end_ms=" + end;
    api<Report>("/videos/" + video + "/insights" + params, {
      signal: cancel.signal,
    })
      .then((report) => {
        if (!cancel.signal.aborted) setResult({ cues, start, end, report });
      })
      .catch((e) => {
        if (!cancel.signal.aborted)
          setResult({
            cues,
            start,
            end,
            error: e instanceof RequestError ? e.status : 500,
          });
      });
    return () => cancel.abort();
  }, [api, video, duration, cues, start, end]);
  const shorten = () => {
    const next = Math.ceil((end - start) / 2);
    const at = clock >= start && clock < end ? clock : start;
    setWindow({ width: next, start: Math.floor(at / next) * next });
  };
  return (
    <>
      {width < duration && (
        <div className="row insight-window">
          <button
            aria-label="Previous range"
            disabled={!start}
            onClick={() => setWindow({ width, start: start - width })}
          >
            <ChevronLeft size={16} />
          </button>
          <time className="timecode">
            {formatElapsed(start)} – {formatElapsed(end)}
          </time>
          <button
            aria-label="Next range"
            disabled={end === duration}
            onClick={() => setWindow({ width, start: end })}
          >
            <ChevronRight size={16} />
          </button>
          <button onClick={() => setWindow({ start: 0, width: duration })}>
            Whole recording
          </button>
        </div>
      )}
      {!current ? (
        <p role="status">Loading insights…</p>
      ) : current.report ? (
        current.report.observations.length ? (
          <>
            <Browser report={current.report} clock={clock} seek={seek} />
            {editable && width === duration && (
              <InsightsExport
                key={current.report.snapshot}
                api={api}
                video={video}
                snapshot={current.report.snapshot}
              />
            )}
          </>
        ) : (
          <p role="status">No indexed text or visible tracks in this range.</p>
        )
      ) : current.error === 413 && end - start > 1 ? (
        <>
          <p role="status">
            Too much evidence for one report. Open a shorter range and move
            through the recording in order.
          </p>
          <button onClick={shorten}>Shorter range</button>
        </>
      ) : (
        <p role="alert">Insights unavailable. Reopen the panel to retry.</p>
      )}
    </>
  );
}

function Pager({
  name,
  offset,
  total,
  move,
}: {
  name: string;
  offset: number;
  total: number;
  move: (offset: number) => void;
}) {
  if (total <= pageSize) return null;
  return (
    <div className="row insight-pager">
      <button
        aria-label={"Previous " + name}
        disabled={!offset}
        onClick={() => move(offset - pageSize)}
      >
        <ChevronLeft size={16} />
      </button>
      <small>
        {offset + 1}–{Math.min(offset + pageSize, total)} of {total}
      </small>
      <button
        aria-label={"Next " + name}
        disabled={offset + pageSize >= total}
        onClick={() => move(offset + pageSize)}
      >
        <ChevronRight size={16} />
      </button>
    </div>
  );
}

function fold(text: string) {
  return text.normalize("NFKC").toLowerCase().replace(/\s+/gu, " ").trim();
}

function Browser({ report, clock, seek }: { report: Report } & Playback) {
  const groups = useMemo(() => {
    const entries = new Map<Kind, Entry[]>();
    if (report.sections.length) entries.set("topic", report.sections);
    for (const group of report.groups) {
      if (!entries.has(group.kind)) entries.set(group.kind, []);
      entries.get(group.kind)!.push(group);
    }
    return entries;
  }, [report]);
  const choices = (Object.keys(kinds) as Kind[]).filter(
    (k) => groups.has(k) || k === "all",
  );
  const [kind, choose] = useState(choices[0]);
  const [index, select] = useState(0);
  const [search, find] = useState("");
  const query = fold(search);
  const matches = useMemo(
    () =>
      query || kind === "all"
        ? report.observations.flatMap((row, i) =>
            !query || fold(row.text).includes(query) ? [i] : [],
          )
        : [],
    [query, kind, report],
  );
  const entries = groups.get(kind) ?? [];
  const active = query || kind === "all" ? undefined : entries[index];
  const offset = Math.floor(index / pageSize) * pageSize;
  return (
    <>
      <div className="insight-tools">
        <select
          aria-label="Insight type"
          value={query ? "all" : kind}
          onChange={(e) => {
            choose(e.target.value as Kind);
            select(0);
            find("");
          }}
        >
          {choices.map((k) => (
            <option value={k} key={k}>
              {kinds[k]} · {groups.get(k)?.length ?? report.observations.length}
            </option>
          ))}
        </select>
        <input
          type="search"
          aria-label="Find in insights"
          placeholder="Find in all observations"
          value={search}
          onChange={(e) => find(e.target.value)}
        />
      </div>
      {report.limited_suggestions && (
        <p>
          Showing up to 80 suggestions per text category. Find searches every
          observation in this range.
        </p>
      )}
      {active && kind === "mention" && (
        <p>
          Text patterns can suggest names, codes and dates. Verify each mention
          in context.
        </p>
      )}
      <div className={active ? "insight-split" : undefined}>
        {active && (
          <div className="insight-list">
            {entries.slice(offset, offset + pageSize).map((entry, i) => (
              <button
                key={offset + i}
                aria-pressed={offset + i === index}
                onClick={() => select(offset + i)}
              >
                <span dir="auto">{entry.label}</span>{" "}
                <small>{entry.instances.length}</small>
                {"representative" in entry && (
                  <time className="timecode">
                    {formatElapsed(entry.start_ms)}
                  </time>
                )}
              </button>
            ))}
            <Pager
              name="groups"
              offset={offset}
              total={entries.length}
              move={select}
            />
          </div>
        )}
        <Occurrences
          key={JSON.stringify([query, kind, index])}
          report={report}
          clock={clock}
          seek={seek}
          entry={active}
          instances={active?.instances ?? matches}
        />
      </div>
    </>
  );
}

function Occurrences({
  report,
  clock,
  seek,
  entry,
  instances,
}: Playback & { report: Report; entry?: Entry; instances: number[] }) {
  const [offset, move] = useState(0);
  const { observations, start_ms: start, end_ms: end } = report;
  const span = end - start;
  // One path for all intervals, even when only one page of buttons is mounted.
  const path = useMemo(
    () =>
      instances
        .map((i) => {
          const row = observations[i];
          const left = (Math.max(0, row.start_ms - start) * 1000) / span;
          const right = (Math.min(span, row.end_ms - start) * 1000) / span;
          return (
            "M" +
            left.toFixed(2) +
            " 0h" +
            Math.max(1, right - left).toFixed(2) +
            "v12H" +
            left.toFixed(2) +
            "Z"
          );
        })
        .join(""),
    [observations, instances, start, span],
  );
  if (!instances.length) return <p role="status">No matches in this range.</p>;
  function skip(direction: -1 | 1) {
    // Keep the occurrence list on the same page as the new playhead.
    let i = direction === 1 ? 0 : instances.length - 1;
    while (i >= 0 && i < instances.length) {
      const ms = observations[instances[i]].start_ms;
      if ((ms - clock) * direction > 0) {
        move(Math.floor(i / pageSize) * pageSize);
        seek(ms);
        return;
      }
      i += direction;
    }
  }
  return (
    <div className="insight-detail">
      <div className="row">
        <strong>
          {instances.length}{" "}
          {instances.length === 1 ? "occurrence" : "occurrences"}
        </strong>
        {entry &&
          ("covered_ms" in entry ? (
            <small>
              {formatElapsed(entry.covered_ms)} ·{" "}
              {+((entry.covered_ms * 100) / span).toFixed(2)}% of range
            </small>
          ) : (
            <small>
              {formatElapsed(entry.start_ms)} – {formatElapsed(entry.end_ms)}
            </small>
          ))}
      </div>
      <div className="insight-timeline">
        {instances.length > 1 && (
          <button
            aria-label="Previous moment"
            title="Previous moment"
            disabled={clock <= observations[instances[0]].start_ms}
            onClick={() => skip(-1)}
          >
            <ChevronLeft size={16} />
          </button>
        )}
        <svg
          className="insight-strip"
          aria-hidden="true"
          viewBox="0 0 1000 12"
          preserveAspectRatio="none"
        >
          <path d={path} fill="var(--mint)" />
          {clock >= start && clock < end && (
            <rect
              x={((clock - start) * 1000) / span}
              width="3"
              height="12"
              fill="var(--ink)"
            />
          )}
        </svg>
        {instances.length > 1 && (
          <button
            aria-label="Next moment"
            title="Next moment"
            disabled={
              clock >= observations[instances[instances.length - 1]].start_ms
            }
            onClick={() => skip(1)}
          >
            <ChevronRight size={16} />
          </button>
        )}
      </div>
      {entry && "representative" in entry && instances.length > 1 && (
        <button
          className="insight-quote"
          onClick={() => seek(observations[entry.representative].start_ms)}
        >
          <small>Topic excerpt</small>
          <span dir="auto">{observations[entry.representative].text}</span>
        </button>
      )}
      {instances.slice(offset, offset + pageSize).map((i) => {
        const row = observations[i];
        return (
          <button
            key={i}
            className="insight-hit"
            aria-current={
              row.start_ms <= clock && clock < row.end_ms ? "time" : undefined
            }
            onClick={() => seek(row.start_ms)}
          >
            <Play size={13} />
            <time className="timecode">
              {formatElapsed(row.start_ms)} – {formatElapsed(row.end_ms)}
            </time>
            <small>{channels[row.kind]}</small>
            <span dir="auto">{row.text}</span>
          </button>
        );
      })}
      <Pager
        name="occurrences"
        offset={offset}
        total={instances.length}
        move={move}
      />
    </div>
  );
}
