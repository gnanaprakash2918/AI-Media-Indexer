import type { Client } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { Clip, ClipLink, timeSpan } from "./Clip";
import "./measured.css";

type Span = {
  number: number;
  video_id: string;
  title: string;
  duration_ms: number;
  start_ms: number;
  end_ms: number;
};
const channels = {
  subtitle: "Transcript",
  ocr: "Screen text",
  face: "Named face",
  voice: "Named voice",
  mask: "Tracked object",
  object: "Detected object",
  sound: "Sound",
};
export type Measurement = {
  operation: "count" | "duration" | "first" | "last" | "all";
  text: string;
  channel: keyof typeof channels;
  count: number | null;
  total_ms: number | null;
  recordings: number;
  matched_recordings: number;
  clips: Span[];
  more: boolean;
};

export function MeasuredResults({
  api,
  root,
  result,
  offset,
  onPage,
  pageSize,
}: {
  api: Client;
  root: string;
  result: Measurement;
  offset: number;
  onPage: (offset: number) => void;
  pageSize: number;
}) {
  const { channel, operation, recordings, clips, count, total_ms, more } =
    result;
  const ordered = operation === "first" || operation === "last";
  const label =
    operation === "first"
      ? "First match in each recording"
      : operation === "last"
        ? "Last match in each recording"
        : null;
  const kind = channel === "subtitle" ? "transcript" : "tracks";
  const duration = total_ms == null ? null : formatElapsed(total_ms);
  const countLabel =
    count?.toLocaleString() +
    (count === 1 ? " matching interval" : " matching intervals");
  return (
    <section className="measured" aria-label="Indexed matches">
      <p>
        {channels[channel]} <q dir="auto">{result.text}</q>
      </p>
      {count === null ? (
        <>
          <h2>No searchable index for this selection</h2>
          <p>
            Check the recording filter and index coverage in Settings. The
            number of matches is unknown.
          </p>
        </>
      ) : (
        <>
          <h2>
            {ordered
              ? label
              : operation === "duration"
                ? duration + " matched"
                : countLabel}
          </h2>
          <p role="status">
            {(ordered || operation === "duration") &&
              countLabel + " in total. "}
            {operation !== "duration" && duration + " of matching time. "}
            Checked {recordings} indexed{" "}
            {recordings === 1 ? "recording" : "recordings"}.
          </p>
          <small>
            Overlapping intervals count once per recording.{" "}
            {channel === "subtitle"
              ? "Times cover matching cues. Repeated words in a cue count once."
              : "Only indexed labels are included."}
          </small>
          <ol start={offset + 1}>
            {clips.map((hit) => (
              <li key={hit.video_id + "/" + hit.start_ms}>
                <ClipLink
                  api={api}
                  hit={hit}
                  channel={kind}
                  to={
                    root +
                    "/video/" +
                    hit.video_id +
                    "/review?at=" +
                    hit.start_ms
                  }
                >
                  <strong dir="auto">{hit.title}</strong>
                  <time>{timeSpan(hit.start_ms, hit.end_ms)}</time>
                  <span className="measured-rail" aria-hidden="true">
                    <span
                      style={{
                        left: (100 * hit.start_ms) / hit.duration_ms + "%",
                        right: 100 - (100 * hit.end_ms) / hit.duration_ms + "%",
                      }}
                    />
                  </span>
                </ClipLink>
                <Clip hit={hit} api={api} channel={kind} />
              </li>
            ))}
          </ol>
          {(offset > 0 || more) && (
            <nav className="row" aria-label="Matching intervals">
              <button
                disabled={!offset}
                onClick={() => onPage(Math.max(0, offset - pageSize))}
              >
                Previous intervals
              </button>
              <span>Page {1 + offset / pageSize}</span>
              <button
                disabled={!more}
                onClick={() => onPage(offset + pageSize)}
              >
                Next intervals
              </button>
            </nav>
          )}
        </>
      )}
    </section>
  );
}
