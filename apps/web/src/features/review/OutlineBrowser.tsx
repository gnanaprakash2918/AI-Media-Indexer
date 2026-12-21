import { useState, useEffect } from "react";
import { ListVideo, LocateFixed } from "lucide-react";
import { post, RequestError, type Client } from "../../api/client";
import { formatElapsed } from "./clock";
import { useViewState } from "../../app/ViewHistory";
import "./outline.css";

type Range = { id: string; start_ms: number; end_ms: number };
type Outline = {
  version: number;
  generation: string;
  epoch: number;
  edited: boolean;
  chapters: Range[];
  chapter_id: string | null;
  events: (Range & { excerpt: string | null; keyframes: number[] })[];
};

export function OutlineBrowser({
  api,
  video,
  clock,
  editable,
  seek,
}: {
  api: Client;
  video: string;
  clock: number;
  editable: boolean;
  seek: (ms: number) => void;
}) {
  const [target, choose] = useViewState<number | null>(
    "outline." + video,
    null,
  );
  const [data, set] = useState<Outline>();
  const [failed, fail] = useState(false);
  const [serial, refresh] = useState(0);
  useEffect(() => {
    set(undefined);
    fail(false);
    if (target === null) return;
    const abort = new AbortController();
    api<Outline>("/videos/" + video + "/hierarchy?at_ms=" + target, {
      signal: abort.signal,
    })
      .then((outline) => {
        if (!abort.signal.aborted) set(outline);
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => abort.abort();
  }, [api, video, target, serial]);
  const active = (span: Range) => span.start_ms <= clock && clock < span.end_ms;
  const chapter = data?.chapters.find((item) => item.id === data.chapter_id);
  return (
    <section
      className="panel card outline-browser"
      aria-label="Chapters and events"
    >
      <button
        className="outline-toggle"
        aria-expanded={target !== null}
        onClick={() => choose(target === null ? clock : null)}
      >
        <ListVideo size={18} /> Chapters and events
      </button>
      {target !== null &&
        (failed ? (
          <p role="alert">
            Couldn’t load chapters. Check that the API is up to date, then
            reopen this section.
          </p>
        ) : !data ? (
          <p role="status">Loading chapters…</p>
        ) : !chapter ? (
          <p>
            No chapter index for this recording. Chapters are built on new
            imports and video frame rebuilds.
          </p>
        ) : (
          <>
            <div className="row">
              <select
                aria-label="Browse chapters"
                value={chapter.start_ms}
                onChange={(e) => choose(Number(e.target.value))}
              >
                {data.chapters.map((item, index) => (
                  <option key={item.id} value={item.start_ms}>
                    Chapter {index + 1} · {formatElapsed(item.start_ms)} –{" "}
                    {formatElapsed(item.end_ms)}
                  </option>
                ))}
              </select>
              {!active(chapter) && (
                <button onClick={() => choose(clock)}>
                  <LocateFixed size={16} /> Current chapter
                </button>
              )}
            </div>
            {editable && Number.isInteger(data.version) && (
              <BoundaryEditor
                key={chapter.id + "/" + data.version}
                api={api}
                video={video}
                data={data}
                chapter={chapter}
                clock={clock}
                seek={seek}
                reload={() => refresh((n) => n + 1)}
              />
            )}
            <small>
              {data.events.length}{" "}
              {data.events.length === 1 ? "interval" : "intervals"}{" "}
              {data.edited
                ? "with reviewed boundaries."
                : "based on visual changes, caption timing and time limits."}{" "}
              Select a time to seek.
            </small>
            <ol>
              {data.events.map((item) => (
                <li
                  key={item.id}
                  aria-current={active(item) ? "time" : undefined}
                >
                  <button
                    onClick={() => seek(item.start_ms)}
                    aria-label={"Seek to event " + formatElapsed(item.start_ms)}
                  >
                    <time>
                      {formatElapsed(item.start_ms)} –{" "}
                      {formatElapsed(item.end_ms)}
                    </time>
                    {item.excerpt && <span dir="auto">{item.excerpt}</span>}
                  </button>
                  {item.keyframes.length > 0 && (
                    <div className="row">
                      <small>Keyframes</small>
                      {item.keyframes.map((at) => (
                        <button
                          key={at}
                          aria-label={
                            "Seek to representative frame " + formatElapsed(at)
                          }
                          onClick={() => seek(at)}
                        >
                          {formatElapsed(at)}
                        </button>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ol>
          </>
        ))}
    </section>
  );
}

type Change = {
  action: "split" | "merge" | "reset";
  at_ms: number | null;
  message: string;
};

function BoundaryEditor({
  api,
  video,
  data,
  chapter,
  clock,
  seek,
  reload,
}: {
  api: Client;
  video: string;
  data: Outline;
  chapter: Range;
  clock: number;
  seek: (at: number) => void;
  reload: () => void;
}) {
  const [pending, confirm] = useState<Change>();
  const [problem, fail] = useState("");
  const [saving, wait] = useState(false);
  const current = data.events.findIndex(
    (e) => e.start_ms <= clock && clock < e.end_ms,
  );
  const span = data.events[current];
  const previous = data.events[current - 1];
  function prepare(update: Change) {
    if (update.at_ms !== null) seek(update.at_ms);
    confirm(update);
  }
  async function save() {
    if (!pending || saving) return;
    wait(true);
    try {
      await api(
        "/videos/" + video + "/hierarchy",
        post({
          version: data.version,
          epoch: data.epoch,
          generation: data.generation,
          chapter_id: chapter.id,
          chapter_start_ms: chapter.start_ms,
          action: pending.action,
          at_ms: pending.at_ms,
        }),
      );
      reload();
    } catch (e) {
      fail(
        e instanceof RequestError && e.status === 409
          ? "The recording or its boundaries changed. Reload before editing."
          : "Couldn’t save the boundary. Reload and check the current interval.",
      );
    } finally {
      wait(false);
    }
  }
  return (
    <details className="boundary-editor">
      <summary>Edit event boundaries</summary>
      {problem ? (
        <div role="alert">
          {problem} <button onClick={reload}>Reload chapter</button>
        </div>
      ) : pending ? (
        <>
          <p>{pending.message} Only the chapter’s navigation will change.</p>
          <div className="row">
            <button onClick={save} disabled={saving}>
              {saving ? "Saving…" : "Save boundaries"}
            </button>
            <button disabled={saving} onClick={() => confirm(undefined)}>
              Cancel
            </button>
          </div>
        </>
      ) : (
        <>
          <small>
            {span
              ? "Position the playhead inside an interval to split it. Merge removes its start boundary."
              : "Seek to an interval in this chapter to edit it."}
          </small>
          <div className="row">
            {span && (
              <button
                disabled={clock === span.start_ms}
                onClick={() =>
                  prepare({
                    action: "split",
                    at_ms: clock,
                    message:
                      "Split " +
                      formatElapsed(span.start_ms) +
                      " – " +
                      formatElapsed(span.end_ms) +
                      " at " +
                      formatElapsed(clock) +
                      "?",
                  })
                }
              >
                Split at playhead
              </button>
            )}
            {span && previous && (
              <button
                onClick={() =>
                  prepare({
                    action: "merge",
                    at_ms: span.start_ms,
                    message:
                      "Merge the two intervals into " +
                      formatElapsed(previous.start_ms) +
                      " – " +
                      formatElapsed(span.end_ms) +
                      "?",
                  })
                }
              >
                Merge with previous
              </button>
            )}
            {data.edited && (
              <button
                onClick={() =>
                  prepare({
                    action: "reset",
                    at_ms: null,
                    message:
                      "Restore all automatic event boundaries for this chapter?",
                  })
                }
              >
                Restore automatic boundaries
              </button>
            )}
          </div>
        </>
      )}
    </details>
  );
}
