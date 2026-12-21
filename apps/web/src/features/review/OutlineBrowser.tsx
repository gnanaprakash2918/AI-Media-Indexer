import { useState, useEffect } from "react";
import { ListVideo, LocateFixed } from "lucide-react";
import type { Client } from "../../api/client";
import { formatElapsed } from "./clock";
import { useViewState } from "../../app/ViewHistory";
import "./outline.css";

type Range = { id: string; start_ms: number; end_ms: number };
type Outline = {
  chapters: Range[];
  chapter_id: string | null;
  events: (Range & { excerpt: string | null; keyframes: number[] })[];
};

export function OutlineBrowser({
  api,
  video,
  clock,
  seek,
}: {
  api: Client;
  video: string;
  clock: number;
  seek: (ms: number) => void;
}) {
  const [target, choose] = useViewState<number | null>(
    "outline." + video,
    null,
  );
  const [data, set] = useState<Outline>();
  const [failed, fail] = useState(false);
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
  }, [api, video, target]);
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
            <small>
              {data.events.length}{" "}
              {data.events.length === 1 ? "interval" : "intervals"} based on
              visual changes, caption timing and time limits. Select a time to
              seek.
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
