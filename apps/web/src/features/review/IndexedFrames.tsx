import "../library/frame-strip.css";
import { useState, useEffect } from "react";
import { ChevronLeft, ChevronRight, Film } from "lucide-react";
import type { Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "./clock";

export function IndexedFrames({
  api,
  video,
  count,
  seek,
}: {
  api: Client;
  video: string;
  count: number;
  seek: (ms: number) => void;
}) {
  const [batch, page] = useState(0);
  const [frames, set] = useState<{ times_ms: number[]; has_next: boolean }>();
  const [failed, fail] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    set(undefined);
    fail(false);
    api<{ times_ms: number[]; has_next: boolean }>(
      "/videos/" + video + "/indexed-frames?batch=" + batch,
      { signal: controller.signal },
    )
      .then((data) => {
        if (!controller.signal.aborted) set(data);
      })
      .catch(() => {
        if (!controller.signal.aborted) fail(true);
      });
    return () => controller.abort();
  }, [api, video, batch]);
  return (
    <section className="panel card samples" aria-label="Indexed frames">
      <div className="row">
        <Film size={18} />
        <h2>Indexed frames · {count.toLocaleString()}</h2>
        <div className="end row">
          <button
            aria-label="Previous samples"
            disabled={batch === 0}
            onClick={() => page(batch - 1)}
          >
            <ChevronLeft size={16} />
          </button>
          <small>Batch {batch + 1}</small>
          <button
            aria-label="Next samples"
            disabled={!frames?.has_next}
            onClick={() => page(batch + 1)}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </div>
      {failed ? (
        <p role="alert">Could not load indexed timestamps.</p>
      ) : !frames ? (
        <p>Loading sampled frames…</p>
      ) : (
        <div className="frame-strip">
          {frames.times_ms.map((at) => (
            <button
              className="frame-match"
              key={at}
              onClick={() => seek(at)}
              aria-label={"Seek to indexed frame " + formatElapsed(at)}
            >
              <Preview api={api} video={video} at={at} />
              <time>{formatElapsed(at)}</time>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
