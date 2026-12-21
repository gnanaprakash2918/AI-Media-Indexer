import { useEffect, useState, useSyncExternalStore } from "react";
import type { Client } from "../../api/client";
import "./captions.css";

const preference = "captions";
const changed = "indexer:captions";
let memoryOnly: boolean | undefined;

function read() {
  if (memoryOnly !== undefined) return memoryOnly;
  try {
    return localStorage.getItem(preference) !== "off";
  } catch {
    return true;
  }
}

function subscribe(update: () => void) {
  function storage(event: StorageEvent) {
    if (event.key === preference || event.key === null) update();
  }
  window.addEventListener(changed, update);
  window.addEventListener("storage", storage);
  return () => {
    window.removeEventListener(changed, update);
    window.removeEventListener("storage", storage);
  };
}

export function setCaptions(enabled: boolean) {
  try {
    localStorage.setItem(preference, enabled ? "on" : "off");
    memoryOnly = undefined;
  } catch {
    memoryOnly = enabled;
  }
  window.dispatchEvent(new Event(changed));
}

export function useCaptions() {
  return useSyncExternalStore(subscribe, read);
}

export function CaptionButton({ global = false }: { global?: boolean }) {
  const enabled = useCaptions();
  return (
    <button
      type="button"
      className="caption-button"
      aria-label={global ? "Captions across tabs" : "Captions"}
      title={
        enabled ? "Hide captions across tabs" : "Show captions across tabs"
      }
      {...(global
        ? { role: "switch", "aria-checked": enabled }
        : { "aria-pressed": enabled })}
      onClick={() => setCaptions(!enabled)}
    >
      <b aria-hidden="true">CC</b>
      <span>Captions</span>
    </button>
  );
}

type Cue = {
  id: string;
  start_ms: number;
  end_ms: number;
  text: string;
  language?: string;
};
type CaptionPage = { items: Cue[] };

export function CaptionLines({ cues, at }: { cues: Cue[]; at: number }) {
  const active = cues.filter(
    (c) => c.start_ms <= at && at < c.end_ms && c.text?.trim(),
  );
  if (!active.length) return null;
  return (
    <div className="caption" aria-live="off">
      {active.map((c) => (
        <span key={c.id} dir="auto" lang={c.language}>
          {c.text}
        </span>
      ))}
    </div>
  );
}

// Request only a bounded, permitted slice. Consecutive windows overlap so
// uninterrupted playback can keep the old cues while the next slice loads.
export function TimedCaptions({
  api,
  video,
  at,
  from = 0,
  end,
}: {
  api: Client;
  video: string;
  at: number;
  from?: number;
  end: number;
}) {
  const start =
    from +
    Math.floor(Math.max(0, Math.min(at, end - 1) - from) / 30000) * 30000;
  const stop = Math.min(start + 60000, Math.max(from + 1, end));
  const [page, show] = useState<
    CaptionPage & { api: Client; video: string; start: number; stop: number }
  >();
  const [failed, fail] = useState("");
  const url =
    "/videos/" + video + "/window?start_ms=" + start + "&end_ms=" + stop;
  useEffect(() => {
    const ac = new AbortController();
    fail("");
    api<CaptionPage>(url, { signal: ac.signal })
      .then((data) => {
        if (!ac.signal.aborted)
          show({ api, video, start, stop, items: data.items });
      })
      .catch(() => {
        if (ac.signal.aborted) return;
        show(undefined);
        fail(url);
      });
    return () => ac.abort();
  }, [api, video, url, start, stop]);
  if (failed === url)
    return (
      <small className="caption caption-unavailable" role="status">
        Captions unavailable
      </small>
    );
  if (
    !page ||
    page.api !== api ||
    page.video !== video ||
    at < page.start ||
    at >= page.stop
  )
    return null;
  return <CaptionLines cues={page.items} at={at} />;
}
