import { useEffect, useState, useSyncExternalStore } from "react";
import type { Client } from "../../api/client";
import type { components } from "../../api/generated";
import { languageName } from "./language";
import { useNotify } from "../../app/Toasts";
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
  const notify = useNotify();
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
      onClick={() => {
        setCaptions(!enabled);
        if (global)
          notify("captions", enabled ? "Captions off" : "Captions on");
      }}
    >
      <b aria-hidden="true">CC</b>
      <span>Captions</span>
      {global && <span className="switch-track" aria-hidden="true" />}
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
type Original = components["schemas"]["SourceCue"];
type Mode = "whisper" | "original" | "both";
const empty: Original[] = [];

export function useCaptionTracks(
  api: Client,
  video: string | undefined,
  language?: string | null,
) {
  const [choice, choose] = useState<{
    api: Client;
    video: string;
    mode: Mode;
  }>();
  const [result, save] = useState<{
    api: Client;
    video: string;
    items?: Original[];
  }>();
  const available = !!video && !!language;
  const mode =
    available && choice?.video === video && choice.api === api
      ? choice.mode
      : "whisper";
  const requested = mode !== "whisper";
  useEffect(() => {
    save(undefined);
    if (!requested || !video) return;
    const controller = new AbortController();
    api<components["schemas"]["SourceCaptions"]>(
      "/videos/" + video + "/source-captions",
      { signal: controller.signal },
    )
      .then((data) => {
        if (controller.signal.aborted) return;
        if (data.preview || !data.items.length)
          throw new Error("Original track unavailable");
        save({ api, video, items: data.items });
      })
      .catch(() => {
        if (!controller.signal.aborted) save({ api, video });
      });
    return () => controller.abort();
  }, [api, video, requested, language]);
  const current =
    requested && result?.video === video && result?.api === api
      ? result
      : undefined;
  const picker = available ? (
    <div className="caption-track">
      <select
        aria-label="Caption track"
        value={mode}
        onChange={(e) => {
          choose({ api, video, mode: e.target.value as Mode });
          setCaptions(true);
        }}
      >
        <option value="whisper">Whisper</option>
        <option value="original">Original · {languageName(language)}</option>
        <option value="both">Both tracks</option>
      </select>
      {requested && !current?.items && (
        <small role="status">
          {current ? "Original captions unavailable" : "Loading captions…"}
        </small>
      )}
    </div>
  ) : null;
  return { mode, originals: current?.items ?? empty, picker };
}

export function CaptionLines({
  cues,
  at,
  extra = empty,
}: {
  cues: Cue[];
  at: number;
  extra?: Cue[];
}) {
  const showing = (c: Cue) =>
    c.start_ms <= at && at < c.end_ms && c.text?.trim();
  const active = [...cues.filter(showing), ...extra.filter(showing)];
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
  tracks,
}: {
  api: Client;
  video: string;
  at: number;
  from?: number;
  end: number;
  tracks?: Pick<ReturnType<typeof useCaptionTracks>, "mode" | "originals">;
}) {
  const originalOnly = tracks?.mode === "original";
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
    if (originalOnly) {
      show(undefined);
      return;
    }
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
  }, [api, video, url, start, stop, originalOnly]);
  if (originalOnly) return <CaptionLines cues={tracks.originals} at={at} />;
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
  return <CaptionLines cues={page.items} at={at} extra={tracks?.originals} />;
}
