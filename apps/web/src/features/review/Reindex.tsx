import { useState } from "react";
import type { Client } from "../../api/client";
import { useReindex } from "../library/useReindex";
import { formatElapsed } from "./clock";
export function Reindex({
  api,
  root,
  video,
  manifest,
  automatic,
  language,
  corrected,
}: {
  api: Client;
  root: string;
  video: string;
  manifest: {
    local_retrieval: boolean;
    frame_count: number;
    clip_count?: number | null;
    cue_count?: number;
    automatic?: boolean;
    embedded_cues?: number;
    first_frame_ms?: number;
    last_frame_ms?: number;
    speech: boolean;
    mime: string;
  };
  automatic: boolean;
  language?: string;
  corrected: boolean;
}) {
  const [choice, choose] = useState("und");
  const { start, busy, error } = useReindex(api, root);
  const vision = manifest.local_retrieval && manifest.mime === "video/mp4";
  const spoken = automatic || manifest.automatic;
  const total = manifest.cue_count ?? 0;
  const saved = manifest.embedded_cues ?? 0;
  if (manifest.mime !== "video/mp4" && !spoken && !total) return null;
  return (
    <>
      <hr />
      <h2>Search index</h2>
      {manifest.mime === "video/mp4" && (
        <p>SigLIP 2 · {manifest.frame_count ?? 0} indexed frames</p>
      )}
      {manifest.clip_count != null && (
        <p>
          Video clips · {manifest.clip_count.toLocaleString()} indexed clips
        </p>
      )}
      {manifest.first_frame_ms != null && manifest.last_frame_ms != null && (
        <small>
          Sampled from {formatElapsed(manifest.first_frame_ms)} to{" "}
          {formatElapsed(manifest.last_frame_ms)}. Short events between samples
          may be missed.
        </small>
      )}
      {total > 0 && (
        <p>
          BGE-M3 · {saved} of {total} transcript cues indexed
        </p>
      )}
      {spoken && total === 0 && (
        <p role="status">
          Whisper returned no transcript. Check the audio or retry with a
          language selected.
        </p>
      )}
      {manifest.local_retrieval && (vision || total > 0) ? (
        <>
          <div className="row">
            <button disabled={!!busy} onClick={() => start(video, "all")}>
              {vision ? "Reindex video" : "Rebuild search index"}
            </button>
            {vision && total > 0 && (
              <button disabled={!!busy} onClick={() => start(video, "frames")}>
                {manifest.clip_count != null
                  ? "Rebuild frames and clips only"
                  : "Rebuild video frames"}
              </button>
            )}
          </div>
          <small>
            {vision &&
              (manifest.clip_count != null
                ? "Reindexing rebuilds frames, clips and any transcript embeddings. "
                : "Reindexing rebuilds frames and any transcript embeddings. ")}
            Preserves the transcript and your corrections.
          </small>
        </>
      ) : (
        !manifest.local_retrieval && (
          <p>Local semantic search is unavailable.</p>
        )
      )}
      {spoken && manifest.speech && (
        <>
          <p>
            Whisper ·{" "}
            {language
              ? new Intl.DisplayNames(["en"], { type: "language" }).of(language)
              : "Unspecified"}
          </p>
          {corrected ? (
            <small>Manual corrections are protected.</small>
          ) : (
            <div className="row">
              <select
                value={choice}
                aria-label="Transcription language"
                onChange={(e) => choose(e.target.value)}
              >
                {Object.entries({
                  und: "Auto-detect",
                  en: "English",
                  ta: "Tamil",
                  te: "Telugu",
                  hi: "Hindi",
                  ml: "Malayalam",
                  kn: "Kannada",
                  ar: "Arabic",
                }).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
              </select>
              <button
                disabled={!!busy}
                onClick={() => start(video, "speech", choice)}
              >
                Re-transcribe
              </button>
            </div>
          )}
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </>
  );
}
