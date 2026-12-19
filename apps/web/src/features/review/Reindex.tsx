import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { type Client, post, RequestError } from "../../api/client";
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
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();
  const vision = manifest.local_retrieval && manifest.mime === "video/mp4";
  async function start(task: "frames" | "all" | "speech") {
    setBusy(true);
    setError("");
    try {
      const data = await api<{ job_id: string }>(
        "/videos/" + video + "/reindex",
        post({
          language: choice,
          embeddings_only: task === "all",
          frames_only: task === "frames",
        }),
      );
      navigate(root + "/jobs/" + data.job_id);
    } catch (e) {
      setError(
        e instanceof RequestError && e.status === 409
          ? "Re-indexing would replace manual corrections."
          : "Unable to start indexing.",
      );
      setBusy(false);
    }
  }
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
            {vision && (
              <button disabled={busy} onClick={() => start("frames")}>
                {manifest.frame_count
                  ? "Rebuild video frames"
                  : "Index video frames"}
              </button>
            )}
            {total > 0 && (
              <button disabled={busy} onClick={() => start("all")}>
                Rebuild search index
              </button>
            )}
          </div>
          <small>Preserves the transcript and your corrections.</small>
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
              <button disabled={busy} onClick={() => start("speech")}>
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
