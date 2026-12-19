import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { type Client, post, RequestError } from "../../api/client";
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
  async function start(frames_only: boolean) {
    setBusy(true);
    setError("");
    try {
      const data = await api<{ job_id: string }>(
        "/videos/" + video + "/reindex",
        post({ language: choice, frames_only }),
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
  if (!vision && !automatic) return null;
  return (
    <>
      <hr />
      <h2>Local models</h2>
      {vision && <p>SigLIP 2 · {manifest.frame_count ?? 0} indexed frames</p>}
      {vision && !manifest.frame_count && (
        <button disabled={busy} onClick={() => start(true)}>
          Index video frames
        </button>
      )}
      {automatic && manifest.speech && (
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
              <button disabled={busy} onClick={() => start(false)}>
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
