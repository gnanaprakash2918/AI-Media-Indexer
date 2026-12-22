import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Play } from "lucide-react";
import { type Client, post, RequestError } from "../../api/client";

export const labels: Record<string, string> = {
  mask: "SAM 2.1 object tracking",
  scene: "Scene segmentation",
  sound: "Sound recognition",
  object: "Object detection",
  ocr: "On-screen text recognition",
  face: "Face tracking",
  voice: "Speaker diarization",
  transcribe: "Whisper transcription",
  reindex: "Refresh transcript and frames",
  frames: "Frame indexing",
  embeddings: "Rebuild search index",
  subtitle: "Subtitle indexing",
  playback: "Video processing",
};

export type Recoverable = {
  id: string;
  revision: number;
  stage: string;
  state: "paused" | "failed" | "interrupted";
};

export function Recovery({
  jobs,
  title,
  api,
  root,
  disabled,
}: {
  jobs?: Recoverable[];
  title: string;
  api: Client;
  root: string;
  disabled?: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const navigate = useNavigate();
  if (!jobs?.length) return null;
  async function resume(job: Recoverable) {
    setBusy(true);
    setError("");
    try {
      await api(
        "/jobs/" + job.id + "/actions",
        post({
          action: job.state === "failed" ? "retry" : "resume",
          expected_revision: job.revision,
        }),
      );
      navigate(root + "/jobs/" + job.id);
    } catch (e) {
      setBusy(false);
      setError(
        e instanceof RequestError && e.status === 409
          ? "Job status changed. Open the stage to see current progress."
          : "Could not resume. Check the job and try again.",
      );
    }
  }
  return (
    <div className="recording-recovery">
      {jobs.map((job) => {
        const label = labels[job.stage] ?? job.stage;
        return (
          <div className="row" key={job.id}>
            <Link to={root + "/jobs/" + job.id}>
              {job.state === "failed"
                ? "Failed"
                : job.state === "paused"
                  ? "Paused"
                  : "Interrupted"}{" "}
              · {label}
            </Link>
            <button
              className="end"
              disabled={busy || disabled}
              aria-label={"Resume " + label + " for " + title}
              onClick={() => resume(job)}
            >
              <Play size={14} /> Resume
            </button>
          </div>
        );
      })}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
