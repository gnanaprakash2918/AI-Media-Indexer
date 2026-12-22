import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { type Client, post, RequestError } from "../../api/client";

export function useReindex(api: Client, root: string) {
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState("");
  const navigate = useNavigate();

  async function start(
    video: string,
    task: "frames" | "all" | "speech",
    language = "und",
  ) {
    setBusy(video);
    setError("");
    try {
      const data = await api<{ job_id: string }>(
        "/videos/" + video + "/reindex",
        post({
          language: task === "speech" ? language : "und",
          embeddings_only: task === "all",
          frames_only: task === "frames",
        }),
      );
      navigate(root + "/jobs/" + data.job_id);
    } catch (e) {
      setError(
        e instanceof RequestError && e.status === 409 && task === "speech"
          ? "Re-transcribing would replace manual corrections."
          : e instanceof RequestError && e.status === 503
            ? "Local indexing is unavailable. Check the installed models and try again."
            : "Unable to start indexing. Refresh the recording and try again.",
      );
      setBusy(undefined);
    }
  }
  return { start, busy, error };
}
