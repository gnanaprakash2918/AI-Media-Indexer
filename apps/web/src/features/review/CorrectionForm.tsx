import { useState } from "react";
import { post, RequestError, type Client } from "../../api/client";
interface Props {
  video: string;
  api: Client;
  epoch: string;
  cue: { id: string; text: string; version: number; provenance?: string };
  onChange: (text: string, version: number) => void;
}
export function CorrectionForm({ api, video, epoch, cue, onChange }: Props) {
  const [draft, setDraft] = useState(cue.text);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  async function change(undo: boolean) {
    setPending(true);
    const request = post({
      target_id: cue.id,
      expected_epoch: epoch,
      expected_revision: cue.version,
      action: undo ? "undo" : "subtitle",
      reason_code: undo ? "revert" : "reviewed_text",
      text: undo ? "" : draft,
    });
    try {
      await api("/corrections", {
        ...request,
        headers: { ...request.headers, "If-Match": '"' + cue.version + '"' },
      });
      const current = await api<{
        items: { id: string; text: string; version: number }[];
      }>("/videos/" + video + "/window");
      const row = current.items.find((r) => r.id === cue.id);
      if (!row) throw Error();
      onChange(row.text, row.version);
    } catch (e) {
      setError(
        e instanceof RequestError && e.status === 412
          ? "This subtitle changed. Keep a copy of your draft and reload."
          : "Unable to confirm correction. Reload to check the revision.",
      );
    } finally {
      setPending(false);
    }
  }
  return (
    <div className="stack">
      <label>
        Correct subtitle
        <textarea
          value={draft}
          dir="auto"
          onChange={(e) => setDraft(e.target.value)}
        />
      </label>
      <small>
        Revision {cue.version} ·{" "}
        {cue.version
          ? "Review history"
          : cue.provenance === "asr"
            ? "Automatic transcript"
            : "Supplied text"}
      </small>
      <button
        className="primary"
        disabled={pending || draft === cue.text || !draft.trim()}
        onClick={() => change(false)}
      >
        Save correction
      </button>
      {cue.version > 0 && (
        <button disabled={pending} onClick={() => change(true)}>
          Undo correction
        </button>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
