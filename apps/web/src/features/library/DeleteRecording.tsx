import { useRef, useState } from "react";
import Delete02Icon from "@hugeicons/core-free-icons/Delete02Icon";
import { Icon } from "../../app/Icon";
import { RequestError, type Client } from "../../api/client";
import "./delete.css";

export function DeleteRecording({
  api,
  recording,
  label = recording.title,
  done,
}: {
  api: Client;
  recording: { id: string; title: string };
  label?: string;
  done: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function remove() {
    setBusy(true);
    setError("");
    try {
      await api("/videos/" + recording.id, { method: "DELETE" });
      dialog.current?.close();
      done();
    } catch (e) {
      setError(
        e instanceof RequestError && e.status === 409
          ? "Cancel the active job in Jobs before deleting."
          : "Unable to delete this recording. Refresh and try again.",
      );
      setBusy(false);
    }
  }
  return (
    <>
      <button
        type="button"
        className="icon-button delete-recording"
        title="Delete recording"
        aria-label={"Delete " + label}
        onClick={() => dialog.current?.showModal()}
      >
        <Icon icon={Delete02Icon} size={17} />
      </button>
      <dialog
        ref={dialog}
        className="delete-confirm panel card"
        aria-label="Delete recording"
        onCancel={(e) => {
          if (busy) e.preventDefault();
        }}
      >
        <h2>Delete recording?</h2>
        <p>
          <strong>{label}</strong>
          {label === recording.title && " · " + recording.id.slice(0, 8)}
        </p>
        <p>
          This permanently removes the library copy, transcript, corrections and
          index. Automatic analyses for this recording will stop. The original
          file or hosted video stays intact.
        </p>
        {error && <p role="alert">{error}</p>}
        <div className="row">
          <button disabled={busy} onClick={() => dialog.current?.close()}>
            Cancel
          </button>
          <button className="danger end" disabled={busy} onClick={remove}>
            {busy ? "Deleting…" : "Delete recording"}
          </button>
        </div>
      </dialog>
    </>
  );
}
