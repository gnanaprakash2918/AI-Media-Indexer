import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import Delete02Icon from "@hugeicons/core-free-icons/Delete02Icon";
import { Icon } from "../../app/Icon";
import { RequestError, type Client } from "../../api/client";
import "./delete.css";

const holdMs = 900;

function DeleteAction({
  busy,
  remove,
  close,
}: {
  busy: boolean;
  remove: () => void;
  close: () => void;
}) {
  const [confirm, setConfirm] = useState(false);
  const [stage, setStage] = useState<"idle" | "holding" | "ready">("idle");
  const press = useRef<{ id: number; timer: number } | null>(null);
  const action = useRef<HTMLButtonElement>(null);
  function cancel() {
    clearTimeout(press.current?.timer);
    press.current = null;
    setStage("idle");
  }
  useEffect(() => {
    window.addEventListener("blur", cancel);
    return () => {
      window.removeEventListener("blur", cancel);
      clearTimeout(press.current?.timer);
    };
  }, []);
  function inside(event: React.PointerEvent<HTMLButtonElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return (
      event.clientX >= bounds.left &&
      event.clientX <= bounds.right &&
      event.clientY >= bounds.top &&
      event.clientY <= bounds.bottom
    );
  }
  return (
    <>
      <div className="row">
        <button disabled={busy} onClick={close}>
          Cancel
        </button>
        <button
          ref={action}
          type="button"
          className="danger end"
          disabled={busy}
          data-hold={stage}
          style={{ "--hold-time": holdMs + "ms" } as React.CSSProperties}
          onPointerDown={(event) => {
            if (
              busy ||
              confirm ||
              !event.isPrimary ||
              event.button !== 0 ||
              press.current
            )
              return;
            event.currentTarget.setPointerCapture(event.pointerId);
            setStage("holding");
            press.current = {
              id: event.pointerId,
              timer: window.setTimeout(() => setStage("ready"), holdMs),
            };
          }}
          onPointerMove={(event) => {
            if (press.current?.id === event.pointerId && !inside(event))
              cancel();
          }}
          onPointerCancel={cancel}
          onLostPointerCapture={cancel}
          onBlur={cancel}
          onKeyDown={(event) => {
            if (event.repeat && event.key === "Enter") event.preventDefault();
          }}
          onContextMenu={(event) => {
            if (!confirm) event.preventDefault();
          }}
          onPointerUp={(event) => {
            if (press.current?.id !== event.pointerId) return;
            cancel();
            if (
              stage === "ready" &&
              inside(event) &&
              event.currentTarget.closest("dialog")?.open
            )
              remove();
          }}
          onClick={(event) => {
            if (confirm) remove();
            else if (event.detail === 0) setConfirm(true);
          }}
        >
          <span>
            {busy
              ? "Deleting…"
              : confirm
                ? "Delete recording"
                : stage === "ready"
                  ? "Release to delete"
                  : stage === "holding"
                    ? "Keep holding…"
                    : "Hold to delete"}
          </span>
        </button>
      </div>
      {!confirm && !busy && (
        <button
          type="button"
          className="delete-alternative"
          onClick={() => {
            setConfirm(true);
            action.current?.focus();
          }}
        >
          Delete without holding
        </button>
      )}
    </>
  );
}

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
  const description = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState("");
  useLayoutEffect(() => {
    const box = dialog.current;
    if (!open || !box) return;
    // Start at the warning even when a long filename pushes Cancel below the fold.
    box.showModal();
    heading.current?.focus({ preventScroll: true });
    box.scrollTop = 0;
  }, [open]);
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
        onClick={() => {
          setError("");
          setOpen(true);
        }}
      >
        <Icon icon={Delete02Icon} size={17} />
      </button>
      {open && (
        <dialog
          ref={dialog}
          className="delete-confirm panel card"
          aria-label="Delete recording"
          aria-describedby={description}
          onClose={() => setOpen(false)}
          onCancel={(e) => {
            if (busy) e.preventDefault();
          }}
        >
          <h2 ref={heading} tabIndex={-1}>
            Delete recording?
          </h2>
          <div id={description}>
            <p>
              <strong>{label}</strong>
              {label === recording.title && " · " + recording.id.slice(0, 8)}
            </p>
            <p>
              <strong className="delete-warning">This cannot be undone.</strong>{" "}
              Deleting the library copy removes its transcript, corrections and
              index. Analysis stops. The original file or hosted video stays
              intact.
            </p>
          </div>
          {error && <p role="alert">{error}</p>}
          <DeleteAction
            busy={busy}
            remove={remove}
            close={() => dialog.current?.close()}
          />
        </dialog>
      )}
    </>
  );
}
