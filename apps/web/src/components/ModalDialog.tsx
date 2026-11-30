import React, { useEffect, useId, useRef } from "react";
import { CloseIcon } from "./Icons";

export interface ModalDialogProps {
  open: boolean;
  title: string;
  onClose: () => void;
  children: React.ReactNode;
  footer?: React.ReactNode;
}

/**
 * Native modal <dialog> adhering to `dialog` guidance:
 * - No redundant role="dialog" / aria-modal (showModal provides them natively)
 * - Uses closedby="any" + pointerdown/pointerup bounds fallback when closedBy is unsupported
 * - Level-1 heading <h1> scoped inside dialog window
 * - Resets dialog.returnValue on close
 */
export const ModalDialog: React.FC<ModalDialogProps> = ({
  open,
  title,
  onClose,
  children,
  footer,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);

    // Fallback light-dismiss when dialog.closedBy is unsupported (e.g. Safari)
    let cleanupLightDismiss: (() => void) | undefined;
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return (
          e.clientX < r.left ||
          e.clientX > r.right ||
          e.clientY < r.top ||
          e.clientY > r.bottom
        );
      };
      let pressedOutside = false;
      const onDown = (e: PointerEvent) => {
        pressedOutside = outside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && outside(e) && dialog.open) {
          dialog.close();
        }
        pressedOutside = false;
      };
      dialog.addEventListener("pointerdown", onDown);
      dialog.addEventListener("pointerup", onUp);
      cleanupLightDismiss = () => {
        dialog.removeEventListener("pointerdown", onDown);
        dialog.removeEventListener("pointerup", onUp);
      };
    }

    return () => {
      dialog.removeEventListener("close", handleClose);
      cleanupLightDismiss?.();
    };
  }, [onClose]);

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog"
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="modal-dialog-inner">
        <header className="modal-dialog-header">
          <h1 id={titleId} className="modal-dialog-title">
            {title}
          </h1>
          <form method="dialog">
            <button
              type="submit"
              value="cancel"
              className="icon-btn modal-close-btn"
              aria-label={`Close ${title}`}
              autoFocus
            >
              <CloseIcon size={16} />
            </button>
          </form>
        </header>
        <div className="modal-dialog-body">{children}</div>
        {footer && <footer className="modal-dialog-footer">{footer}</footer>}
      </div>
    </dialog>
  );
};
