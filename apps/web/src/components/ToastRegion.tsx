import React, { useEffect, useRef } from "react";
import { CloseIcon } from "./Icons";

export interface ToastItem {
  id: string;
  message: string;
  tone?: "info" | "success" | "error";
}

export interface ToastRegionProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

const SingleToast: React.FC<{
  toast: ToastItem;
  onDismiss: (id: string) => void;
}> = ({ toast, onDismiss }) => {
  const elRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const pausedRef = useRef(false);

  const scheduleDismiss = () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      if (!pausedRef.current) {
        onDismiss(toast.id);
      }
    }, 5500);
  };

  useEffect(() => {
    const el = elRef.current;
    if (!el) return;
    // Set attribute directly rather than IDL property for polyfill/progressive compatibility
    el.setAttribute("popover", "manual");
    const maybeShow = (el as HTMLElement & { showPopover?: () => void }).showPopover;
    if (typeof maybeShow === "function") {
      try {
        maybeShow.call(el);
      } catch {
        el.classList.add(":popover-open");
      }
    } else {
      el.classList.add(":popover-open");
    }

    const docWithNotify = document as Document & { ariaNotify?: (msg: string) => void };
    if (typeof docWithNotify.ariaNotify === "function") {
      docWithNotify.ariaNotify(toast.message);
    }

    scheduleDismiss();
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      const maybeHide = (el as HTMLElement & { hidePopover?: () => void }).hidePopover;
      if (typeof maybeHide === "function") {
        try {
          maybeHide.call(el);
        } catch {
          // Ignore already closed popover
        }
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toast.id]);

  return (
    <div
      ref={elRef}
      id={`toast-${toast.id}`}
      className={`toast-card toast-${toast.tone ?? "info"}`}
      onMouseEnter={() => {
        pausedRef.current = true;
      }}
      onMouseLeave={() => {
        pausedRef.current = false;
        scheduleDismiss();
      }}
      onFocus={() => {
        pausedRef.current = true;
      }}
      onBlur={() => {
        pausedRef.current = false;
        scheduleDismiss();
      }}
    >
      <span className="toast-message">{toast.message}</span>
      <button
        type="button"
        className="toast-close"
        aria-label="Close notification"
        onClick={() => onDismiss(toast.id)}
        {...({ popovertarget: `toast-${toast.id}`, popovertargetaction: "hide" } as Record<
          string,
          string
        >)}
      >
        <CloseIcon size={14} />
      </button>
    </div>
  );
};

/**
 * Persistent top-layer toast region using `popover="manual"` + aria-live polite fallback.
 */
export const ToastRegion: React.FC<ToastRegionProps> = ({ toasts, onDismiss }) => {
  return (
    <>
      <div role="region" aria-label="Notifications" className="toast-region">
        {toasts.map((toast) => (
          <SingleToast key={toast.id} toast={toast} onDismiss={onDismiss} />
        ))}
      </div>
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {toasts.length > 0 ? toasts[toasts.length - 1].message : ""}
      </div>
    </>
  );
};
