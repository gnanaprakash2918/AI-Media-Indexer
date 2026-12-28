import { useRef, useState, type PointerEvent, type ReactNode } from "react";
import Delete02Icon from "@hugeicons/core-free-icons/Delete02Icon";
import Edit02Icon from "@hugeicons/core-free-icons/Edit02Icon";
import { Icon } from "../../app/Icon";

interface Props {
  query: string;
  disabled: boolean;
  run: () => void;
  edit: () => void;
  remove: () => void;
  children: ReactNode;
}

export function SavedSearchRow({
  query,
  disabled,
  run,
  edit,
  remove,
  children,
}: Props) {
  const [open, setOpen] = useState(false);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const moved = useRef(false);

  function finish(e: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (start?.id !== e.pointerId) return;
    if (moved.current && e.type === "pointerup") {
      const dx = e.clientX - start.x;
      if (Math.abs(dx) > 32) setOpen(dx < 0);
    }
    drag.current = null;
    delete e.currentTarget.dataset.swiping;
    e.currentTarget.style.removeProperty("--reveal");
  }

  return (
    <div
      className="row saved-row"
      data-open={open}
      onKeyDown={(e) => {
        if (e.key === "Escape") setOpen(false);
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false);
      }}
      onPointerDown={(e) => {
        if (!e.isPrimary || e.button !== 0) return;
        moved.current = false;
        if (!(e.target as Element).closest(".saved-actions"))
          drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
      }}
      onPointerMove={(e) => {
        const start = drag.current;
        if (start?.id !== e.pointerId) return;
        const dx = e.clientX - start.x,
          dy = e.clientY - start.y;
        if (!moved.current) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) < 7) return;
          if (Math.abs(dy) > Math.abs(dx)) {
            drag.current = null;
            return;
          }
          moved.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          e.currentTarget.dataset.swiping = "";
        }
        const amount = Math.max(0, Math.min(100, (open ? 100 : 0) - dx));
        e.currentTarget.style.setProperty("--reveal", amount / 2 + "px");
      }}
      onPointerUp={finish}
      onPointerCancel={finish}
      onLostPointerCapture={(e) => {
        if (e.target === e.currentTarget) finish(e);
      }}
      onClickCapture={(e) => {
        if (moved.current && e.detail) {
          e.preventDefault();
          e.stopPropagation();
        }
      }}
    >
      <button
        className="definition"
        dir="auto"
        aria-label={"Run saved search " + query}
        onClick={() => {
          setOpen(false);
          run();
        }}
      >
        {query}
      </button>
      <small>{children}</small>
      <div className="saved-actions">
        <button
          type="button"
          title="Edit in search box"
          aria-label={"Edit saved search " + query}
          onClick={() => {
            setOpen(false);
            edit();
          }}
        >
          <Icon icon={Edit02Icon} size={16} />
          <span>Edit</span>
        </button>
        <button
          type="button"
          title="Delete saved search"
          disabled={disabled}
          aria-label={"Delete saved search " + query}
          onClick={remove}
        >
          <Icon icon={Delete02Icon} size={16} />
          <span>Delete</span>
        </button>
      </div>
    </div>
  );
}
