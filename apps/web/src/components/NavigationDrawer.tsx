import React, { useEffect, useRef } from "react";
import type { PageId } from "../utils/timecode";
import { CloseIcon } from "./Icons";

export interface NavItem {
  id: PageId;
  label: string;
  icon: React.ReactNode;
}

export interface NavigationDrawerProps {
  open: boolean;
  items: NavItem[];
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  onOpenStateChange: (open: boolean) => void;
  triggerRef: React.RefObject<HTMLButtonElement | null>;
}

/**
 * Mobile/compact modal navigation drawer implementing `navigation-drawer` guidance:
 * - Native <dialog class="Drawer"> with .showModal() (inert page, Esc & focus return)
 * - Horizontal CSS scroll-snap swipe surface with ::after closed stop + IntersectionObserver
 * - Scroll-driven backdrop fade gated by @supports + JS fallbacks
 */
export const NavigationDrawer: React.FC<NavigationDrawerProps> = ({
  open,
  items,
  activePage,
  onSelectPage,
  onOpenStateChange,
  triggerRef,
}) => {
  const drawerRef = useRef<HTMLDialogElement | null>(null);
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const sheetRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const drawer = drawerRef.current;
    const scroller = scrollerRef.current;
    const sheet = sheetRef.current;
    if (!drawer || !scroller || !sheet) return;

    const visibleThreshold = 1 / Math.max(1, window.innerWidth);
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.at(-1);
        if (!entry) return;
        if (entry.intersectionRatio < visibleThreshold && drawer.open) {
          drawer.close();
          triggerRef.current?.setAttribute("aria-expanded", "false");
          onOpenStateChange(false);
        }
        if (entry.intersectionRatio === 1) {
          triggerRef.current?.setAttribute("aria-expanded", "true");
        }
      },
      { root: drawer, threshold: [visibleThreshold, 1] }
    );
    observer.observe(sheet);

    let removeScrollListener: (() => void) | undefined;
    if (!CSS.supports("animation-timeline: scroll()")) {
      const onScroll = () => {
        const ratio = Math.max(
          0,
          Math.min(1, 1 - scroller.scrollLeft / Math.max(1, sheet.offsetWidth))
        );
        drawer.style.setProperty("--drawer-backdrop", String(ratio));
      };
      scroller.addEventListener("scroll", onScroll, { passive: true });
      removeScrollListener = () => scroller.removeEventListener("scroll", onScroll);
    }

    const onCancel = (e: Event) => {
      if (e.cancelable) {
        e.preventDefault();
        scroller.scrollTo({ left: scroller.offsetWidth, behavior: "auto" });
      }
    };
    drawer.addEventListener("cancel", onCancel);

    return () => {
      observer.disconnect();
      removeScrollListener?.();
      drawer.removeEventListener("cancel", onCancel);
    };
  }, [onOpenStateChange, triggerRef]);

  useEffect(() => {
    const drawer = drawerRef.current;
    const scroller = scrollerRef.current;
    if (!drawer || !scroller) return;

    if (open && !drawer.open) {
      drawer.showModal();
      const openRoutine = async () => {
        if (!CSS.supports("scroll-initial-target", "nearest")) {
          scroller.scrollTo({ left: scroller.offsetWidth, behavior: "instant" });
          await new Promise<void>((r) =>
            requestAnimationFrame(() => requestAnimationFrame(() => r()))
          );
        }
        scroller.scrollTo({ left: 0, behavior: "auto" });
      };
      void openRoutine();
    } else if (!open && drawer.open) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: "auto" });
    }
  }, [open]);

  const closeAnimated = () => {
    const scroller = scrollerRef.current;
    if (scroller) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: "auto" });
    }
  };

  return (
    <dialog
      ref={drawerRef}
      id="mobile-nav-drawer"
      className="Drawer"
      aria-label="Navigation drawer"
      onClick={(e) => {
        if (sheetRef.current && !sheetRef.current.contains(e.target as Node)) {
          closeAnimated();
        }
      }}
    >
      <div className="Drawer-scroller" ref={scrollerRef}>
        <nav className="Drawer-sheet" ref={sheetRef} aria-label="Mobile Navigation">
          <div className="drawer-sheet-header">
            <span className="brand-title">MediaSearch AI</span>
            <button
              type="button"
              id="drawer-close"
              className="icon-btn"
              aria-label="Close navigation menu"
              onClick={closeAnimated}
              autoFocus
            >
              <CloseIcon size={16} />
            </button>
          </div>
          <ul className="nav-list">
            {items.map((item) => {
              const active = item.id === activePage;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    className={`nav-link-btn ${active ? "active" : ""}`}
                    aria-current={active ? "page" : undefined}
                    onClick={() => {
                      onSelectPage(item.id);
                      closeAnimated();
                    }}
                  >
                    <span className="nav-icon-slot">{item.icon}</span>
                    <span>{item.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>
    </dialog>
  );
};
