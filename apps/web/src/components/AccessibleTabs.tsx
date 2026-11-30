import React, { useEffect, useId, useRef } from "react";

export interface TabDefinition {
  id: string;
  label: string;
  badge?: string | number;
  content: React.ReactNode;
}

export interface AccessibleTabsProps {
  label: string;
  tabs: TabDefinition[];
  activeTabId: string;
  onSelectTab: (tabId: string) => void;
}

/**
 * Accessible tabbed interface following `tabs` guidance:
 * - focusgroup="tablist nomemory" + focusgroupstart on active tab
 * - Border underline via ::after on [aria-selected="true"] (never color alone)
 * - No aria-controls on tabs
 * - hidden="until-found" panels with beforematch listener; styles placed on child .tab-panel-body
 */
export const AccessibleTabs: React.FC<AccessibleTabsProps> = ({
  label,
  tabs,
  activeTabId,
  onSelectTab,
}) => {
  const prefix = useId();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const panelRefs = useRef<Array<HTMLDivElement | null>>([]);

  useEffect(() => {
    const cleanups: Array<() => void> = [];
    tabs.forEach((tab, idx) => {
      const panel = panelRefs.current[idx];
      if (!panel) return;
      const isHidden = tab.id !== activeTabId;
      if (isHidden) {
        panel.setAttribute("hidden", "until-found");
      } else {
        panel.removeAttribute("hidden");
      }
      const onBeforeMatch = () => {
        onSelectTab(tab.id);
      };
      panel.addEventListener("beforematch", onBeforeMatch);
      cleanups.push(() => panel.removeEventListener("beforematch", onBeforeMatch));
    });
    return () => cleanups.forEach((fn) => fn());
  }, [activeTabId, onSelectTab, tabs]);

  const handleTabClick = (tabId: string, e: React.MouseEvent<HTMLButtonElement>) => {
    onSelectTab(tabId);
    e.currentTarget.scrollIntoView({
      block: "nearest",
      inline: "nearest",
    });
  };

  const handleKeyDown = (idx: number, e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (tabs.length === 0) return;
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = tabs.length - 1;
    if (nextIdx !== null) {
      e.preventDefault();
      const targetTab = tabs[nextIdx];
      onSelectTab(targetTab.id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  return (
    <div className="tabs-container">
      <div
        className="tabs-tablist"
        aria-label={label}
        {...({ focusgroup: "tablist nomemory" } as Record<string, string>)}
      >
        {tabs.map((tab, idx) => {
          const selected = tab.id === activeTabId;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[idx] = el;
              }}
              type="button"
              id={`${prefix}-tab-${tab.id}`}
              role="tab"
              className="tab-trigger"
              aria-selected={selected}
              tabIndex={selected ? 0 : -1}
              onClick={(e) => handleTabClick(tab.id, e)}
              onKeyDown={(e) => handleKeyDown(idx, e)}
              {...(selected ? ({ focusgroupstart: "" } as Record<string, string>) : {})}
            >
              <span>{tab.label}</span>
              {tab.badge !== undefined && <span className="tab-badge">{tab.badge}</span>}
            </button>
          );
        })}
      </div>

      <div className="tabs-panels">
        {tabs.map((tab, idx) => {
          const selected = tab.id === activeTabId;
          return (
            <div
              key={tab.id}
              ref={(el) => {
                panelRefs.current[idx] = el;
              }}
              role="tabpanel"
              aria-labelledby={`${prefix}-tab-${tab.id}`}
              tabIndex={selected ? 0 : undefined}
              hidden={!selected}
              className="tab-panel"
            >
              <div className="tab-panel-body">{tab.content}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
