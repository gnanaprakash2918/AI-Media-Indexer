import { useMemo } from "react";

type Recording = { id: string; title: string };

// Use the authorized catalog before filtering so labels stay stable between pages.
export function useRecordingLabel(items?: Recording[]) {
  return useMemo(() => {
    const titles = new Map<string, number>();
    const prefixes = new Map<string, number>();
    for (const { id, title } of items ?? []) {
      const prefix = id.slice(0, 8);
      titles.set(title, (titles.get(title) ?? 0) + 1);
      prefixes.set(prefix, (prefixes.get(prefix) ?? 0) + 1);
    }
    return ({ id, title }: Recording) => {
      if (titles.get(title) === 1) return title;
      const prefix = id.slice(0, 8);
      return title + " · " + (prefixes.get(prefix) === 1 ? prefix : id);
    };
  }, [items]);
}
