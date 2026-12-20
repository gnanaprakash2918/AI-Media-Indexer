import { useEffect, useRef, useState } from "react";
import type { Client } from "../../api/client";
export type Box = [number, number, number, number];
export interface Overlay {
  at: number;
  end: number;
  pts: string;
  png: string;
  box: Box;
}
export interface Result {
  device?: "cuda" | "cpu";
  frames: Overlay[];
  ranges?: [number, number][];
  last?: Overlay;
  reason: string;
}
export function useMaskFrame(
  result: Result | undefined,
  at: number,
  api: Client,
  url: string,
) {
  const [pages, setPages] = useState<{
    source: Result;
    data: Map<number, Overlay[]>;
  }>();
  const ranges = result?.ranges;
  const index = ranges?.findIndex(([a, b]) => a <= at && at < b) ?? 0;
  useEffect(() => {
    if (!result || !ranges || index < 0) {
      setPages(undefined);
      return;
    }
    const ac = new AbortController();
    const load = async () => {
      const data = new Map<number, Overlay[]>();
      for (const i of [index, index + 1]) {
        if (!i || !ranges[i]) continue;
        const cached = pages?.source === result && pages.data.get(i);
        try {
          const frames =
            cached ||
            (
              await api<Result>(url + "?at_ms=" + ranges[i][0], {
                signal: ac.signal,
              })
            ).frames;
          if (ac.signal.aborted) return;
          data.set(i, frames);
          setPages({ source: result, data: new Map(data) });
        } catch {
          // Never carry an overlay across missing or inaccessible evidence.
          if (ac.signal.aborted) return;
        }
      }
    };
    void load();
    return () => ac.abort();
  }, [api, url, index, ranges, result]);
  const frames =
    index === 0
      ? result?.frames
      : pages && pages.source === result
        ? pages.data.get(index)
        : undefined;
  const warmMasks = useRef(new Map<Overlay, HTMLImageElement>());
  useEffect(() => {
    const cache = warmMasks.current;
    const idx = frames?.findIndex((f) => f.end > at) ?? -1;
    const upcoming =
      frames && idx >= 0 && at + 500 >= frames[idx].at
        ? frames.slice(idx, idx + 6)
        : [];
    for (const key of cache.keys())
      if (!upcoming.includes(key)) cache.delete(key);
    for (const sample of upcoming)
      if (!cache.has(sample)) {
        const im = new Image();
        im.src = "data:image/png;base64," + sample.png;
        cache.set(sample, im);
      }
  }, [at, frames]);
  return frames?.find((f) => f.at <= at && at < f.end);
}
