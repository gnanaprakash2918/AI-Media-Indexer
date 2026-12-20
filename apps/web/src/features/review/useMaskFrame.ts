import { useEffect, useRef } from "react";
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
  reason: string;
}
export function useMaskFrame(result: Result | undefined, at: number) {
  const warmMasks = useRef(new Map<Overlay, HTMLImageElement>());
  useEffect(() => {
    const cache = warmMasks.current;
    const idx = result?.frames.findIndex((f) => f.end > at) ?? -1;
    const upcoming =
      result && idx >= 0 && at + 500 >= result.frames[idx].at
        ? result.frames.slice(idx, idx + 6)
        : [];
    for (const key of cache.keys())
      if (!upcoming.includes(key)) cache.delete(key);
    for (const sample of upcoming)
      if (!cache.has(sample)) {
        const im = new Image();
        im.src = "data:image/png;base64," + sample.png;
        cache.set(sample, im);
      }
  }, [at, result]);
  return result?.frames.find((f) => f.at <= at && at < f.end);
}
