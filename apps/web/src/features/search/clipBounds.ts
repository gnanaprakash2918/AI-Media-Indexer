export const defaultSeconds = 2;
export const maxSeconds = 60;
const key = "clip-context-seconds";
export type Context = { before: number; after: number };

export function validSeconds(value: unknown): value is number {
  return (
    typeof value === "number" &&
    value >= 0 &&
    value <= maxSeconds &&
    Number(value.toFixed(3)) === value
  );
}

export function readContext(): Context {
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? "null");
    if (validSeconds(saved?.before) && validSeconds(saved?.after)) return saved;
  } catch {
    // Invalid or unavailable preferences should never prevent playback.
  }
  return { before: defaultSeconds, after: defaultSeconds };
}

export function saveContext(context: Context) {
  localStorage.setItem(key, JSON.stringify(context));
}

export type Timing = {
  start_ms: number;
  end_ms: number;
  match_end_ms?: number;
  clip_start_ms?: number;
  then?: { at: number };
};

// Older APIs include a built-in preview for frames and ordered pairs.
// For an older pair we only know the two event starts with certainty.
export function matchEnd(hit: Timing) {
  return (
    hit.match_end_ms ??
    hit.then?.at ??
    (hit.clip_start_ms == null ? hit.end_ms : hit.start_ms)
  );
}

export function clipBounds(hit: Timing, context: Context, duration: number) {
  const from = hit.start_ms,
    to = matchEnd(hit);
  if (
    ![from, to, duration].every(Number.isSafeInteger) ||
    from < 0 ||
    to < from ||
    from >= duration ||
    to > duration
  )
    return null;
  return {
    start: Math.max(0, from - Math.round(context.before * 1000)),
    end: Math.min(duration, to + Math.round(context.after * 1000)),
  };
}
