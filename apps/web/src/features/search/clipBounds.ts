export const defaultSeconds = 5;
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
  frame_ms?: number;
  visual_group?: number;
  samples?: { first: number; last: number };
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

export function matchAt(hit: Timing) {
  const frame = hit.frame_ms;
  return frame != null &&
    Number.isSafeInteger(frame) &&
    frame >= hit.start_ms &&
    frame < matchEnd(hit)
    ? frame
    : hit.start_ms;
}

// Input is already ranked. Keep the strongest sample as the visible match.
// Compare with that fixed anchor so a chain cannot swallow a whole recording.
export function groupFrames<T extends Timing & { video_id: string }>(
  rows: readonly T[],
  isFrame: (row: T) => boolean = () => true,
): T[] {
  const groups: T[] = [];
  // Each bucket can contain only one retained anchor per visual event.
  // Check both neighbors and keep the first ranked qualifying group.
  const anchors = new Map<string, number>();
  for (const row of rows) {
    const at = row.start_ms;
    if (!isFrame(row) || at !== matchEnd(row)) {
      groups.push({ ...row });
      continue;
    }
    const key = row.video_id + "/" + (row.visual_group ?? "legacy") + "/";
    const bucket = Math.floor(at / 5001);
    let first = groups.length;
    for (const i of [bucket - 1, bucket, bucket + 1]) {
      const rank = anchors.get(key + i);
      if (rank != null && Math.abs(groups[rank].start_ms - at) <= 5000)
        first = Math.min(first, rank);
    }
    if (first === groups.length) {
      anchors.set(key + bucket, first);
      groups.push({ ...row });
      continue;
    }
    const group = groups[first];
    group.samples = {
      first: Math.min(group.samples?.first ?? group.start_ms, at),
      last: Math.max(group.samples?.last ?? group.start_ms, at),
    };
  }
  return groups;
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
  const { first, last } = hit.samples ?? { first: from, last: to };
  if (
    ![first, last].every(Number.isSafeInteger) ||
    first < 0 ||
    first > from ||
    last < to ||
    last > duration
  )
    return null;
  return {
    start: Math.max(0, first - Math.round(context.before * 1000)),
    end: Math.min(duration, last + Math.round(context.after * 1000)),
  };
}
