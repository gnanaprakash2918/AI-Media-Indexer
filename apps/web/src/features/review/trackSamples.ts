import type { Slice } from "./PlayerTracks";

// Match the maximum time between samples of one continuous indexed track.
export const maxTrackGapMs = 250;

export function activeTracks(page: Slice | undefined, ms: number) {
  const active =
    page?.items.filter((row) => row.start_ms <= ms && row.end_ms > ms) ?? [];
  const samples = new Map(
    page?.samples
      .filter((s) => s.at <= ms && s.at + maxTrackGapMs > ms)
      .map((s) => [s.fragment_id, s]),
  );
  const faces = active.flatMap((item) => {
    const point = samples.get(item.fragment_id);
    return item.kind === "face" && point ? [{ item, point }] : [];
  });
  return { active, faces };
}
