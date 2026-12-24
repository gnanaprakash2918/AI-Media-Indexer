"""Keep possible context around a detection gap separate from shared-face evidence."""

from bisect import bisect_left
from collections import defaultdict
from math import ceil

from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.search import track_labels
from indexer.search.track_queries import approved_pages, fragments, recordings

MAX_GAP_MS = 500
MAX_CONTEXT_MS = 3000


def bracket(left, right, at):
    """Different measured labels on opposite sides, never an interpolated box."""
    i, j = bisect_left(left, at + 1), bisect_left(right, at)
    return i > 0 and j < len(right) and 0 < right[j] - left[i - 1] <= MAX_GAP_MS


class Nearby:
    def __init__(self):
        self.frames: dict = {}
        self.names: tuple[str, ...] = ()
        self.generation = None

    def capture(self, generation, person, events, sources):
        """Reuse original frame scores before truncation. Never score a rewritten prompt here."""
        self.frames.clear()
        self.generation = generation
        self.names = tuple(name.lower() for name in person.pair)
        shared: dict = defaultdict(set)
        for event in events:
            shared[event["video_id"]].update(event["observed"])
        for video, _, _, _, frames, _ in sources:
            times = sorted(shared[video])
            if not times:
                continue
            # scored_sources supplies descending similarity. Bound the follow-up
            # to high-ranking, non-shared frames close to a real co-observation.
            for at, score in frames[: max(5, ceil(len(frames) / 10))]:
                if score <= 0 or at in shared[video]:
                    continue
                i = bisect_left(times, at)
                anchor = min(times[max(0, i - 1) : i + 1], key=lambda tick: abs(tick - at))
                if abs(anchor - at) <= MAX_CONTEXT_MS:
                    self.frames.setdefault(video, []).append((at, score, anchor))

    async def review(self, db, user):
        """Re-read active labels and observations under current permissions after inference."""
        k, f, d = t.tracks.c, t.fragments.c, t.detections.c
        sources = recordings(user, "face").where(t.sources.c.id.in_(self.frames))
        found = []
        async for page in approved_pages(db, user, sources, "face"):
            # Resolve review corrections once per fragment, before joining
            # the larger observation table.
            tracks = (
                fragments(
                    user,
                    "face",
                    [
                        k.revision_id.in_([row.id for row in page]),
                        func.lower(k.label).in_(self.names),
                        k.state != "uncertain",
                        k.label != track_labels.original(user),
                    ],
                )
                .with_only_columns(
                    k.revision_id,
                    func.lower(k.label).label("name"),
                    f.start_ms,
                    f.end_ms,
                    f.id,
                    maintain_column_froms=True,
                )
                .cte()
                .prefix_with("MATERIALIZED")
            )
            frag = tracks.c
            query = (
                select(frag.revision_id, frag.name, frag.start_ms, frag.end_ms, d.pts, d.box["tb"])
                .join_from(tracks, t.detections, d.fragment_id == frag.id)
                .where(within(t.detections, user), d.status == "observed", d["class"] == "face")
            )
            samples: dict = defaultdict(set)
            for rev, name, start, end, pts, tb in await db.execute(query):
                if not tb or len(tb) != 2 or not all(isinstance(n, int) and n > 0 for n in tb):
                    continue
                at = pts * tb[0] * 1000 // tb[1]
                if start <= at < end:
                    samples[rev, name].add((pts, *tb))
            for source in page:
                a, b = (samples[source.id, name] for name in self.names)

                def ticks(points):
                    return sorted({pts * num * 1000 // den for pts, num, den in points})

                shared = set(ticks(a & b))
                left, right = ticks(a), ticks(b)
                for at, score, anchor in self.frames[source.video_id]:
                    if anchor not in shared or at in shared or at >= source.duration_ms:
                        continue
                    if not (bracket(left, right, at) or bracket(right, left, at)):
                        continue
                    found.append(
                        {
                            "video_id": source.video_id,
                            "title": source.title,
                            "start_ms": min(at, anchor),
                            "end_ms": min(source.duration_ms, max(at, anchor) + 500),
                            "frame_ms": at,
                            "shared_ms": anchor,
                            "score": score,
                        }
                    )
        selected: list[dict] = []
        for hit in sorted(found, key=lambda h: -h["score"]):
            if any(
                h["video_id"] == hit["video_id"]
                and h["start_ms"] < hit["end_ms"]
                and hit["start_ms"] < h["end_ms"]
                for h in selected
            ):
                continue
            selected.append(hit)
            if len(selected) == 5:
                break
        return selected
