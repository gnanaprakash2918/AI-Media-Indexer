"""Keep possible context around a detection gap separate from shared-face evidence."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import ceil

from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.search import track_labels
from indexer.search.track_queries import approved_pages, fragments, recordings

MAX_GAP_MS = 500
MAX_CONTEXT_MS = 3000
MAX_SEPARATE_MS = 2000
REPEAT_MS = 1000


def bracket(left, right, at):
    """Different measured labels on opposite sides, never an interpolated box."""
    i, j = bisect_left(left, at + 1), bisect_left(right, at)
    return i > 0 and j < len(right) and 0 < right[j] - left[i - 1] <= MAX_GAP_MS


def separate(left, right, at, peaks):
    """Require repeated observations on each side and multiple strong interior frames."""
    i, j = bisect_right(left, at), bisect_left(right, at)
    if i < 2 or j + 1 >= len(right):
        return None
    before, after = left[i - 1], right[j]
    if not before < at < after or after - before > MAX_SEPARATE_MS:
        return None
    if before - left[i - 2] > REPEAT_MS or right[j + 1] - after > REPEAT_MS:
        return None
    if bisect_left(peaks, after) - bisect_right(peaks, before) < 2:
        return None
    return before, after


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
            # Keep high-ranking frames even where occlusion interrupts joint
            # detections. The second pass checks the two labels independently.
            for at, score in frames[: max(5, ceil(len(frames) / 10))]:
                if score <= 0 or at in shared[video]:
                    continue
                i = bisect_left(times, at)
                anchor = min(times[max(0, i - 1) : i + 1], key=lambda tick: abs(tick - at))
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
                    k.label.label("name"),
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
            labels = {}
            for rev, name, start, end, pts, tb in await db.execute(query):
                if not tb or len(tb) != 2 or not all(isinstance(n, int) and n > 0 for n in tb):
                    continue
                at = pts * tb[0] * 1000 // tb[1]
                if start <= at < end:
                    key = rev, name.lower()
                    samples[key].add((pts, *tb))
                    labels[key] = name
            for source in page:
                a, b = (samples[source.id, name] for name in self.names)

                def ticks(points):
                    return sorted({pts * num * 1000 // den for pts, num, den in points})

                shared = set(ticks(a & b))
                if not shared:
                    continue
                left, right = ticks(a), ticks(b)
                names = [labels[source.id, name] for name in self.names]
                frames = self.frames[source.video_id]
                peaks = sorted({at for at, _, _ in frames if 0 <= at < source.duration_ms})
                for at, score, anchor in frames:
                    if anchor not in shared or at in shared or not 0 <= at < source.duration_ms:
                        continue
                    hit = {
                        "video_id": source.video_id,
                        "title": source.title,
                        "frame_ms": at,
                        "score": score,
                    }
                    if abs(anchor - at) <= MAX_CONTEXT_MS and (
                        bracket(left, right, at) or bracket(right, left, at)
                    ):
                        found.append(
                            dict(
                                hit,
                                start_ms=min(at, anchor),
                                end_ms=min(source.duration_ms, max(at, anchor) + 500),
                                shared_ms=anchor,
                            )
                        )
                        continue
                    for first, second, (one, two) in (
                        (left, right, names),
                        (right, left, names[::-1]),
                    ):
                        if times := separate(first, second, at, peaks):
                            before, after = times
                            found.append(
                                dict(
                                    hit,
                                    start_ms=max(0, before - 1000),
                                    end_ms=min(source.duration_ms, after + 2000),
                                    observations=[
                                        {"label": one, "at": before},
                                        {"label": two, "at": after},
                                    ],
                                )
                            )
                            break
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
            if len(selected) == 15:
                break
        return selected
