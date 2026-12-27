"""Search the same edited hierarchy as the review page, in presentation time."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, pairwise
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import distinct_on

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.media.boundaries import LEVELS, VERSION, regroup


@dataclass(frozen=True, slots=True)
class Scene:
    chapter: UUID
    id: UUID
    start: int
    end: int
    keys: tuple[int, ...]


class Timeline:
    def __init__(self, scenes):
        self.scenes = tuple(scenes)
        self.starts = tuple(scene.start for scene in self.scenes)

    def at(self, ms):
        i = bisect_right(self.starts, ms) - 1
        if i >= 0 and ms < self.scenes[i].end:
            return self.scenes[i]
        return None


def project(rows, edits):
    chapters = []
    children: dict = defaultdict(list)
    keys: dict = defaultdict(list)
    for row in rows:
        if row.level == "chapter":
            chapters.append(row)
        elif row.level == "event":
            children[row.parent_id].append(row)
        elif row.level == "keyframe":
            keys[row.parent_id].append(row.start_ms)
    scenes: list[Scene] = []
    for chapter in sorted(chapters, key=lambda c: c.start_ms):
        events = sorted(children[chapter.id], key=lambda e: e.start_ms)
        if (
            not events
            or events[0].start_ms != chapter.start_ms
            or events[-1].end_ms != chapter.end_ms
            or any(a.end_ms != b.start_ms for a, b in pairwise(events))
        ):
            continue
        edges = edits.get(chapter.id)
        if edges is None:
            edges = [e.start_ms for e in events[1:]]
        times = sorted(tick for e in events for tick in keys[e.id])
        for item in regroup(chapter, [vars_for_event(e) for e in events], edges, times):
            scenes.append(
                Scene(
                    chapter.id,
                    item["id"],
                    item["start_ms"],
                    item["end_ms"],
                    tuple(item["keyframes"]),
                )
            )
    return Timeline(scenes)


def vars_for_event(event):
    return {"id": event.id, "start_ms": event.start_ms, "end_ms": event.end_ms}


async def timelines(db, user, revisions, *, include_keys=True):
    """Call only with the authorized revision IDs from one reviewed page."""
    if not revisions:
        return {}
    c, s = t.corrections.c, t.segments.c
    chapter = c.patch["chapter"].astext
    latest = (
        select(c.target_ref, c.patch)
        .where(
            within(t.corrections, user), c.target_ref.in_(revisions), c.action == "event_boundaries"
        )
        .ext(distinct_on(c.target_ref, chapter))
        .order_by(c.target_ref, chapter, c.new_revision.desc())
    )
    edits: dict = defaultdict(dict)
    for revision, patch in await db.execute(latest):
        edits[revision][UUID(patch["chapter"])] = patch["edges"]
    parts = (
        select(s.revision_id, s.level, s.id, s.parent_id, s.start_ms, s.end_ms)
        .where(
            within(t.segments, user),
            s.revision_id.in_(revisions),
            s.segmentation_version.startswith(VERSION + "/"),
            s.level.in_(LEVELS if include_keys else ("chapter", "event")),
        )
        .order_by(s.revision_id)
    )
    return {
        revision: project(rows, edits[revision])
        for revision, rows in groupby(await db.execute(parts), key=lambda row: row.revision_id)
    }
